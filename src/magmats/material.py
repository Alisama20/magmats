"""Magnetic materials: a crystal, its exchange constants and its moments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from .crystal import (
    Bond,
    Crystal,
    add_dmi,
    bcc,
    bonds_by_kinds,
    bonds_by_shells,
    bonds_by_vectors,
    fcc,
    garnet,
    hcp,
    honeycomb,
    neighbour_table,
    triangular,
)
from .dipoles import DIPOLE, lattice_sums

BOLTZMANN: Final = 0.08617333262
"""Boltzmann constant in meV/K. An exchange of this size gives temperatures in units of it."""
MAGNETON: Final = 0.05788381806
"""Bohr magneton in meV/T."""
GAS: Final = 8.314462618
"""Gas constant in J/(mol K)."""
_RYDBERG = 13.605693123  # meV in a thousandth of a rydberg

Exchange = (
    Sequence[float]
    | Sequence[Bond]
    | Mapping[tuple[float, float, float], float]
    | Mapping[tuple[str, str, float], float]
)
Anisotropy = float | Sequence[float] | Mapping[str, float | Sequence[float]]


@dataclass(frozen=True)
class Order:
    """How the spins of a material point at zero temperature.

    It is the pattern that appears first when the material gets cold, in the theory of mean
    field.

    Attributes
    ----------
    name
        ``"ferromagnet"``, ``"antiferromagnet"``, ``"ferrimagnet"``, ``"spiral"`` if the pattern
        does not repeat in one or two cells, ``"other"`` if there are too many of them, or
        ``"none"`` without exchange.
    waves
        Wave of each pattern, in turns for each cell. In each direction it is 0 if the cells are
        equal, and 1/2 if the spins of the next cell are opposite. Some materials have several
        equivalent patterns.
    amplitudes
        Spin of each atom of the cell in each pattern. In a spiral they are complex, and their
        phase is the angle of the spin in its plane.
    temperature
        Temperature in kelvin where the pattern appears in the theory of mean field.
    period
        Length in angstrom of one turn of a spiral. If it is close to a pattern that repeats in
        two cells, this is the length of its slow turn. In the other patterns it is infinite.
    """

    name: str
    waves: tuple[tuple[float, ...], ...]
    amplitudes: NDArray[np.float64] | NDArray[np.complex128]
    temperature: float
    period: float = np.inf


@dataclass(frozen=True)
class Material:
    r"""A magnetic material.

    The spins are unit vectors :math:`e_i` and the energy is

    .. math:: E = -\sum_{i<j} J_{ij}\,(e_i^x e_j^x + e_i^y e_j^y + a\,e_i^z e_j^z)
              - \sum_{i<j} D_{ij} \cdot (e_i \times e_j)
              + \sum_i K_i \sin^2 \theta_i - \sum_i \mu_i B e_i^z .

    Each pair is counted once.

    Parameters
    ----------
    name
        Name of the material.
    crystal
        Positions of the magnetic atoms.
    exchange
        Exchange :math:`J` in meV. If it is negative, the spins want to be opposite. There are
        four ways to give it:

        - a list with one value for each shell of neighbours,
        - in a cubic crystal, a dictionary from vectors, in units of the side of the cube, to
          values, where each vector stands for all the equivalent ones,
        - a dictionary from two kinds of atoms and their distance in angstrom to values,
        - a list of `Bond`, with each pair once.
    moment
        Magnetic moment :math:`\mu` of each atom in Bohr magnetons. It is a number, or a
        dictionary from kinds of atoms to numbers.
    anisotropy
        Energy :math:`K` in meV for each atom, also as a number or a dictionary. If it is
        positive the axis z is easy. It can also be up to three numbers, for the energy
        :math:`K_1 \sin^2 \theta + K_2 \sin^4 \theta + K_3 \sin^6 \theta`, where
        :math:`\theta` is the angle between the spin and the axis z.
    axial
        Ratio :math:`a` between the exchange of the component z and the one of the others.
    ising
        The spins only point up or down.
    dmi
        Length of the Dzyaloshinskii-Moriya vector :math:`D` in meV for each shell of neighbours.
        A list of `Bond` can also have the vectors of each bond.
    dmi_axis
        ``"interface"`` for vectors in the layer and perpendicular to each bond, such as in a film
        on a heavy metal, or ``"bulk"`` for vectors along the bonds, such as in MnSi.
    dipoles
        Add the magnetic force between all the moments. The energy of each pair is
        :math:`\mu_0 \mu_i \mu_j [e_i \cdot e_j - 3 (e_i \cdot n) (e_j \cdot n)] / 4 \pi r^3`, where
        :math:`r` is the distance and :math:`n` is its direction. It makes a simulation much
        slower, because each atom feels all the others. A crystal is a long needle, or a sample
        with domains, so there is no field from its surface.
    mass
        Mass of the material in grams for each mole of magnetic atoms.
    debye
        Debye temperature in kelvin, for the heat of the lattice.
    atoms
        Number of atoms of any kind for each magnetic one.

    Examples
    --------
    >>> round(iron().mean_field)
    1415
    >>> yttrium_iron_garnet().order.name
    'ferrimagnet'
    """

    name: str
    crystal: Crystal
    exchange: Exchange = field(hash=False)
    moment: float | Mapping[str, float] = field(default=1.0, hash=False)
    anisotropy: Anisotropy = field(default=0.0, hash=False)
    axial: float = 1.0
    ising: bool = False
    dmi: Sequence[float] = field(default=(), hash=False)
    dmi_axis: Literal["interface", "bulk"] = "interface"
    dipoles: bool = False
    mass: float | None = None
    debye: float | None = None
    atoms: float = 1.0

    def __post_init__(self) -> None:
        if not len(self.exchange):
            raise ValueError("the material needs at least one exchange constant")
        for name in ("mass", "debye", "atoms"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"{name} has to be positive")
        if not np.all(self.moments > 0):
            raise ValueError("moment has to be positive")
        if not np.all(np.isfinite(self._constants)):
            raise ValueError("the anisotropy has to be a number")
        if not np.all(np.isfinite([bond.exchange for bond in self.bonds])):
            raise ValueError("the exchange has to be a number")
        if self.dmi_axis not in ("interface", "bulk"):
            raise ValueError("dmi_axis has to be 'interface' or 'bulk'")
        if not np.all(np.isfinite([bond.dmi for bond in self.bonds])):
            raise ValueError("the Dzyaloshinskii-Moriya exchange has to be a number")
        if self.dipoles and not self.ising and not self.easy_axis and not self._coupled:
            raise ValueError("dipoles without an easy axis need some exchange")
        if self.ising and self.twisted:
            raise ValueError("spins that only point up or down have no Dzyaloshinskii-Moriya part")

    def _each(self, value: float | Mapping[str, float]) -> NDArray[np.float64]:
        """Value of a quantity for each atom of the cell."""
        kinds = self.crystal.kinds
        if not isinstance(value, Mapping):
            return np.full(len(kinds), float(value))
        if set(value) != set(kinds):
            raise ValueError(f"the kinds of atoms are {sorted(set(kinds))}")
        return np.array([float(value[kind]) for kind in kinds])

    @property
    def moments(self) -> NDArray[np.float64]:
        """Moment of each atom of the cell in Bohr magnetons."""
        return self._each(self.moment)

    @cached_property
    def _constants(self) -> NDArray[np.float64]:
        """The three constants of the anisotropy of each atom of the cell in meV."""
        values: Any = self.anisotropy
        if not isinstance(values, Mapping):
            values = dict.fromkeys(self.crystal.kinds, values)
        full = {}
        for kind, value in values.items():
            numbers = np.atleast_1d(np.asarray(value, dtype=float))
            if numbers.ndim != 1 or not 1 <= len(numbers) <= 3:
                raise ValueError("the anisotropy has one, two or three numbers for each atom")
            full[kind] = np.pad(numbers, (0, 3 - len(numbers)))
        return np.stack([self._each({k: v[n] for k, v in full.items()}) for n in range(3)], axis=1)

    @property
    def anisotropies(self) -> NDArray[np.float64]:
        """First constant of the anisotropy of each atom of the cell in meV."""
        return np.asarray(self._constants[:, 0])

    @property
    def easy_axis(self) -> bool:
        """Whether the spins prefer the axis z to the plane across it."""
        return self.ising or self.axial > 1 or bool(np.any(self._constants.sum(axis=1) > 0))

    @cached_property
    def twisted(self) -> bool:
        """Whether there is Dzyaloshinskii-Moriya exchange."""
        return bool(np.any([bond.dmi for bond in self.bonds]))

    @cached_property
    def _coupled(self) -> bool:
        """Whether there is any exchange."""
        return self.twisted or bool(np.any([bond.exchange for bond in self.bonds]))

    @cached_property
    def bonds(self) -> tuple[Bond, ...]:
        """All the bonds of the atoms of a cell, with each pair once."""
        bonds = self._isotropic_bonds()
        return add_dmi(self.crystal, bonds, self.dmi, self.dmi_axis) if len(self.dmi) else bonds

    def _isotropic_bonds(self) -> tuple[Bond, ...]:
        crystal, exchange = self.crystal, self.exchange
        if isinstance(exchange, Mapping):
            if len(next(iter(exchange))) != 3:
                raise ValueError("the exchange needs vectors, or two kinds and a distance")
            if isinstance(next(iter(exchange))[0], str):
                both = bonds_by_kinds(
                    crystal, cast("Mapping[tuple[str, str, float], float]", exchange)
                )
            else:
                vectors = np.array(crystal.vectors)
                if not (
                    vectors.shape == (3, 3)
                    and np.allclose(vectors, vectors[0, 0] * np.eye(3))
                    and vectors[0, 0] > 0
                ):
                    raise ValueError("exchange by vectors needs a cubic cell")
                both = bonds_by_vectors(
                    crystal, cast("Mapping[tuple[float, float, float], float]", exchange)
                )
        elif isinstance(exchange[0], Bond):
            once = tuple(Bond(*bond) for bond in cast("Sequence[Bond]", exchange))
            seen = {bond[:3] for bond in once} | {bond.reverse[:3] for bond in once}
            if len(seen) != 2 * len(once):
                raise ValueError("each pair of atoms has to be once in the bonds")
            for bond in once:
                if len(bond.cell) != crystal.dimension:
                    raise ValueError(f"the cell of each bond needs {crystal.dimension} numbers")
                if not (0 <= bond.start < crystal.atoms and 0 <= bond.end < crystal.atoms):
                    raise ValueError(f"the atoms of the bonds go from 0 to {crystal.atoms - 1}")
            return once
        else:
            both = bonds_by_shells(crystal, cast("Sequence[float]", exchange))
        return tuple(bond for bond in both if bond[:3] < bond.reverse[:3])

    @cached_property
    def order(self) -> Order:
        """How the spins point at zero temperature.

        Examples
        --------
        >>> from magmats import cubic
        >>> Material("model", cubic(), [-1.0]).order.waves
        ((0.5, 0.5, 0.5),)
        """
        dimension, atoms = self.crystal.dimension, self.crystal.atoms
        if not self._coupled and not (self.dipoles and self.easy_axis):
            return Order("none", ((0.0,) * dimension,), np.ones((1, atoms)), 0.0)
        halves = np.array(list(product((0.0, 0.5), repeat=dimension)))
        pairs = self._exchange_of_waves(halves).real
        simple = self._strength(halves)
        best = float(simple.max())
        # Only the exchange decides if there is a spiral.
        spirals = self._spirals(halves[np.argmax(simple)], best)
        if len(spirals) and self._turns(spirals[0], best):
            return self._spiral(spirals, halves[np.argmax(simple)])
        if self.dipoles and self.easy_axis:
            # The spins point along the axis z, so only this component of the force counts.
            pairs = pairs * (self.axial if self.ising else max(self.axial, 1.0))
            pairs += self._dipoles_of_waves(halves)
            best = float(np.linalg.eigvalsh(pairs).max()) / (1 if self.ising else 3)
        values, vectors = np.linalg.eigh(pairs)
        # The constants of first principles have some noise, so equivalent patterns can differ.
        waves, modes = np.nonzero(values > values.max() - 0.01 * abs(values.max()))
        amplitudes = np.array([vectors[q, :, m] for q, m in zip(waves, modes, strict=True)])
        amplitudes *= np.where(amplitudes @ self.moments < -1e-9, -1, 1)[:, None]
        if len(amplitudes) == 1:
            amplitudes *= atoms / np.abs(amplitudes).sum()
        else:
            amplitudes *= atoms**0.5
        name = "antiferromagnet"
        if len(spirals) and self.ising:
            name = "other"
        elif len(waves) == 1 and not halves[waves[0]].any():
            net = np.sign(np.round(amplitudes[0], 9)) @ self.moments
            if np.all(amplitudes > -1e-9):
                name = "ferromagnet"
            elif abs(net) > 1e-3 * self.moments.sum():
                name = "ferrimagnet"
        return Order(
            name,
            tuple(tuple(map(float, halves[q])) for q in waves),
            amplitudes,
            best / BOLTZMANN,
        )

    def _spirals(self, simple: NDArray[np.float64], best: float) -> NDArray[np.float64]:
        """Waves with more strength than the best one of 0 and 1/2, or none.

        The strength is known in a grid, and also in rings around the simple wave, because a weak
        Dzyaloshinskii-Moriya exchange makes long spirals. From the highest points it goes uphill
        with steps that get smaller.
        """
        dimension = self.crystal.dimension
        if not self.twisted and all(bond.exchange >= 0 for bond in self.bonds):
            return np.empty((0, dimension))  # all the pairs already have the least energy
        parts = np.array(list(product(np.arange(12) / 12, repeat=dimension)))
        around = np.array([one for one in product((-1, 0, 1), repeat=dimension) if any(one)])
        rings = [simple + around * size for size in (0.003, 0.01, 0.03)]
        waves = np.concatenate([parts, *rings])
        strength = np.concatenate(
            [self._strength(some) for some in np.array_split(waves, max(1, len(waves) // 200))]
        )
        kept = np.argsort(-strength)[: 12 + len(around)]
        waves, strength = waves[kept], strength[kept]
        steps = np.full(len(waves), 1 / 36)
        moves = np.array(list(product((-1, 0, 1), repeat=dimension)))
        while steps.max() > 1e-7:
            near = waves[:, None] + steps[:, None, None] * moves
            values = self._strength(near.reshape(-1, dimension)).reshape(len(waves), -1)
            higher = values.max(axis=1) > strength + 1e-13 * abs(best)
            chosen = values.argmax(axis=1)
            waves = np.where(higher[:, None], near[np.arange(len(waves)), chosen], waves)
            strength = np.maximum(strength, values.max(axis=1))
            steps = np.where(higher, steps, steps / 2)
        gain = strength.max() - best
        if gain <= 1e-6 * abs(best):
            return np.empty((0, dimension))
        found: list[NDArray[np.float64]] = []
        for wave in waves[strength > strength.max() - 0.05 * gain]:
            # A wave and its opposite are the same pattern.
            gaps = [(sign * wave - other + 0.5) % 1 - 0.5 for other in found for sign in (1, -1)]
            if all(np.abs(gap).max() > 1e-3 for gap in gaps):
                found.append(wave)
        return np.array(found)

    def _helix(self, wave: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Spin of each atom of the cell in a spiral. The real part is the spin of the cell zero."""
        if self.twisted:
            vectors = np.linalg.eigh(self._tensor_of_waves(wave[None])[0])[1]
            return np.asarray(vectors[:, -1].reshape(-1, 3))
        vectors = np.linalg.eigh(self._exchange_of_waves(wave[None])[0])[1]
        plane = [1, 0, -1j] if self.easy_axis else [1, -1j, 0]
        return np.asarray(vectors[:, -1:] * np.array(plane))

    def _turns(self, wave: NDArray[np.float64], best: float) -> bool:
        """Whether a spiral has less energy than the best simple pattern, with the anisotropy.

        A spiral has spins far from the easy directions. In a long one they are fewer, because it
        turns fast there, and in this limit the condition is exact.
        """
        if self.ising:
            return False
        energy = 1.5 * float(self._strength(wave[None])[0])
        if not self.twisted and self.axial > 1:
            energy *= (1 + self.axial) / (2 * self.axial)
        parts = np.abs(self._helix(wave)) ** 2
        along = parts[:, 2] / np.maximum(parts.sum(axis=1), 1e-300)
        values = self._constants.sum(axis=1)
        cost = np.where(values > 0, values * (1 - along), -values * along).mean()
        return bool(energy - 1.5 * best > 8 / np.pi**2 * cost)

    def _spiral(self, waves: NDArray[np.float64], simple: NDArray[np.float64]) -> Order:
        """Order with the waves of some spirals."""
        atoms, twelve = self.crystal.atoms, np.arange(1, 13)
        for wave in waves:
            for i, one in enumerate(wave % 1):
                near = np.round(one * twelve) / twelve
                close = np.flatnonzero(np.abs(near - one) < 1e-5)
                wave[i] = near[close[0]] % 1 if len(close) else one
        slow = (waves[0] - simple + 0.5) % 1 - 0.5
        turn = slow if np.abs(slow).max() < 0.1 else (waves[0] + 0.5) % 1 - 0.5
        inverse = np.linalg.inv(self.crystal._frame()).T[: self.crystal.dimension]
        kept, amplitudes = [], []
        if self.twisted:
            # The angle between the atoms of the cell can be different in each direction, so each
            # atom has its own wave.
            for wave in waves:
                kept += [wave] * atoms
                amplitudes += list(np.eye(atoms, dtype=complex) * atoms**0.5)
        else:
            for wave in waves:
                values, vectors = np.linalg.eigh(self._exchange_of_waves(wave[None])[0])
                for mode in np.flatnonzero(values > values[-1] - 1e-6 * abs(values[-1])):
                    kept.append(wave)
                    amplitudes.append(vectors[:, mode] * atoms**0.5)
        return Order(
            "spiral" if len(waves) <= 12 else "other",
            tuple(tuple(map(float, wave)) for wave in kept),
            np.array(amplitudes),
            float(self._strength(waves).max()) / BOLTZMANN,
            float(1 / np.linalg.norm(turn @ inverse)),
        )

    @cached_property
    def _arrays(self) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        """Cells, exchange and Dzyaloshinskii-Moriya vectors of all the bonds."""
        cells = np.array([bond.cell for bond in self.bonds], dtype=np.int64)
        exchange = np.array([bond.exchange for bond in self.bonds])
        return cells, exchange, np.array([bond.dmi for bond in self.bonds])

    def _exchange_of_waves(self, waves: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Matrix of the exchange between the atoms of the cell for each wave."""
        out = np.zeros((len(waves), self.crystal.atoms, self.crystal.atoms), dtype=complex)
        cells, exchange, _ = self._arrays
        phases = exchange * np.exp(2j * np.pi * waves @ cells.T)
        for k, bond in enumerate(self.bonds):
            out[:, bond.start, bond.end] += phases[:, k]
            out[:, bond.end, bond.start] += phases[:, k].conj()
        return out

    def _dipoles_of_waves(self, waves: NDArray[np.float64]) -> NDArray[np.float64]:
        """Matrix of the force between dipoles that point along the axis z, for each wave."""
        crystal, atoms = self.crystal, self.crystal.atoms
        steps = (crystal.places[None] - crystal.places[:, None]).reshape(-1, 3)
        vectors = np.array(crystal.vectors)
        if crystal.dimension == 3:
            sums = lattice_sums(vectors, steps, waves)[:, :, 2, 2].real
        else:
            # Two cells in each direction, with the signs of each wave.
            cells = np.array(list(product((0, 1), repeat=crystal.dimension)))
            places = (steps[:, None] + cells @ vectors).reshape(-1, 3)
            parts = lattice_sums(2 * vectors, places)[0, :, 2, 2].real.reshape(len(steps), -1)
            sums = np.cos(2 * np.pi * waves @ cells.T) @ parts.T
        both = np.outer(self.moments, self.moments)
        return np.asarray(DIPOLE * both * sums.reshape(len(waves), atoms, atoms))

    def _tensor_of_waves(self, waves: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Return the same matrix for the three components of each spin."""
        atoms = self.crystal.atoms
        out = np.zeros((len(waves), atoms, 3, atoms, 3), dtype=complex)
        cells, exchange, dmi = self._arrays
        phases = np.exp(2j * np.pi * waves @ cells.T)
        x, y, z = dmi.T
        none = np.zeros(len(exchange))
        tensors = np.array([[none, z, -y], [-z, none, x], [y, -x, none]]).transpose(2, 0, 1)
        tensors += exchange[:, None, None] * np.diag([1, 1, self.axial])
        for k, bond in enumerate(self.bonds):
            part = phases[:, k, None, None] * tensors[k]
            out[:, bond.start, :, bond.end] += part
            out[:, bond.end, :, bond.start] += part.conj().transpose(0, 2, 1)
        return out.reshape(len(waves), 3 * atoms, 3 * atoms)

    def _strength(self, waves: NDArray[np.float64]) -> NDArray[np.float64]:
        """Temperature of mean field of each wave, in meV."""
        if self.twisted:
            return np.asarray(np.linalg.eigvalsh(self._tensor_of_waves(waves))[:, -1] / 3)
        easy = self.axial if self.ising else max(self.axial, 1.0) / 3
        return np.asarray(np.linalg.eigvalsh(self._exchange_of_waves(waves))[:, -1] * easy)

    def block(self, size: int) -> tuple[int, ...]:
        """Cells of a block where the pattern of the spins has a whole number of turns.

        In each direction there are between ``size`` and twice as many. If the spins of the next
        cell are opposite, the number is even.

        Examples
        --------
        >>> from magmats import triangular
        >>> Material("120 degrees", triangular(), [-1.0]).block(8)
        (9, 9)
        """
        dimension = self.crystal.dimension
        if self.order.name != "spiral":
            return (size + size % 2 * bool(np.any(self.order.waves)),) * dimension
        waves = np.unique(np.array(self.order.waves), axis=0)
        options = []
        for one in waves.T:
            numbers = np.arange(size, 2 * size + 1)
            gaps = np.abs(numbers[:, None] * one - np.round(numbers[:, None] * one)).max(axis=1)
            options.append(numbers[np.argsort(gaps / numbers, kind="stable")[:8]])
        shapes = sorted(product(*options), key=lambda shape: (int(np.prod(shape)), shape))
        best = min(shapes, key=lambda shape: round(self._misfit(shape), 3))
        return tuple(int(n) for n in best)

    def _misfit(self, shape: Sequence[int]) -> float:
        """Part of the strength of a spiral that is lost in a block, up to one."""
        waves, cells = np.array(self.order.waves), np.array(shape)
        halves = np.array(list(product((0.0, 0.5), repeat=len(cells))))
        best = self.order.temperature * BOLTZMANN
        lost = best - self._strength(np.round(waves * cells) / cells).min()
        return float(lost / (best - self._strength(halves).max()))

    @property
    def mean_field(self) -> float:
        """Curie temperature in kelvin if each spin only sees the mean of the others.

        It is always too high. In a ferromagnet, the susceptibility far above the transition
        points to this temperature.
        """
        return self.order.temperature

    @property
    def entropy_unit(self) -> float:
        """Entropy of one Boltzmann constant for each magnetic atom, in J/(kg K)."""
        if self.mass is None:
            raise ValueError("the material needs its mass to give values for each kilogram")
        return 1000 * GAS / self.mass

    def table(
        self, shape: Sequence[int]
    ) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Neighbours, exchange in kelvin across and along the axis z, and the vectors of the DMI.

        Without Dzyaloshinskii-Moriya exchange the last one has no columns.
        """
        neighbours, values, dmi = neighbour_table(self.crystal, shape, self.bonds)
        values, dmi = values / BOLTZMANN, dmi / BOLTZMANN
        across = values * (0.0 if self.ising else 1.0)
        return neighbours, across, values * self.axial, dmi if self.twisted else dmi[:, :0]

    def scaled(self, factor: float) -> Material:
        """Return the same material with all its energies multiplied by a number."""
        if self.dipoles:
            raise ValueError("the force between dipoles comes from the moments, so it has no scale")
        exchange: Exchange
        if isinstance(self.exchange, Mapping):
            exchange = cast(
                "Exchange", {key: value * factor for key, value in self.exchange.items()}
            )
        elif isinstance(self.exchange[0], Bond):
            exchange = [
                bond._replace(
                    exchange=bond.exchange * factor,
                    dmi=(bond.dmi[0] * factor, bond.dmi[1] * factor, bond.dmi[2] * factor),
                )
                for bond in cast("Sequence[Bond]", self.exchange)
            ]
        else:
            exchange = [value * factor for value in cast("Sequence[float]", self.exchange)]
        anisotropy: Anisotropy
        if isinstance(self.anisotropy, Mapping):
            anisotropy = {kind: _times(value, factor) for kind, value in self.anisotropy.items()}
        else:
            anisotropy = _times(self.anisotropy, factor)
        dmi = tuple(value * factor for value in self.dmi)
        return replace(self, exchange=exchange, anisotropy=anisotropy, dmi=dmi)


def _times(value: float | Sequence[float], factor: float) -> float | tuple[float, ...]:
    """Multiply one number, or each one of several."""
    if isinstance(value, Sequence):
        return tuple(one * factor for one in value)
    return value * factor


def film(material: Material, cells: int) -> Material:
    """Cut a film of a material, with free surfaces across the last vector of its cell.

    The exchange near the surfaces is the one of the interior. In a film the spins need an easy
    axis to order, so give the material an ``anisotropy``.

    Parameters
    ----------
    material
        Material that repeats in three directions.
    cells
        Number of cells across the film.

    Examples
    --------
    >>> from magmats import cubic
    >>> thin = film(Material("model", cubic(), [1.0], ising=True), 2)
    >>> thin.crystal.dimension, thin.crystal.atoms, len(thin.bonds)
    (2, 2, 5)
    """
    crystal = material.crystal
    if crystal.dimension != 3:
        raise ValueError("a film needs a material that repeats in three directions")
    if cells < 1:
        raise ValueError("a film needs at least one cell")
    layer = Crystal(crystal.vectors[:2])
    places = [crystal.places + n * np.array(crystal.vectors[2]) for n in range(cells)]
    positions = np.concatenate(places) @ np.linalg.inv(layer._frame())
    bonds = [
        Bond(
            bond.start + n * crystal.atoms,
            bond.end + (n + bond.cell[2]) * crystal.atoms,
            bond.cell[:2],
            bond.exchange,
            bond.dmi,
        )
        for n in range(cells)
        for bond in material.bonds
        if 0 <= n + bond.cell[2] < cells
    ]
    return replace(
        material,
        name=f"film of {material.name}",
        crystal=Crystal(layer.vectors, tuple(map(tuple, positions)), crystal.kinds * cells),
        exchange=bonds,
        dmi=(),
    )


def _pajda(
    values: Mapping[tuple[float, float, float], float],
) -> dict[tuple[float, float, float], float]:
    """Change constants in mRy that count each pair twice, as in the paper, to meV and once."""
    return {vector: 2 * _RYDBERG * value for vector, value in values.items()}


def iron() -> Material:
    """Return iron, with the exchange of ten shells from first principles.

    M. Pajda, J. Kudrnovský, I. Turek, V. Drchal and P. Bruno, *Physical Review B* **64**, 174402
    (2001).
    """
    exchange = {
        (0.5, 0.5, 0.5): 1.432, (1, 0, 0): 0.815, (1, 1, 0): -0.016, (1.5, 0.5, 0.5): -0.126,
        (1, 1, 1): -0.146, (2, 0, 0): 0.062, (1.5, 1.5, 0.5): 0.001, (2, 1, 0): 0.015,
        (2, 1, 1): -0.032, (1.5, 1.5, 1.5): 0.187,
    }  # fmt: skip
    return Material("iron", bcc(2.866), _pajda(exchange), 2.22, mass=55.845, debye=470)


def cobalt() -> Material:
    """Return cobalt with cubic cells, with the exchange of ten shells of Pajda et al. (2001)."""
    exchange = {
        (0.5, 0.5, 0): 1.085, (1, 0, 0): 0.110, (1, 0.5, 0.5): 0.116, (1, 1, 0): -0.090,
        (1.5, 0.5, 0): 0.026, (1, 1, 1): 0.043, (1.5, 1, 0.5): -0.024, (2, 0, 0): 0.012,
        (1.5, 1.5, 0): 0.026, (2, 0.5, 0.5): 0.006,
    }  # fmt: skip
    return Material("cobalt", fcc(3.544), _pajda(exchange), 1.72, mass=58.933, debye=445)


def nickel() -> Material:
    """Return nickel, with the exchange of ten shells of Pajda et al. (2001).

    The Curie temperature of these constants is about half of the real one, also in the paper.
    """
    exchange = {
        (0.5, 0.5, 0): 0.206, (1, 0, 0): 0.006, (1, 0.5, 0.5): 0.026, (1, 1, 0): 0.012,
        (1.5, 0.5, 0): 0.003, (1, 1, 1): -0.003, (1.5, 1, 0.5): 0.007, (2, 0, 0): -0.001,
        (1.5, 1.5, 0): -0.011, (2, 0.5, 0.5): 0.001,
    }  # fmt: skip
    return Material("nickel", fcc(3.524), _pajda(exchange), 0.616, mass=58.693, debye=450)


def gadolinium(curie: float = 293.0) -> Material:
    """Return gadolinium, with exchange between nearest neighbours that gives a Curie temperature.

    The ratio between both comes from a simulation of this package.
    """
    exchange = [BOLTZMANN * curie / 3.176]
    return Material("gadolinium", hcp(3.636, 5.783), exchange, 7.55, mass=157.25, debye=200)


def chromium_triiodide() -> Material:
    """Return one layer of CrI3, with the constants of Torelli and Olsen.

    D. Torelli and T. Olsen, *2D Materials* **6**, 015028 (2018).
    """
    spin = 1.5
    exchange, axial, single = 3.25, 0.22, 0.056
    return Material(
        "chromium triiodide", honeycomb(6.87), [exchange * spin**2], 3.0, single * spin**2,
        (exchange + axial) / exchange, mass=432.71, atoms=4,
    )  # fmt: skip


def palladium_iron_iridium() -> Material:
    """Return a layer of iron between palladium and iridium, which has skyrmions in a field.

    The constants are from first principles, for nine shells of a layer of iron on a (111)
    surface. The paper counts each pair twice. M. Böttcher, S. Heinze, S. Egorov, J. Sinova and
    B. Dupé, *New Journal of Physics* **20**, 103014 (2018).
    """
    exchange = [14.40, -2.48, -2.69, 0.52, 0.74, 0.28, 0.16, -0.57, -0.21]
    return Material(
        "palladium iron iridium", triangular(2.7), [2 * value for value in exchange], 3.0, 0.7,
        dmi=(2.0,),
    )  # fmt: skip


def yttrium_iron_garnet() -> Material:
    """Return the ferrimagnet Y3Fe5O12, or YIG, with the constants of Barker and Bauer.

    They are J S (S + 1) for spins of 5/2, so the critical temperature has the factor of the
    quantum spins inside. For the spin waves, use ``magnons(material, waves, spin=3.5)``.

    J. Barker and G. E. W. Bauer, *Physical Review Letters* **117**, 217201 (2016).
    """
    joule = 1 / 1.602176634e-22  # meV
    side = 12.376
    exchange = {
        ("a", "d", side * 5**0.5 / 8): -9.60e-21 * joule,
        ("d", "d", side * 6**0.5 / 8): -3.24e-21 * joule,
        ("a", "a", side * 3**0.5 / 4): -0.92e-21 * joule,
    }
    return Material("yttrium iron garnet", garnet(side), exchange, 5.0, mass=147.59, atoms=4)


def neodymium_iron_boron() -> Material:
    """Return Nd2Fe14B, the strongest permanent magnet, with constants of first principles.

    The exchange has the pairs of iron, and of iron and neodymium, up to 3.52 angstrom. I read
    it from the figure of the paper, which counts each pair twice. The anisotropy of neodymium
    comes from its crystal field, and the moments include the small one of its outer electrons.

    The anisotropy of the iron is too large. Its constants add to 4.85 meV for each formula, and the
    calculation that they come from gives 0.62 meV, as V. T. C. Lai and C. E. Patrick explain in
    arXiv:2603.29476. For this compound `rare_earth_magnet` is better.

    The critical temperature of these constants is 878 K, and the measured one is 585 K. For the
    properties at a real temperature, use ``permanent_magnet(material, temperatures, curie=585,
    metal=["Fe"])``.

    Y. Toga, M. Matsumoto, S. Miyashita, H. Akai, S. Doi, T. Miyake and A. Sakuma, *Physical
    Review B* **94**, 174433 (2016).
    """
    side, height = 8.80, 12.19
    # One place of each kind, its moment and its anisotropy in meV.
    crystal_field = _crystal_field(4.5, (295.3, -29.5, -22.8), (-7 / 1089, -136 / 467181,
                                                                -1615 / 42513471))  # fmt: skip
    sites: dict[str, tuple[tuple[float, float, float], float, float | tuple[float, ...]]] = {
        "Nd f": ((0.266, 0.266, 0), 2.86, crystal_field),
        "Nd g": ((0.139, -0.139, 0), 2.871, crystal_field),
        "Fe k1": ((0.224, 0.568, 0.128), 2.063, 0.55),
        "Fe k2": ((0.039, 0.359, 0.176), 2.206, 0.38),
        "Fe j1": ((0.097, 0.097, 0.205), 2.298, 1.07),
        "Fe j2": ((0.318, 0.318, 0.247), 2.629, 0.58),
        "Fe e": ((0.5, 0.5, 0.113), 1.874, -0.03),
        "Fe c": ((0, 0.5, 0), 2.531, -2.14),
    }
    exchange = {
        ("Fe c", "Fe k1", 2.585): 40.17,
        ("Fe c", "Fe k2", 2.502): 40.76,
        ("Fe e", "Fe e", 2.755): 30.76,
        ("Fe e", "Fe j1", 2.526): 16.24,
        ("Fe e", "Fe j2", 2.793): 21.28,
        ("Fe e", "Fe k1", 2.508): 44.68,
        ("Fe j1", "Fe j1", 2.415): 19.66,
        ("Fe j1", "Fe j2", 2.633): 33.62,
        ("Fe j1", "Fe j2", 2.798): 27.61,
        ("Fe j1", "Fe k1", 2.587): 16.49,
        ("Fe j1", "Fe k2", 2.388): 41.92,
        ("Fe j2", "Fe k1", 2.702): 28.50,
        ("Fe j2", "Fe k1", 2.762): 24.58,
        ("Fe j2", "Fe k2", 2.629): 34.11,
        ("Fe j2", "Fe k2", 2.663): 30.99,
        ("Fe k1", "Fe k1", 2.589): 42.67,
        ("Fe k1", "Fe k1", 3.121): 25.03,
        ("Fe k1", "Fe k2", 2.472): 33.19,
        ("Fe k1", "Fe k2", 2.512): 20.33,
        ("Fe k1", "Fe k2", 2.525): 26.46,
        ("Fe k2", "Fe k2", 2.563): 18.75,
        ("Fe k2", "Fe k2", 2.575): 25.08,
        ("Fe c", "Nd f", 3.118): 5.67,
        ("Fe c", "Nd g", 3.404): 3.06,
        ("Fe e", "Nd f", 3.222): 1.60,
        ("Fe j1", "Nd f", 3.267): 7.11,
        ("Fe j1", "Nd g", 3.271): 5.22,
        ("Fe j2", "Nd f", 3.080): 4.21,
        ("Fe j2", "Nd g", 3.130): 2.86,
        ("Fe k1", "Nd f", 3.104): 3.04,
        ("Fe k1", "Nd g", 3.106): 1.97,
        ("Fe k2", "Nd f", 3.044): 6.35,
        ("Fe k2", "Nd g", 3.287): 4.02,
    }
    positions, kinds = [], []
    for kind, ((x, y, z), _, _) in sites.items():
        # The symmetry of the crystal, P4_2/mnm.
        half = [(x, y, z), (-x, -y, z), (y, x, -z), (-y, -x, -z)]
        half += [(0.5 - y, 0.5 + x, 0.5 + z), (0.5 + y, 0.5 - x, 0.5 + z)]
        half += [(0.5 - x, 0.5 + y, 0.5 - z), (0.5 + x, 0.5 - y, 0.5 - z)]
        every = np.concatenate([half, -np.array(half)])
        inside = np.unique(np.round(every * 1000).astype(int) % 1000, axis=0) / 1000
        kinds += [kind] * len(inside)
        positions += inside.tolist()
    vectors = ((side, 0.0, 0.0), (0.0, side, 0.0), (0.0, 0.0, height))
    return Material(
        "neodymium iron boron", Crystal(vectors, tuple(map(tuple, positions)), tuple(kinds)),
        exchange, {kind: site[1] for kind, site in sites.items()},
        {kind: site[2] for kind, site in sites.items()},
    )  # fmt: skip


def _crystal_field(
    spin: float, field: Sequence[float], factors: Sequence[float]
) -> tuple[float, float, float]:
    """Constants in meV of an ion with a large moment, from its crystal field in kelvin.

    The operators of Stevens have a vector with the length of the spin instead of a quantum one.
    """
    square = spin**2
    second, fourth, sixth = (a * b * BOLTZMANN for a, b in zip(field, factors, strict=True))
    # The powers 2, 4 and 6 of the cosine of the angle.
    two = 3 * square * second + (25 - 30 * square) * square * fourth
    two += (105 * square**2 - 525 * square + 294) * square * sixth
    four = 35 * square**2 * fourth + (735 - 315 * square) * square**2 * sixth
    six = 231 * square**3 * sixth
    return -(two + 2 * four + 3 * six), four + 3 * six, -six
