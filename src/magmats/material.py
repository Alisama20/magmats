"""Magnetic materials: a crystal, its exchange constants and its moments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from .crystal import (
    Bond,
    Crystal,
    bcc,
    bonds_by_kinds,
    bonds_by_shells,
    bonds_by_vectors,
    fcc,
    garnet,
    hcp,
    honeycomb,
    neighbour_table,
)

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


@dataclass(frozen=True)
class Order:
    """How the spins of a material point at zero temperature.

    It is the pattern that appears first when the material gets cold, in the theory of mean
    field.

    Attributes
    ----------
    name
        ``"ferromagnet"``, ``"antiferromagnet"``, ``"ferrimagnet"``, ``"other"`` if the pattern
        does not repeat in one or two cells, such as a spiral, or ``"none"`` without exchange.
    waves
        Wave of each pattern. In each direction it is 0 if the cells are equal, and 1/2 if the
        spins of the next cell are opposite. Some materials have several equivalent patterns.
    amplitudes
        Spin of each atom of the cell in each pattern.
    temperature
        Temperature in kelvin where the pattern appears in the theory of mean field.
    """

    name: str
    waves: tuple[tuple[float, ...], ...]
    amplitudes: NDArray[np.float64]
    temperature: float


@dataclass(frozen=True)
class Material:
    r"""A magnetic material.

    The spins are unit vectors :math:`e_i` and the energy is

    .. math:: E = -\sum_{i<j} J_{ij}\,(e_i^x e_j^x + e_i^y e_j^y + a\,e_i^z e_j^z)
              - \sum_i K_i (e_i^z)^2 - \sum_i \mu_i B e_i^z .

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
        positive the axis z is easy.
    axial
        Ratio :math:`a` between the exchange of the component z and the one of the others.
    ising
        The spins only point up or down.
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
    anisotropy: float | Mapping[str, float] = field(default=0.0, hash=False)
    axial: float = 1.0
    ising: bool = False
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
        if not np.all(np.isfinite([bond.exchange for bond in self.bonds])):
            raise ValueError("the exchange has to be a number")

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

    @property
    def anisotropies(self) -> NDArray[np.float64]:
        """Anisotropy of each atom of the cell in meV."""
        return self._each(self.anisotropy)

    @property
    def easy_axis(self) -> bool:
        """Whether the spins prefer the axis z."""
        return self.ising or self.axial > 1 or bool(np.any(self.anisotropies > 0))

    @cached_property
    def bonds(self) -> tuple[Bond, ...]:
        """All the bonds of the atoms of a cell, with each pair once."""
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
        if not any(bond.exchange for bond in self.bonds):
            return Order("none", ((0.0,) * dimension,), np.ones((1, atoms)), 0.0)
        halves = np.array(list(product((0.0, 0.5), repeat=dimension)))
        values, vectors = np.linalg.eigh(self._exchange_of_waves(halves).real)
        best = values.max()
        easy = self.axial if self.ising else max(self.axial, 1.0) / 3
        # Twelve parts have all the simple waves, such as the ones of a third and a fourth.
        parts = np.array(list(product(np.arange(12) / 12, repeat=dimension)))
        highest = max(
            np.linalg.eigvalsh(self._exchange_of_waves(some)).max()
            for some in np.array_split(parts, max(1, len(parts) // 200))
        )
        # The constants of first principles have some noise, so equivalent patterns can differ.
        waves, modes = np.nonzero(values > best - 0.01 * abs(best))
        amplitudes = np.array([vectors[q, :, m] for q, m in zip(waves, modes, strict=True)])
        amplitudes *= np.where(amplitudes @ self.moments < -1e-9, -1, 1)[:, None]
        if len(amplitudes) == 1:
            amplitudes *= atoms / np.abs(amplitudes).sum()
        else:
            amplitudes *= atoms**0.5
        name = "antiferromagnet"
        if highest > best + 1e-6 * abs(best):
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
            float(best * easy / BOLTZMANN),
        )

    def _exchange_of_waves(self, waves: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Matrix of the exchange between the atoms of the cell for each wave."""
        out = np.zeros((len(waves), self.crystal.atoms, self.crystal.atoms), dtype=complex)
        cells = np.array([bond.cell for bond in self.bonds])
        phases = np.exp(2j * np.pi * waves @ cells.T)
        for k, bond in enumerate(self.bonds):
            out[:, bond.start, bond.end] += bond.exchange * phases[:, k]
            out[:, bond.end, bond.start] += bond.exchange * phases[:, k].conj()
        return out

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
    ) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
        """Neighbours, and exchange in kelvin across and along the axis z."""
        neighbours, values = neighbour_table(self.crystal, shape, self.bonds)
        values = values / BOLTZMANN
        return neighbours, values * (0.0 if self.ising else 1.0), values * self.axial

    def scaled(self, factor: float) -> Material:
        """Return the same material with all its energies multiplied by a number."""
        exchange: Exchange
        if isinstance(self.exchange, Mapping):
            exchange = cast(
                "Exchange", {key: value * factor for key, value in self.exchange.items()}
            )
        elif isinstance(self.exchange[0], Bond):
            exchange = [bond._replace(exchange=bond.exchange * factor) for bond in self.bonds]
        else:
            exchange = [value * factor for value in cast("Sequence[float]", self.exchange)]
        if isinstance(self.anisotropy, Mapping):
            anisotropy: float | Mapping[str, float] = {
                kind: value * factor for kind, value in self.anisotropy.items()
            }
        else:
            anisotropy = self.anisotropy * factor
        return replace(self, exchange=exchange, anisotropy=anisotropy)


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


def yttrium_iron_garnet() -> Material:
    """Return the ferrimagnet Y3Fe5O12, or YIG, with the constants of Barker and Bauer.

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
