"""What a material does: its Curie temperature, and how it cools with a field."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .crystal import Crystal
from .material import BOLTZMANN, MAGNETON, Material
from .quantum import LITTLE, _longer, _Order, _quantum_shift, _spins
from .simulate import _shape, simulate

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Curie:
    """Curie temperature of a material.

    Attributes
    ----------
    temperature, error
        Temperature in kelvin and its standard error. The error does not have the effect of the
        size of the blocks.
    sizes
        Cells in each direction of the small block and the large one. It is a number if it is the
        same in all the directions.
    temperatures
        Temperatures of the last simulation.
    cumulants, errors
        Cumulant of Binder of both blocks, and its error.
    classical
        Temperature in kelvin where the cumulants cross. With quantum spins it is a bit higher
        than ``temperature``, and without them it is the same.
    """

    temperature: float
    error: float
    sizes: tuple[int, int] | tuple[tuple[int, ...], tuple[int, ...]]
    temperatures: Array = dataclasses.field(repr=False)
    cumulants: Array = dataclasses.field(repr=False)
    errors: Array = dataclasses.field(repr=False)
    classical: float


def curie_temperature(
    material: Material,
    *,
    size: int | Sequence[int] | None = None,
    steps: int = 3000,
    copies: int = 4,
    seed: int | None = None,
    spin: float | Mapping[str, float] | None = None,
) -> Curie:
    """Find the temperature where the order of the spins of a material ends.

    It is the Curie temperature of a ferromagnet or a ferrimagnet, and the Neel temperature of an
    antiferromagnet.

    The cumulant of Binder of a block and of another one twice as wide are equal at the Curie
    temperature. Three simulations get closer and closer to it.

    Parameters
    ----------
    material
        The material.
    size
        Cells in each direction of the small block. By default it has about 500 atoms, and a
        whole number of turns of the spiral if there is one.
    steps, copies, seed
        As in `simulate`, for the last simulation.
    spin
        Length S of the quantum spin of each atom, or of each kind of atom, such as 1 in NiO. Use
        it with the constants of an insulator, for example from neutrons: the exchange is J S^2
        and the anisotropy is D S^2. Then the temperature is the one of quantum spins, with
        S (S + 1) in place of S^2 and with the first term of the rest of the quantum change. By
        default the spins are classical.

    Examples
    --------
    >>> from magmats import BOLTZMANN, Material, square
    >>> model = Material("Ising", square(), [BOLTZMANN], ising=True)
    >>> found = curie_temperature(model, size=8, steps=2000, seed=1)
    >>> abs(found.temperature - 2.269) < 0.05
    True
    """
    if spin is not None:
        if material.ising:
            raise ValueError("spins that only point up or down have no length S")
        lengths = _spins(material, spin)
        material = _longer(material, lengths)
    crystal = material.crystal
    if size is None:
        least = 4 if crystal.atoms <= 8 else 3
        size = max(least, round((500 / crystal.atoms) ** (1 / crystal.dimension)))
        size += size % 2 if np.any(material.order.waves) else 0
        size = material.block(size)
    small = _shape(material, size)
    if min(small) < 2:
        raise ValueError("size has to be at least two")
    if material.order.name == "none":
        raise ValueError("without exchange there is no Curie temperature")
    if material.order.name == "other":
        raise ValueError("there are too many patterns of the spins with the same energy")
    spiral = material.order.name == "spiral"
    if crystal.dimension < 3 and (spiral or not material.easy_axis):
        raise ValueError("a layer with a spiral or without an easy axis has no Curie temperature")
    seeds = iter(np.random.SeedSequence(seed).generate_state(40))
    one = material.easy_axis

    # Without order the cumulant goes to a limit that depends on the components of the order.
    components = len(material.order.waves) * (6 if spiral else 1 if one else 3)
    limit = 1 - (components + 2) / (3 * components)
    scan = material.mean_field * np.linspace(1.1, 0.1, 21)
    first = simulate(material, scan, size=small, steps=steps // 4, copies=copies, seed=next(seeds))
    ordered = np.flatnonzero(first.binder > (limit + 2 / 3) / 2)
    centre = scan[ordered[0]] if len(ordered) else 0.0
    sizes = (small, tuple(2 * n for n in small))
    for width, part in ((0.15, 2), (0.03, 1)):
        for _ in range(8):
            if centre < scan[-1]:
                raise ValueError("no Curie temperature above a tenth of the one of mean field")
            near = centre * np.linspace(1 - width, 1 + width, 9)
            runs = [
                simulate(material, near, size=n, steps=steps // part, copies=copies, seed=s)
                for n, s in zip(sizes, seeds, strict=False)
            ]
            cumulants = np.stack([run.binder for run in runs])
            errors = np.stack([run.binder_error for run in runs])
            gap, spread = cumulants[1] - cumulants[0], np.hypot(*errors) + 1e-12
            # The gap is positive below the Curie temperature and negative above it.
            below = int(np.argmax(np.concatenate([[0], np.cumsum(gap / spread)])))
            if 0 < below < len(near):
                centre = (near[below - 1] + near[below]) / 2
                break
            # The temperature is out of the window, so the window moves.
            centre = near[0] if below == 0 else near[-1]
    noise = np.random.default_rng(next(seeds)).standard_normal((200, len(near)))
    zeros = np.array([_zero(near, one, spread, centre) for one in gap + noise * spread])
    best, error = _zero(near, gap, spread, centre), float(zeros.std())
    classical = best
    if spin is not None:
        shift, extra = _quantum_shift(
            material, best, sizes[1], lengths, steps, copies, int(next(seeds))
        )
        best /= 1 + shift
        error = best * float(np.hypot(error / classical, extra / (1 + shift)))
    same = len(set(small)) == 1
    return Curie(
        best, error, (small[0], 2 * small[0]) if same else sizes, near, cumulants, errors, classical
    )


def _zero(temperatures: Array, gap: Array, error: Array, guess: float) -> float:
    """Temperature where a parabola through the gap is zero."""
    middle, scale = temperatures.mean(), np.ptp(temperatures) / 2
    roots = np.roots(np.polyfit((temperatures - middle) / scale, gap, 2, w=1 / error))
    real = roots.real[np.abs(roots.imag) < 1e-9]
    if not len(real):
        return guess
    found = middle + scale * real
    return float(np.clip(found[np.argmin(np.abs(found - guess))], *temperatures[[0, -1]]))


def calibrate(material: Material, curie: float, **options: int) -> Material:
    """Change the energies of a material by a factor, to get a Curie temperature that you know.

    Parameters
    ----------
    material
        A material whose exchange constants only have the correct ratios.
    curie
        Curie temperature in kelvin, from a measurement for example.
    options
        Options of `curie_temperature`.
    """
    if not curie > 0:
        raise ValueError("the Curie temperature has to be positive")
    return material.scaled(curie / curie_temperature(material, **options).temperature)


def quantum_exchange(
    material: Material,
    temperatures: ArrayLike,
    curie: float,
    *,
    metal: Sequence[str] | None = None,
    spin: float | Mapping[str, float] | None = None,
    **options: int | None,
) -> list[Material]:
    r"""Change the exchange at each temperature so classical spins have the order of a real magnet.

    A simulation of a hot metal has too much disorder: the magnetization of a real one is flat
    when it is cold, because its spin waves have quantum energies. Here the exchange is larger
    when the material is colder, and then a classical simulation at the real temperature has the
    order of the quantum waves. The only measurement is the critical temperature.

    Parameters
    ----------
    material
        A ferromagnet or a ferrimagnet.
    temperatures
        Real temperatures in kelvin, below the critical one.
    curie
        Measured critical temperature in kelvin.
    metal
        Kinds of atoms whose exchange changes, by default all. The first word of a kind is enough:
        ``["Fe"]`` is also ``"Fe c"``. It is for magnets of a metal and a rare earth. The rare
        earth has large spins and a weak exchange, so they are already almost classical.
    spin
        As in `quantum_temperatures`.
    options
        Options of `curie_temperature`, which runs once with the atoms of the metal.

    Returns
    -------
    materials
        One material for each temperature, to simulate at this temperature.

    Examples
    --------
    >>> from magmats import cubic
    >>> metal = Material("model", cubic(3), [20.0], moment=2)
    >>> (warm,) = quantum_exchange(metal, 300, 600, size=6, steps=400, copies=2, seed=1)
    >>> bool(warm.exchange[0].exchange > 1.5 * 20)
    True
    """
    kelvin = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if kelvin.ndim != 1 or not np.all((kelvin > 0) & (kelvin < curie)):
        raise ValueError("the temperatures have to be between zero and the critical one")
    if material.order.name not in ("ferromagnet", "ferrimagnet"):
        raise ValueError("the material has to be a ferromagnet or a ferrimagnet")
    kinds = material.crystal.kinds
    words = [{kind, kind.split(" ")[0]} for kind in kinds]
    for name in metal or ():
        if not any(name in both for both in words):
            raise ValueError(f"the material has no atoms {name!r}")
    chosen = [metal is None or bool(both & set(metal)) for both in words]
    host = _part(material, chosen)
    if host.crystal.dimension < 3 and not host.easy_axis:
        raise ValueError("a layer without an easy axis has no order")
    lengths = _spins(material, spin)[chosen]
    order = _Order(host, lengths, max(4, round((4000 / host.crystal.atoms) ** (1 / 3))))
    simulated = curie_temperature(host, **options).temperature  # type: ignore[arg-type]
    limits = [order.critical(function) for function in (order.classical, order.quantum)]
    out = []
    for one in kelvin / curie:
        target = brentq(lambda m, t=one: order.quantum(t * limits[1], m) - m, LITTLE, 1.0)
        # The temperature of the classical spins with this order. Almost at zero any one is good.
        same = 1e-3 * one
        if order.classical(same * limits[0], target) > target:
            same = brentq(lambda t, m=target: order.classical(t * limits[0], m) - m, same, 1.0)
        factor = one * curie / (same * simulated)
        bonds = [
            bond._replace(
                exchange=bond.exchange * factor, dmi=tuple(value * factor for value in bond.dmi)
            )
            if chosen[bond.start] and chosen[bond.end]
            else bond
            for bond in material.bonds
        ]
        out.append(replace(material, exchange=bonds, dmi=()))
    return out


def _part(material: Material, chosen: Sequence[bool]) -> Material:
    """Return the same material with only some of its atoms."""
    if all(chosen):
        return material
    crystal = material.crystal
    places = {old: new for new, old in enumerate(np.flatnonzero(chosen).tolist())}
    kinds = tuple(crystal.kinds[old] for old in places)
    bonds = [
        bond._replace(start=places[bond.start], end=places[bond.end])
        for bond in material.bonds
        if bond.start in places and bond.end in places
    ]
    if not bonds:
        raise ValueError("there is no exchange between these atoms")
    inside = Crystal(crystal.vectors, tuple(crystal.positions[old] for old in places), kinds)
    moment, anisotropy = material.moment, material.anisotropy
    if isinstance(moment, Mapping):
        moment = {kind: moment[kind] for kind in kinds}
    if isinstance(anisotropy, Mapping):
        anisotropy = {kind: anisotropy[kind] for kind in kinds}
    return replace(
        material, crystal=inside, exchange=bonds, moment=moment, anisotropy=anisotropy, dmi=()
    )


@dataclass(frozen=True)
class Cooling:
    """Magnetic cooling of a material, or magnetocaloric effect.

    Attributes
    ----------
    material
        The material.
    temperatures
        Temperatures in kelvin.
    field
        Final field in tesla. The first one is zero.
    entropy, error
        Change of the entropy with the field at a constant temperature, in J/(kg K), and its
        standard error. It is negative.
    heat
        Heat capacity of the spins at the final field, in J/(kg K).
    """

    material: Material
    temperatures: Array
    field: float
    entropy: Array
    error: Array
    heat: Array = dataclasses.field(repr=False)

    @property
    def rise(self) -> Array:
        """Rise of the temperature in kelvin if the material keeps its heat.

        The heat capacity is the one of the spins and the one of the lattice, from the theory of
        Debye.
        """
        material = self.material
        if material.debye is None:
            raise ValueError("the material needs its Debye temperature")
        lattice = material.atoms * material.entropy_unit * _debye(self.temperatures, material.debye)
        capacity = PchipInterpolator(self.temperatures, lattice + self.heat, extrapolate=True)
        out = np.empty(len(self.temperatures))
        for i, (start, change) in enumerate(zip(self.temperatures, self.entropy, strict=True)):
            # The heat that the spins lose goes to the lattice and to the spins themselves.
            end = start
            for _ in range(20):
                middle = (start + end) / 2
                end = start * float(np.exp(-change / capacity(min(middle, self.temperatures[-1]))))
            out[i] = end - start
        return out

    @property
    def capacity(self) -> float:
        """Heat in J/kg that a cycle moves between the two temperatures of half the maximum."""
        change = PchipInterpolator(self.temperatures, -self.entropy)
        fine = np.linspace(self.temperatures[0], self.temperatures[-1], 2001)
        values = change(fine)
        inside = values >= values.max() / 2
        if inside[0] or inside[-1]:
            raise ValueError("the temperatures do not reach half of the maximum on both sides")
        first, last = np.flatnonzero(inside)[[0, -1]]
        return float(change.integrate(fine[first], fine[last]))


def _debye(temperatures: Array, limit: float) -> Array:
    """Heat capacity of a lattice, in Boltzmann constants for each atom."""

    def part(x: float) -> float:
        return x**4 * np.exp(-x) / (-np.expm1(-x)) ** 2 if x else 0.0

    return np.array([9 * (t / limit) ** 3 * quad(part, 0, limit / t)[0] for t in temperatures])


def cooling(
    material: Material,
    temperatures: ArrayLike,
    field: float,
    *,
    size: int | None = None,
    steps: int = 1000,
    copies: int = 2,
    seed: int | None = None,
) -> Cooling:
    r"""Calculate how much a field cools or heats a material.

    The change of the entropy comes from two formulas that do not need numerical derivatives of
    the temperature. One is the relation of Maxwell, where the slope is a fluctuation,

    .. math:: \Delta S = \int_0^B \frac{\langle EM\rangle - \langle E\rangle\langle M\rangle}
              {k T^2}\, dB ,

    and the other one is the difference of energy and free energy,

    .. math:: T \Delta S = E(B) - E(0) + \int_0^B M\, dB .

    The result is their mean, with weights from their errors.

    Parameters
    ----------
    material
        The material. It needs its mass.
    temperatures
        Temperatures in kelvin, in increasing order.
    field
        Final field in tesla.
    size
        Cells in each direction. By default there are about 8000 atoms. A small block has too
        much order without a field, so its change of entropy is too small.
    steps, copies, seed
        As in `simulate`.

    Examples
    --------
    >>> from magmats import gadolinium
    >>> found = cooling(gadolinium(), [270, 295, 320], 2, size=6, steps=400, seed=1)
    >>> bool(found.entropy[1] == found.entropy.min())
    True
    """
    kelvin = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if kelvin.ndim != 1 or np.any(np.diff(kelvin) <= 0):
        raise ValueError("the temperatures have to increase")
    if not field > 0:
        raise ValueError("the field has to be positive")
    unit = material.entropy_unit
    crystal = material.crystal
    if size is None:
        size = max(4, round((8000 / crystal.atoms) ** (1 / crystal.dimension)))
    nodes, weights = np.polynomial.legendre.leggauss(6)
    nodes, weights = (nodes + 1) / 2, weights / 2
    # The moment grows fast in small fields, so there are more points there.
    tesla = np.concatenate([[0.0], field * nodes**2, [field]])
    weights = np.concatenate([[0.0], 2 * field * nodes * weights, [0.0]])
    run = simulate(
        material,
        kelvin[:, None],
        tesla[None],
        size=material.block(size),
        steps=steps,
        copies=copies,
        seed=seed,
    )
    moment = MAGNETON / BOLTZMANN * weights
    slope, slope_error = run._slope()
    along, along_error = run._magnetization()
    energy, energy_error = run.energy / BOLTZMANN, run.energy_error / BOLTZMANN
    values = np.stack(
        [
            slope @ moment,
            (energy[:, -1] - energy[:, 0] + along @ moment) / kelvin,
        ]
    )
    errors = np.stack(
        [
            np.sqrt(slope_error**2 @ moment**2),
            np.sqrt(energy_error[:, -1] ** 2 + energy_error[:, 0] ** 2 + along_error**2 @ moment**2)
            / kelvin,
        ]
    )
    share = errors**-2 / (errors**-2).sum(axis=0)
    return Cooling(
        material, kelvin, float(field), unit * (share * values).sum(axis=0),
        unit * np.sqrt(((share * errors) ** 2).sum(axis=0)), unit * run.heat_capacity[:, -1],
    )  # fmt: skip
