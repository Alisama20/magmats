"""Simulation of a material at several temperatures and fields."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _kernels
from .material import BOLTZMANN, MAGNETON, Material

Array = NDArray[np.float64]
_BLOCKS = 8


@dataclass(frozen=True)
class Simulation:
    """Energy and moment of a block of a material, step by step.

    Each quantity has the shape of ``temperatures`` and ``fields`` together. The ones that end in
    ``_error`` are standard errors, from blocks of steps of all the copies.

    Attributes
    ----------
    material
        The material.
    temperatures, fields
        Temperatures in kelvin and fields in tesla.
    atoms
        Number of magnetic atoms in the block.
    steps
        Energy in kelvin and sums of the spins, for each copy and step. The first sum is the
        moment in Bohr magnetons. Then there is one for each pattern of the order, or two if it
        is a spiral. If there is only one pattern without turns, there is one for each kind of
        atom.
    spins
        Spins at the end, for each copy.
    """

    material: Material
    temperatures: Array
    fields: Array
    atoms: int
    steps: Array = field(repr=False)
    spins: Array = field(repr=False)

    def _estimate(self, function) -> tuple[Array, Array]:  # type: ignore[no-untyped-def]
        """Value of a function of the averages, and its error from leaving out each block."""
        shape = self.steps.shape
        length = shape[-2] // _BLOCKS
        kept = self.steps[..., -length * _BLOCKS :, :]
        blocks = kept.reshape(*shape[:-3], shape[-3] * _BLOCKS, length, shape[-1])
        values = _moments(blocks, self.material, self.atoms)
        count = values.shape[-2]
        total = values.sum(axis=-2)
        best = function(np.moveaxis(total / count, -1, 0))
        without = (total[..., None, :] - values) / (count - 1)
        others = function(np.moveaxis(without, -1, 0))
        spread = (count - 1) * others.var(axis=-1)
        return np.asarray(best), np.sqrt(spread)

    @property
    def magnetization(self) -> Array:
        """Mean moment of an atom in Bohr magnetons: along the field, or its size without field."""
        return self._magnetization()[0]

    @property
    def magnetization_error(self) -> Array:
        """Error of the magnetization."""
        return self._magnetization()[1]

    def _magnetization(self) -> tuple[Array, Array]:
        zero = self.fields == 0
        size, size_error = self._estimate(lambda m: m[2])
        along, along_error = self._estimate(lambda m: m[1])
        return np.where(zero, size, along), np.where(zero, size_error, along_error)

    @property
    def order(self) -> Array:
        """How much the spins follow the pattern of the material, from zero to one.

        It is the relative magnetization of a ferromagnet, and it also works without a net
        moment, such as in an antiferromagnet or in a spiral.
        """
        return self._estimate(lambda m: m[7])[0]

    @property
    def order_error(self) -> Array:
        """Error of the order."""
        return self._estimate(lambda m: m[7])[1]

    @property
    def sublattices(self) -> dict[str, Array]:
        """Moment of an atom of each kind in Bohr magnetons, along the direction of the order.

        The kinds that point against the net moment have a negative value.
        """
        kinds = _kinds(self.material)
        if self.steps.shape[-1] != 7 + 3 * len(kinds):
            raise ValueError("the material has a spiral or several equivalent patterns")
        moments = dict(zip(self.material.crystal.kinds, self.material.moments, strict=True))
        return {
            kind: moments[kind] * self._estimate(lambda m, k=k: m[8 + k])[0]
            for k, kind in enumerate(kinds)
        }

    @property
    def energy(self) -> Array:
        """Energy of each atom in meV."""
        return BOLTZMANN * self._estimate(lambda m: m[0])[0]

    @property
    def energy_error(self) -> Array:
        """Error of the energy."""
        return BOLTZMANN * self._estimate(lambda m: m[0])[1]

    def _heat(self) -> tuple[Array, Array]:
        value, error = self._estimate(lambda m: m[4] - m[0] ** 2)
        scale = self.atoms / self.temperatures**2
        return value * scale, error * scale

    @property
    def heat_capacity(self) -> Array:
        """Heat capacity of the spins, in Boltzmann constants for each atom."""
        return self._heat()[0]

    @property
    def heat_capacity_error(self) -> Array:
        """Error of the heat capacity."""
        return self._heat()[1]

    @property
    def binder(self) -> Array:
        """Cumulant of Binder. Blocks of all sizes have the same one at the Curie temperature."""
        return self._estimate(_binder)[0]

    @property
    def binder_error(self) -> Array:
        """Error of the cumulant."""
        return self._estimate(_binder)[1]

    def _slope(self) -> tuple[Array, Array]:
        """Change of the mean moment with the temperature, in Bohr magnetons and 1/K."""
        value, error = self._estimate(lambda m: m[3] - m[0] * m[1])
        scale = self.atoms / self.temperatures**2
        return value * scale, error * scale


def _kinds(material: Material) -> list[str]:
    """Kinds of atoms that have their own sum."""
    if len(material.order.waves) > 1 or material.order.name == "spiral":
        return []
    return list(dict.fromkeys(material.crystal.kinds))


def _spiral_weights(material: Material, shape: tuple[int, ...], cells: Array) -> list[Array]:
    """Two weights for each wave of a spiral, a quarter of a turn away from each other."""
    waves = np.round(np.array(material.order.waves) * shape) / shape
    amplitudes = material.order.amplitudes
    if not material.twisted:
        # The angles between the atoms of the cell change with the wave, and so does the block.
        amplitudes = amplitudes.copy()
        for wave in np.unique(waves, axis=0):
            same = np.flatnonzero((waves == wave).all(axis=1))
            vectors = np.linalg.eigh(material._exchange_of_waves(wave[None])[0])[1]
            amplitudes[same] = vectors[:, -len(same) :].T * material.crystal.atoms**0.5
    turns = np.exp(2j * np.pi * waves @ cells.T)[:, :, None] * amplitudes[:, None, :]
    return [part * 2**0.5 for turn in turns for part in (turn.real, turn.imag)]


def _first_spins(material: Material, shape: tuple[int, ...]) -> Array:
    """Spins of a block with the order of the material."""
    cells = _cells(shape)
    if material.order.name != "spiral":
        return np.outer(np.where(_weights(material, shape)[1] < 0, -1.0, 1.0), [0.0, 0.0, 1.0])
    wave = np.round(np.array(material.order.waves[0]) * shape) / shape
    turns = np.exp(2j * np.pi * cells @ wave)[:, None, None]
    spins = (turns * material._helix(wave)).real.reshape(-1, 3)
    sizes = np.linalg.norm(spins, axis=1, keepdims=True)
    return np.where(sizes > 1e-6, spins / np.maximum(sizes, 1e-300), [0.0, 0.0, 1.0])


def _cells(shape: tuple[int, ...]) -> Array:
    """Position of each cell of a block."""
    grid = np.meshgrid(*(np.arange(float(n)) for n in shape), indexing="ij")
    return np.stack(grid, axis=-1).reshape(-1, len(shape))


def _weights(material: Material, shape: tuple[int, ...]) -> Array:
    """Weight of each atom of a block in each sum of the simulation."""
    order, crystal = material.order, material.crystal
    cells = _cells(shape)
    rows = [np.tile(material.moments, len(cells))]
    if order.name == "spiral":
        rows += _spiral_weights(material, shape, cells)
        return np.stack([row.reshape(-1) for row in rows])
    signs = np.cos(2 * np.pi * cells @ np.array(order.waves).T).T
    rows += list(np.round(signs)[:, :, None] * order.amplitudes[:, None, :])
    for kind in _kinds(material):
        # In a kind with opposite atoms, such as the one of an antiferromagnet, all count.
        chosen = np.array(crystal.kinds) == kind
        up = np.where(order.amplitudes[0] < 0, -1.0, 1.0)
        if np.all(up[chosen] == -1):
            up = -up
        rows.append(np.round(signs)[0][:, None] * (chosen * up / chosen.mean()))
    return np.stack([row.reshape(-1) for row in rows])


def _moments(steps: Array, material: Material, atoms: int) -> Array:
    """Averages over the steps that all the results need, for each atom."""
    energy, sums = steps[..., 0] / atoms, steps[..., 1:] / atoms
    sums = sums.reshape(*sums.shape[:-1], -1, 3)
    count, spiral = len(material.order.waves), material.order.name == "spiral"
    if spiral:
        count *= 2
    elif material.easy_axis:
        sums = sums * np.array([0.0, 0.0, 1.0])
    net, patterns, kinds = sums[..., 0, :], sums[..., 1 : 1 + count, :], sums[..., 1 + count :, :]
    square = (patterns**2).sum(axis=(-1, -2))
    size, along = np.sqrt(square), steps[..., 3] / atoms
    parts = [energy, along, np.sqrt((net**2).sum(axis=-1)), energy * along, energy**2, square]
    parts += [square**2, size]
    if kinds.shape[-2]:
        direction = patterns[..., 0, :] / np.maximum(size, 1e-300)[..., None]
        parts += list(np.moveaxis((kinds * direction[..., None, :]).sum(axis=-1), -1, 0))
    return np.stack([part.mean(axis=-1) for part in parts], axis=-1)


def _binder(m: Array) -> Array:
    return np.asarray(1 - m[6] / (3 * m[5] ** 2))


def _shape(material: Material, size: int | Sequence[int], *, turns: bool = True) -> tuple[int, ...]:
    """Cells of a block in each direction, if the order of the material fits in it.

    ``turns`` says whether a spiral needs a whole number of turns.
    """
    dimension = material.crystal.dimension
    shape = (size,) * dimension if isinstance(size, int) else tuple(size)
    if len(shape) != dimension or min(shape) < 1:
        raise ValueError(f"size needs {dimension} positive numbers")
    if material.order.name == "spiral":
        if turns and material._misfit(shape) > 0.1:
            raise ValueError(
                f"the spiral does not fit in the block, but {material.block(min(shape))} works"
            )
    elif np.any(np.array(material.order.waves) @ np.diag(shape) % 1):
        raise ValueError(f"the size has to be even for the waves {material.order.waves}")
    return shape


def _unit(spins: ArrayLike) -> Array:
    """Spins of the user, if they are unit vectors."""
    out = np.asarray(spins, dtype=float)
    if out.shape[-1:] != (3,) or not np.allclose((out**2).sum(axis=-1), 1):
        raise ValueError("the spins have to be unit vectors")
    return out


def simulate(
    material: Material,
    temperatures: ArrayLike,
    field: ArrayLike = 0.0,
    *,
    size: int | Sequence[int] = 8,
    steps: int = 2000,
    warm: int | None = None,
    copies: int = 4,
    rule: Literal["heat bath", "metropolis"] = "heat bath",
    turns: int | None = None,
    clusters: float | None = None,
    start: ArrayLike | None = None,
    seed: int | None = None,
) -> Simulation:
    """Simulate a block of a material whose ends are joined.

    Parameters
    ----------
    material
        The material.
    temperatures
        Temperatures in kelvin.
    field
        Field along the axis z in tesla. It has to fit together with the temperatures.
    size
        Number of cells of the crystal in each direction. It has to be even in the directions
        where the spins of the next cell are opposite, and near a whole number of turns of a
        spiral, unless you give ``start``. `Material.block` gives good ones.
    steps, warm
        Steps to measure, and steps before them. By default the second is a third of the first.
    copies
        Independent copies. They run in parallel.
    rule
        ``"heat bath"`` gives each spin a new direction with its probability. ``"metropolis"``
        proposes one and accepts it or not. With Ising spins, the first one is the rule of
        Glauber.
    turns
        Turns of each spin around its field after each step, without a change of its exchange
        energy. They make the simulation of vectors faster. By default there is one with
        clusters, and three without them.
    clusters
        Part of the block that clusters of Wolff turn in each step, if there is no field. By
        default it is half, but zero if each atom has more than 30 neighbours, because then the
        clusters are slow. With Dzyaloshinskii-Moriya exchange there are no clusters.
    start
        Spins of the first step, such as ``spins`` of another simulation. By default they have
        the order of the material.
    seed
        Number that makes the simulation repeatable.

    Examples
    --------
    >>> from magmats import iron
    >>> hot = simulate(iron(), 1500, size=4, steps=200, seed=1)
    >>> cold = simulate(iron(), 300, size=4, steps=200, seed=1)
    >>> bool(cold.magnetization > 1.8 > 0.9 > hot.magnetization)
    True
    """
    kelvin, tesla = np.broadcast_arrays(np.asarray(temperatures, float), np.asarray(field, float))
    if not np.all(kelvin > 0) or not np.all(np.isfinite(kelvin)):
        raise ValueError("the temperatures have to be positive")
    if not np.all(np.isfinite(tesla)):
        raise ValueError("the field has to be a number")
    shape = _shape(material, size, turns=start is None)
    if steps < _BLOCKS or copies < 1 or (turns or 0) < 0 or (clusters or 0) < 0:
        raise ValueError(f"steps has to be at least {_BLOCKS}, and the others positive")
    if rule not in ("heat bath", "metropolis"):
        raise ValueError("rule has to be 'heat bath' or 'metropolis'")
    if clusters and material.twisted:
        raise ValueError("there are no clusters with Dzyaloshinskii-Moriya exchange")
    warm = steps // 3 if warm is None else warm
    neighbours, planar, axial, twist = material.table(shape)
    atoms = len(neighbours)
    if clusters is None:
        clusters = 0.5 if neighbours.shape[1] <= 30 and not material.twisted else 0.0
    if turns is None:
        turns = 1 if clusters else 3
    weights = _weights(material, shape)
    count = kelvin.size * copies
    first = _first_spins(material, shape) if start is None else _unit(start)
    spins = np.broadcast_to(first, (*kelvin.shape, copies, atoms, 3)).reshape(count, atoms, 3)
    spins = np.array(spins)
    series = np.empty((count, steps, 1 + 3 * len(weights)))
    seeds = np.random.SeedSequence(seed).generate_state(count).astype(np.int64)
    _kernels.run(
        spins, neighbours, planar, axial, twist, material.anisotropies / BOLTZMANN,
        material.moments * MAGNETON / BOLTZMANN, np.repeat(tesla.ravel(), copies),
        np.repeat(kelvin.ravel(), copies), material.ising, int(rule == "metropolis"), turns,
        float(clusters), warm, steps, seeds, weights, series,
    )  # fmt: skip
    return Simulation(
        material,
        np.array(kelvin),
        np.array(tesla),
        atoms,
        series.reshape(*kelvin.shape, copies, steps, -1),
        spins.reshape(*kelvin.shape, copies, atoms, 3),
    )
