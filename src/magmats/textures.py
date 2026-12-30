"""Textures of the spins at zero temperature, such as spirals and skyrmions."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import Delaunay

from . import _kernels
from .material import BOLTZMANN, MAGNETON, Material
from .simulate import _cells, _first_spins, _forces, _shape, _unit

Array = NDArray[np.float64]


@dataclass(frozen=True)
class GroundState:
    """Spins of a block of a material at zero temperature.

    Attributes
    ----------
    material
        The material.
    field
        Field along the axis z in tesla.
    shape
        Cells of the block in each direction.
    spins
        Direction of each spin.
    energy
        Energy of each atom in meV.
    energies
        Energy of all the copies. The last one began with the order of the material. If they are
        different, some copies are in other states, and more steps can find a better one.
    """

    material: Material
    field: float
    shape: tuple[int, ...]
    spins: Array = dataclasses.field(repr=False)
    energy: float
    energies: Array = dataclasses.field(repr=False)

    @property
    def places(self) -> Array:
        """Position of each atom in angstrom."""
        crystal = self.material.crystal
        cells = _cells(self.shape) @ np.array(crystal.vectors)
        return np.asarray((cells[:, None] + crystal.places).reshape(-1, 3))

    @property
    def magnetization(self) -> float:
        """Mean moment of an atom along the field, in Bohr magnetons."""
        moments = np.tile(self.material.moments, int(np.prod(self.shape)))
        return float(moments @ self.spins[:, 2]) / len(self.spins)

    @property
    def charge(self) -> float:
        """Topological charge of a layer. It counts the skyrmions."""
        return float(topological_charge(self.material, self.spins, self.shape))


def ground_state(
    material: Material,
    field: float = 0.0,
    *,
    size: int | Sequence[int] | None = None,
    steps: int = 2000,
    copies: int = 8,
    start: ArrayLike | None = None,
    seed: int | None = None,
) -> GroundState:
    """Find the spins with the least energy.

    Each copy cools slowly from the temperature of mean field. One more copy begins with the order
    of the material, and does not cool. Then the spins turn to their fields until they do not move.

    Parameters
    ----------
    material
        The material.
    field
        Field along the axis z in tesla.
    size
        Number of cells of the crystal in each direction. By default there are at least 500 atoms,
        and a whole number of turns of the spiral if there is one. In a block with other size a
        spiral or a lattice of skyrmions has more energy, so their best size has the least.
    steps
        Steps of the cooling. With zero the spins only relax from ``start``.
    copies
        Independent copies. They run in parallel, and the best one is the result.
    start
        Spins of the first step, such as ``spins`` of another state. By default they point in any
        direction.
    seed
        Number that makes the calculation repeatable.

    Examples
    --------
    The angle of the spins of a chain with Dzyaloshinskii-Moriya exchange has the tangent D/J.

    >>> from magmats import chain
    >>> model = Material("spiral", chain(), [1.0], dmi=[1.0], dmi_axis="bulk")
    >>> found = ground_state(model, size=16, seed=1)
    >>> round(float(found.spins[0] @ found.spins[1]), 3), round(found.energy, 3)
    (0.707, -1.414)
    """
    if not np.isfinite(field):
        raise ValueError("the field has to be a number")
    if steps < 0 or copies < 1:
        raise ValueError("there has to be at least one copy, and the steps cannot be negative")
    if steps and material.order.name == "none":
        raise ValueError("without exchange there is nothing to cool")
    crystal = material.crystal
    if size is None:
        least = max(2, int(np.ceil((500 / crystal.atoms) ** (1 / crystal.dimension))))
        size = material.block(least + least % 2)
    shape = _shape(material, size, turns=False)
    forces = _forces(material, shape)
    atoms, single = len(forces[0]), forces[-1]
    tensors = single[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
    # The lowest curvature of the energy of a spin on its own.
    four, six = single[:, 6:].T
    squares = np.clip(np.divide(-four, 5 * six, out=np.ones(crystal.atoms), where=six != 0), 0, 1)
    curves = np.stack([12 * four * w + 30 * six * w**2 for w in (0, squares, 1)])
    low = np.linalg.eigvalsh(tensors)[:, 0] + curves.min(axis=0) / 2
    random = np.random.default_rng(seed)
    if start is None:
        spins = random.standard_normal((copies, atoms, 3))
        if material.ising:
            spins[..., :2] = 0
        spins /= np.linalg.norm(spins, axis=-1, keepdims=True)
    else:
        spins = np.array(np.broadcast_to(_unit(start), (copies, atoms, 3)))
    energies = np.empty(copies)
    seeds = random.integers(2**31, size=copies)
    hot = max(material.mean_field, 1e-300)
    rest = (
        *forces, low, field * material.moments * MAGNETON / BOLTZMANN,
        hot, hot / 1000, material.ising,
    )  # fmt: skip
    _kernels.cool(spins, *rest, steps, seeds, energies)
    if start is None:
        ordered, last = _first_spins(material, shape)[None], np.empty(1)
        _kernels.cool(ordered, *rest, 0, seeds[:1], last)
        spins, energies = np.concatenate([spins, ordered]), np.concatenate([energies, last])
    energies *= BOLTZMANN / atoms
    best = int(np.argmin(energies))
    return GroundState(material, field, shape, spins[best], float(energies[best]), energies)


def topological_charge(material: Material, spins: ArrayLike, size: int | Sequence[int]) -> Array:
    """Count how many times the spins of a layer cover all the directions.

    It is -1 for each skyrmion whose centre points down in a layer that points up, 1 if the centre
    points up in a layer that points down, and close to 0 without skyrmions. In a film it is the
    mean of its layers. The definition is the one of Berg and Luscher, *Nuclear Physics B*
    **190**, 412 (1981), with a triangle for each three atoms that are close.

    Parameters
    ----------
    material
        A material that repeats in two directions.
    spins
        Spins of a block. There can be several copies, such as in ``spins`` of a simulation.
    size
        Cells of the block, as in `simulate`.
    """
    crystal = material.crystal
    if crystal.dimension != 2:
        raise ValueError("the topological charge needs a layer")
    values = np.asarray(spins, dtype=float)
    shape = (size, size) if isinstance(size, int) else tuple(size)
    if values.shape[-2:] != (int(np.prod(shape)) * crystal.atoms, 3):
        raise ValueError("the spins and the size do not fit together")
    layers = _triangles(material)
    cells = _cells(shape).astype(int)
    total = np.zeros(values.shape[:-2])
    for triangles in layers:
        corners = []
        for atom, *cell in triangles.reshape(-1, 3):
            where = np.ravel_multi_index(tuple(((cells + cell) % shape).T), shape)
            corners.append(where * crystal.atoms + atom)
        a, b, c = (values[..., np.concatenate(corners[k::3]), :] for k in range(3))
        volume = (a * np.cross(b, c)).sum(axis=-1)
        below = 1 + (a * b).sum(axis=-1) + (b * c).sum(axis=-1) + (c * a).sum(axis=-1)
        total = total + np.arctan2(volume, below).sum(axis=-1) / (2 * np.pi)
    return np.asarray(total / len(layers))


def _triangles(material: Material) -> list[NDArray[np.int64]]:
    """Triangles between the atoms of each layer: atom and cell of their corners."""
    crystal = material.crystal
    heights = np.round(np.array(crystal.positions)[:, 2], 6)
    # A small change of the shape decides between the two diagonals of a square, always the same.
    vectors = crystal._frame()
    across = np.cross(vectors[2], vectors[0]) / np.linalg.norm(vectors[0])
    axes = np.stack([vectors[0] / np.linalg.norm(vectors[0]), across])
    frame = vectors[:2] @ axes.T @ np.array([[1.0, 1.3e-5], [2.1e-5, 1.0 + 3.7e-5]])
    out = []
    for height in np.unique(heights):
        atoms = np.flatnonzero(heights == height)
        found: set[tuple[tuple[int, int, int], ...]] = set()
        reach = 3
        while len(found) != 2 * len(atoms):
            side = np.arange(-reach, reach + 1)
            grid = np.stack(np.meshgrid(atoms, side, side, indexing="ij"), axis=-1).reshape(-1, 3)
            places = (grid[:, 1:] + np.array(crystal.positions)[grid[:, 0], :2]) @ frame
            found = set()
            for corners in Delaunay(places).simplices:
                chosen = grid[corners]
                if not np.any((chosen[:, 1:] == 0).all(axis=1)):
                    continue
                one, two, three = places[corners]
                if float(np.linalg.det(np.array([two - one, three - one]))) < 0:
                    chosen = chosen[::-1]
                first = min(range(3), key=lambda k, some=chosen: tuple(some[k]))  # type: ignore[misc]
                chosen = np.roll(chosen, -first, axis=0)
                chosen[:, 1:] -= chosen[0, 1:]
                found.add(tuple((int(n), int(i), int(j)) for n, i, j in chosen))
            reach += 2
        out.append(np.array(sorted(found)))
    return out
