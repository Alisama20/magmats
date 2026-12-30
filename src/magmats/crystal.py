"""Crystals: where the atoms are, and which ones are neighbours."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

_CLOSE = 0.02  # neighbours whose distances differ less than this are in one shell


class Bond(NamedTuple):
    """Exchange between two atoms.

    Attributes
    ----------
    start, end
        Numbers of the atoms in the cell.
    cell
        Cell of the second atom, if the first one is in the cell 0.
    exchange
        Exchange in meV.
    dmi
        Vector of the Dzyaloshinskii-Moriya exchange in meV, from the first atom to the second.
    """

    start: int
    end: int
    cell: tuple[int, ...]
    exchange: float
    dmi: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def reverse(self) -> Bond:
        """The same bond from the other end."""
        x, y, z = self.dmi
        cell = tuple(-n for n in self.cell)
        return Bond(self.end, self.start, cell, self.exchange, (-x, -y, -z))


@dataclass(frozen=True)
class Crystal:
    """A crystal, or a layer, that repeats in space.

    Parameters
    ----------
    vectors
        Vectors of the cell in angstrom, one in each row. Two rows make a layer, one a chain.
    positions
        Atoms in the cell, in units of the vectors. If there are fewer than three vectors, the
        other numbers are distances in angstrom from the layer or from the chain.
    kinds
        Name of the kind of each atom. By default all are equal.

    Examples
    --------
    >>> iron = bcc(2.87)
    >>> [(round(distance, 2), number) for distance, number in iron.shells(3)]
    [(2.49, 8), (2.87, 6), (4.06, 12)]
    """

    vectors: tuple[tuple[float, float, float], ...]
    positions: tuple[tuple[float, ...], ...] = ((0.0, 0.0, 0.0),)
    kinds: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        if vectors.shape[1] != 3 or not 1 <= len(vectors) <= 3:
            raise ValueError("the cell needs one, two or three vectors with three components")
        if np.linalg.matrix_rank(vectors) < len(vectors):
            raise ValueError("the vectors of the cell are not independent")
        positions = np.atleast_2d(np.asarray(self.positions, dtype=float))
        if not len(vectors) <= positions.shape[1] <= 3:
            raise ValueError("each position needs one number for each vector of the cell")
        positions = np.pad(positions, ((0, 0), (0, 3 - positions.shape[1])))
        kinds = tuple(self.kinds) or ("",) * len(positions)
        if len(kinds) != len(positions):
            raise ValueError("each atom needs a kind")
        object.__setattr__(self, "kinds", kinds)
        object.__setattr__(self, "vectors", tuple(tuple(map(float, v)) for v in vectors))
        object.__setattr__(self, "positions", tuple(tuple(map(float, p)) for p in positions))

    @property
    def dimension(self) -> int:
        """Number of directions in which the crystal repeats."""
        return len(self.vectors)

    @property
    def atoms(self) -> int:
        """Number of atoms in the cell."""
        return len(self.positions)

    @property
    def places(self) -> NDArray[np.float64]:
        """Positions of the atoms of the cell in angstrom."""
        return np.asarray(np.array(self.positions) @ self._frame())

    def _frame(self) -> NDArray[np.float64]:
        """Vectors of the cell, and unit vectors across them if they are fewer than three."""
        vectors = np.array(self.vectors)
        if len(vectors) == 3:
            return vectors
        if len(vectors) == 2:
            normal = np.cross(*vectors)
            return np.vstack([vectors, normal / np.linalg.norm(normal)])
        return np.vstack([vectors, np.linalg.svd(vectors)[2][1:]])

    def _bonds(
        self, reach: float
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]]:
        """Bonds of each atom up to a distance: cell, atom and vector of the other end."""
        frame, dimension = self._frame(), self.dimension
        positions = np.array(self.positions)
        heights = 1 / np.linalg.norm(np.linalg.inv(frame), axis=0)[:dimension]
        limits = np.ceil(reach / heights).astype(int) + 1
        cells = np.array(list(product(*(range(-n, n + 1) for n in limits))))
        out = []
        for start in positions:
            steps = (
                np.pad(cells, ((0, 0), (0, 3 - dimension)))[:, None] + positions - start
            ) @ frame
            distance = np.linalg.norm(steps, axis=-1)
            cell, atom = np.nonzero((distance > 1e-6) & (distance <= reach * (1 + 1e-9)))
            out.append((cells[cell], atom, steps[cell, atom]))
        return out

    def shells(self, count: int) -> list[tuple[float, int]]:
        """Distances of the first shells of neighbours in angstrom, and how many each one has."""
        if count < 1:
            raise ValueError("count has to be at least one")
        reach = max(float(np.linalg.norm(vector)) for vector in self.vectors)
        while True:
            groups = [_shells(np.linalg.norm(b[2], axis=1)) for b in self._bonds(reach)]
            # The last shell can be cut by the limit of the search.
            if min(len(g) for g in groups) > count:
                break
            reach *= 1.3
        first = [(distance, number) for distance, number in groups[0][:count]]
        for other in groups[1:]:
            if [n for _, n in other[:count]] != [n for _, n in first]:
                raise ValueError("the atoms of the cell do not have the same neighbours")
        return first


def _shells(distances: NDArray[np.float64]) -> list[tuple[float, int]]:
    """Group the distances that are almost equal."""
    ordered = np.sort(distances)
    cuts = np.flatnonzero(np.diff(ordered) > _CLOSE * ordered[:-1]) + 1
    return [(float(part.mean()), len(part)) for part in np.split(ordered, cuts)]


def star(vector: Sequence[float]) -> NDArray[np.float64]:
    """All the vectors that are equivalent to one in a cubic crystal.

    Examples
    --------
    >>> len(star((0.5, 0.5, 0.5))), len(star((1, 0, 0)))
    (8, 6)
    """
    found = {
        tuple(sign * value for sign, value in zip(signs, order, strict=True))
        for order in permutations(map(float, vector))
        for signs in product((1.0, -1.0), repeat=3)
    }
    return np.array(sorted({tuple(value + 0.0 for value in one) for one in found}))


def bonds_by_shells(crystal: Crystal, exchange: Sequence[float]) -> list[Bond]:
    """Bonds of the first shells of neighbours, from both ends."""
    shells = crystal.shells(len(exchange))
    found = []
    for start, (cells, ends, steps) in enumerate(crystal._bonds(shells[-1][0] * (1 + _CLOSE))):
        lengths = np.linalg.norm(steps, axis=1)
        for (distance, _), value in zip(shells, exchange, strict=True):
            for k in np.flatnonzero(np.abs(lengths / distance - 1) < _CLOSE):
                found.append(_bond(start, ends[k], cells[k], value))
    return found


def bonds_by_vectors(
    crystal: Crystal, exchange: Mapping[tuple[float, float, float], float]
) -> list[Bond]:
    """Bonds of a cubic crystal along some vectors and their equivalent ones, from both ends."""
    side = crystal.vectors[0][0]
    stars = [(side * star(vector), vector, value) for vector, value in exchange.items()]
    reach = max(float(np.linalg.norm(group, axis=1).max()) for group, _, _ in stars)
    found = []
    for start, (cells, ends, steps) in enumerate(crystal._bonds(reach)):
        for group, vector, value in stars:
            gaps = np.abs(steps[:, None] - group[None]).max(axis=-1).min(axis=1)
            chosen = np.flatnonzero(gaps < 1e-3 * reach)
            if len(chosen) != len(group):
                raise ValueError(f"no atoms at {vector!r}")
            found += [_bond(start, ends[k], cells[k], value) for k in chosen]
    return found


def bonds_by_kinds(
    crystal: Crystal, exchange: Mapping[tuple[str, str, float], float]
) -> list[Bond]:
    """Bonds between two kinds of atoms at some distances, from both ends.

    Each pair of atoms takes the closest distance.
    """
    reach = max(distance for _, _, distance in exchange) * (1 + _CLOSE)
    groups: dict[frozenset[str], list[tuple[str, str, float]]] = {}
    for key in exchange:
        group = groups.setdefault(frozenset(key[:2]), [])
        if any(key[2] == other[2] for other in group):
            raise ValueError(f"the exchange of {key!r} is twice")
        group.append(key)
    found, used = [], set()
    for start, (cells, ends, steps) in enumerate(crystal._bonds(reach)):
        lengths = np.linalg.norm(steps, axis=1)
        for kinds, group in groups.items():
            chosen = [{crystal.kinds[start], crystal.kinds[end]} == kinds for end in ends]
            for k in np.flatnonzero(chosen):
                key = min(group, key=lambda one, length=lengths[k]: abs(length / one[2] - 1))  # type: ignore[misc]
                if abs(lengths[k] / key[2] - 1) < _CLOSE:
                    found.append(_bond(start, ends[k], cells[k], exchange[key]))
                    used.add(key)
    for key in exchange:
        if key not in used:
            raise ValueError(f"no atoms {key[0]!r} and {key[1]!r} at {key[2]!r}")
    return found


def _bond(start: int, end: int, cell: NDArray[np.int64], value: float) -> Bond:
    return Bond(int(start), int(end), tuple(int(n) for n in cell), float(value))


def add_dmi(
    crystal: Crystal, bonds: Sequence[Bond], values: Sequence[float], axis: str
) -> tuple[Bond, ...]:
    """Give the bonds of the first shells a Dzyaloshinskii-Moriya vector of some length.

    ``axis`` is ``"bulk"`` for a vector along the bond, and ``"interface"`` for one that is
    perpendicular to the bond and to the axis z.
    """
    found = {bond[:3]: bond for bond in bonds}
    for one in bonds_by_shells(crystal, values):
        if one[:3] not in found:
            # Each pair is once in the bonds, and here it comes from both ends.
            if one.reverse[:3] in found or one[:3] > one.reverse[:3]:
                continue
            found[one[:3]] = one._replace(exchange=0.0)
        ends = np.array(crystal.positions)
        cell = np.pad(np.array(one.cell, dtype=float), (0, 3 - crystal.dimension))
        along = (cell + ends[one.end] - ends[one.start]) @ crystal._frame()
        along /= np.linalg.norm(along)
        if axis == "interface":
            along = np.array([-along[1], along[0], 0.0])
        x, y, z = (one.exchange * along).tolist()
        found[one[:3]] = found[one[:3]]._replace(dmi=(x, y, z))
    return tuple(found.values())


def neighbour_table(
    crystal: Crystal, shape: Sequence[int], bonds: Sequence[Bond]
) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
    """Neighbours of each atom in a block of cells whose ends are joined, and their exchange.

    ``bonds`` has each bond from one end. The exchange and the Dzyaloshinskii-Moriya vectors have
    a row for each atom of the cell. The atoms with fewer neighbours than others have themselves
    in the free places, without exchange.
    """
    size, atoms = np.array(shape), crystal.atoms
    groups: list[list[Bond]] = [[] for _ in range(atoms)]
    for bond in bonds:
        for one in (bond, bond.reverse):
            groups[one.start].append(one)
            if one.start == one.end and not np.any(np.array(one.cell) % size):
                raise ValueError("the block is too small for this exchange")
    width = max(len(group) for group in groups)
    index = np.arange(np.prod(size) * atoms).reshape(*size, atoms)
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in size), indexing="ij"), axis=-1)
    table = np.repeat(index[..., None], width, axis=-1).astype(np.int32)
    exchange, dmi = np.zeros((atoms, width)), np.zeros((atoms, width, 3))
    for start, group in enumerate(groups):
        for k, bond in enumerate(group):
            there = (grid + np.array(bond.cell)) % size
            table[..., start, k] = index[(*np.moveaxis(there, -1, 0), bond.end)]
            exchange[start, k], dmi[start, k] = bond.exchange, bond.dmi
    return table.reshape(-1, width), exchange, dmi


def chain(a: float = 1.0) -> Crystal:
    """Return atoms in a line, with a distance ``a`` between them."""
    return Crystal(((a, 0, 0),))


def square(a: float = 1.0) -> Crystal:
    """Return a square layer of side ``a``."""
    return Crystal(((a, 0, 0), (0, a, 0)))


def triangular(a: float = 1.0) -> Crystal:
    """Return a layer of triangles of side ``a``."""
    return Crystal(((a, 0, 0), (-a / 2, a * 3**0.5 / 2, 0)))


def honeycomb(a: float = 1.0) -> Crystal:
    """Return a layer of hexagons, where ``a`` is the side of the cell and not of the hexagon."""
    return Crystal(triangular(a).vectors, ((1 / 3, 2 / 3), (2 / 3, 1 / 3)))


def cubic(a: float = 1.0) -> Crystal:
    """Return a simple cubic crystal."""
    return Crystal(((a, 0, 0), (0, a, 0), (0, 0, a)))


def bcc(a: float = 1.0) -> Crystal:
    """Return a cubic crystal with an atom in the centre, such as iron."""
    return Crystal(cubic(a).vectors, ((0, 0, 0), (0.5, 0.5, 0.5)))


def fcc(a: float = 1.0) -> Crystal:
    """Return a cubic crystal with an atom in each face, such as nickel."""
    return Crystal(cubic(a).vectors, ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)))


def hcp(a: float = 1.0, c: float | None = None) -> Crystal:
    """Return a hexagonal crystal with close layers, such as gadolinium."""
    c = a * (8 / 3) ** 0.5 if c is None else c
    return Crystal(
        ((a, 0, 0), (-a / 2, a * 3**0.5 / 2, 0), (0, 0, c)),
        ((1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75)),
    )


def garnet(a: float = 1.0) -> Crystal:
    """Return the iron atoms of a garnet, where ``a`` is the side of the cube.

    The cell has eight atoms of the kind ``"a"``, inside octahedra of oxygen, and twelve of the
    kind ``"d"``, inside tetrahedra.

    Examples
    --------
    >>> garnet().kinds.count("a"), garnet().kinds.count("d")
    (8, 12)
    """
    corners = np.array(list(product((0, 0.5), repeat=3)))
    octahedra = np.concatenate([corners, corners + 0.25])
    line = [(3, 0, 2), (3, 4, 6), (5, 0, 6), (5, 4, 2), (7, 0, 2), (7, 4, 6), (1, 0, 6), (1, 4, 2)]
    tetrahedra = np.concatenate([np.roll(np.array(line) / 8, k, axis=1) for k in range(3)])
    # The cube has two cells of the crystal, so half of these atoms are repeated.
    cell = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2
    kinds, positions = [], []
    for kind, atoms in (("a", octahedra), ("d", tetrahedra)):
        inside = np.unique(np.round(atoms @ np.linalg.inv(cell) * 8).astype(int) % 8, axis=0) / 8
        kinds += [kind] * len(inside)
        positions += inside.tolist()
    return Crystal(tuple(map(tuple, a * cell)), tuple(map(tuple, positions)), tuple(kinds))
