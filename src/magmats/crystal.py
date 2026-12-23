"""Crystals: where the atoms are, and which ones are neighbours."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
from numpy.typing import ArrayLike, NDArray

_CLOSE = 0.02  # neighbours whose distances differ less than this are in one shell


@dataclass(frozen=True)
class Crystal:
    """A crystal, or a layer, that repeats in space.

    Parameters
    ----------
    vectors
        Vectors of the cell in angstrom, one in each row. Two rows make a layer, one a chain.
    positions
        Atoms in the cell, in units of the vectors.

    Examples
    --------
    >>> iron = bcc(2.87)
    >>> [(round(distance, 2), number) for distance, number in iron.shells(3)]
    [(2.49, 8), (2.87, 6), (4.06, 12)]
    """

    vectors: tuple[tuple[float, float, float], ...]
    positions: tuple[tuple[float, ...], ...] = ((0.0, 0.0, 0.0),)

    def __post_init__(self) -> None:
        vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        if vectors.shape[1] != 3 or not 1 <= len(vectors) <= 3:
            raise ValueError("the cell needs one, two or three vectors with three components")
        if np.linalg.matrix_rank(vectors) < len(vectors):
            raise ValueError("the vectors of the cell are not independent")
        positions = np.atleast_2d(np.asarray(self.positions, dtype=float))
        if positions.shape[1] < len(vectors):
            raise ValueError("each position needs one number for each vector of the cell")
        positions = positions[:, : len(vectors)]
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

    def _bonds(
        self, reach: float
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]]:
        """Bonds of each atom up to a distance: cell, atom and vector of the other end."""
        vectors = np.array(self.vectors)
        positions = np.array(self.positions)
        heights = 1 / np.linalg.norm(np.linalg.pinv(vectors), axis=0)
        limits = np.ceil(reach / heights).astype(int) + 1
        cells = np.array(list(product(*(range(-n, n + 1) for n in limits))))
        out = []
        for start in positions:
            ends = cells[:, None, :] + positions[None] - start
            steps = ends @ vectors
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


def neighbour_table(
    crystal: Crystal,
    shape: Sequence[int],
    bonds: Sequence[tuple[ArrayLike, float]],
    cubic: bool,
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Neighbours of each atom in a block of cells, and the exchange of each column.

    ``bonds`` has the distance of a shell, or a vector of a cubic crystal, with its exchange.
    The ends of the block are joined.
    """
    if cubic:
        wanted = [star(np.asarray(vector, dtype=float).tolist()) for vector, _ in bonds]
        reach = max(float(np.linalg.norm(group, axis=1).max()) for group in wanted)
    else:
        reach = max(float(np.asarray(distance)) for distance, _ in bonds) * (1 + _CLOSE)
    size = np.array(shape)
    index = np.arange(np.prod(size) * crystal.atoms).reshape(*size, crystal.atoms)
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in size), indexing="ij"), axis=-1)
    columns, exchange = [], np.empty(0)
    for cells, atoms, steps in crystal._bonds(reach):
        parts, values = [], []
        for number, (what, value) in enumerate(bonds):
            if cubic:
                gaps = np.abs(steps[:, None] - wanted[number][None]).max(axis=-1)
                chosen = np.flatnonzero(gaps.min(axis=1) < 1e-3 * reach)
                complete = len(chosen) == len(wanted[number])
            else:
                chosen = np.flatnonzero(
                    np.abs(np.linalg.norm(steps, axis=1) / float(np.asarray(what)) - 1) < _CLOSE
                )
                complete = len(chosen) > 0
            if not complete:
                raise ValueError(f"no atoms at {what!r}")
            for one in chosen:
                there = (grid + cells[one]) % size
                parts.append(index[(*np.moveaxis(there, -1, 0), atoms[one])].ravel())
                values.append(value)
        columns.append(np.stack(parts, axis=1))
        exchange = np.array(values, dtype=float)
    return np.stack(columns, axis=1).reshape(index.size, -1).astype(np.int32), exchange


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
