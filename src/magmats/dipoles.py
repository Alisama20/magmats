"""Sums of the force between magnetic dipoles over all the copies of a block."""

from __future__ import annotations

from itertools import product
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import erfc, gamma

Array = NDArray[np.float64]
Complex = NDArray[np.complex128]

DIPOLE: Final = 0.05788381806 * 0.92740100783
"""Energy in meV of two Bohr magnetons at one angstrom, without the part of the angles."""


def lattice_sums(vectors: Array, steps: Array, waves: Array | None = None) -> Complex:
    r"""Sum the tensors of the force between dipoles over a lattice.

    A tensor is :math:`T_{ab} = (3 r_a r_b - r^2 \delta_{ab}) / r^5`. In a crystal this is the sum
    of Ewald without the charges of the surface, as in a long needle or in a sample with domains.
    In a layer and in a chain the far part is an integral.

    Parameters
    ----------
    vectors
        Vectors of the lattice, one in each row.
    steps
        Vectors from a dipole to other ones, with a row for each one. Zero is the same dipole, and
        then only its copies count.
    waves
        Waves in turns for each vector of the lattice, only in a crystal. A copy has the phase of
        its cell. By default there is only the wave zero.

    Returns
    -------
    tensors
        Sums in the inverse cube of the unit of the vectors, with the shape
        ``(waves, steps, 3, 3)``.
    """
    if len(vectors) < 3:
        if waves is not None:
            raise ValueError("the waves of dipoles need a crystal that repeats in three directions")
        return _far_apart(vectors, steps)[None].astype(complex)
    turns = np.zeros((1, 3)) if waves is None else waves
    volume = abs(float(np.linalg.det(vectors)))
    inverse = 2 * np.pi * np.linalg.inv(vectors).T
    width = np.pi**0.5 / volume ** (1 / 3)
    cells = _inside(vectors, 5 / width + float(np.linalg.norm(steps, axis=1).max()))
    phases = np.exp(2j * np.pi * turns @ cells.T)
    out = np.empty((len(turns), len(steps), 3, 3), dtype=complex)
    for i, step in enumerate(steps):
        near = _near(cells @ vectors + step, width).reshape(len(cells), 9)
        out[:, i] = (phases @ near).reshape(-1, 3, 3)
    points = _inside(inverse, 10 * width + float(np.linalg.norm(turns @ inverse, axis=1).max()))
    for w, turn in enumerate(turns):
        rows = (points - turn) @ inverse
        square = (rows**2).sum(axis=1)
        kept = (square > 1e-18 * width**2) & (square < (10 * width) ** 2)
        rows, square = rows[kept], square[kept]
        scale = 4 * np.pi / volume * np.exp(-square / (4 * width**2)) / square
        far = (scale[:, None, None] * rows[:, :, None] * rows[:, None, :]).reshape(-1, 9)
        out[w] -= (np.exp(1j * steps @ rows.T) @ far).reshape(-1, 3, 3)
    return out


def _inside(vectors: Array, reach: float) -> Array:
    """Cells of a lattice in a sphere."""
    heights = 1 / np.linalg.norm(np.linalg.pinv(vectors), axis=0)
    limits = np.ceil(reach / heights).astype(int)
    cells = np.array(list(product(*(range(-n, n + 1) for n in limits))), dtype=float)
    return np.asarray(cells[np.linalg.norm(cells @ vectors, axis=1) <= reach])


def _near(rows: Array, width: float) -> Array:
    """Part of the sum of Ewald that falls fast with the distance."""
    distance = np.linalg.norm(rows, axis=1)
    zero = distance < 1e-9
    distance = np.where(zero, 1.0, distance)
    tail = 2 * width / np.pi**0.5 * np.exp(-((width * distance) ** 2)) / distance**2
    one = erfc(width * distance) / distance**3 + tail
    two = 3 * one / distance**2 + 2 * width**2 * tail
    out = two[:, None, None] * rows[:, :, None] * rows[:, None, :]
    out -= one[:, None, None] * np.eye(3)
    # A dipole does not feel itself, but the other part of the sum has it.
    out[zero] = 4 * width**3 / (3 * np.pi**0.5) * np.eye(3)
    return np.asarray(out)


def _far_apart(vectors: Array, steps: Array) -> Array:
    """Sum in a layer or a chain, with a soft end and an integral for the rest."""
    end = 12 * float(np.linalg.norm(vectors, axis=1).max())
    cells = _inside(vectors, 2.1 * end + float(np.linalg.norm(steps, axis=1).max()))
    out = np.empty((len(steps), 3, 3))
    for i, step in enumerate(steps):
        rows = cells @ vectors + step
        distance = np.linalg.norm(rows, axis=1)
        rows, distance = rows[distance > 1e-9], distance[distance > 1e-9]
        soft = np.exp(-((distance / end) ** 4))
        out[i] = np.einsum("n,na,nb->ab", 3 * soft / distance**5, rows, rows)
        out[i] -= (soft / distance**3).sum() * np.eye(3)
    along = vectors.T @ np.linalg.pinv(vectors.T)  # projector on the layer or the chain
    if len(vectors) == 2:
        area = float(np.linalg.norm(np.cross(*vectors)))
        out += np.pi * gamma(0.75) / (end * area) * (3 * along - 2 * np.eye(3))
    else:
        out += np.pi**0.5 / (end**2 * float(np.linalg.norm(vectors))) * (3 * along - np.eye(3))
    return out
