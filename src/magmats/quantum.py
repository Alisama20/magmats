"""Quantum spin waves, and the real temperature of a classical simulation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .crystal import Bond
from .dipoles import DIPOLE, lattice_sums
from .material import BOLTZMANN, Material
from .simulate import _BLOCKS, Simulation, _cells, _each_step, _first_spins, _run

Array = NDArray[np.float64]
Complex = NDArray[np.complex128]

LITTLE = 1e-4  # order of a magnet that is almost at its critical temperature


def magnons(
    material: Material, waves: ArrayLike, spin: float | Mapping[str, float] | None = None
) -> Array:
    r"""Energy of the spin waves of a material at zero temperature.

    In a ferromagnet with one atom in each cell it is

    .. math:: E(q) = \frac{1}{S} \sum_j J_{0j} \left(1 - \cos(q \cdot r_j)\right) ,

    and in the other orders it comes from the transformation of Bogoliubov.

    Parameters
    ----------
    material
        The material.
    waves
        Waves in turns for each cell of the crystal, with a row for each one. In an iron with a
        cell of two atoms, ``(1, 0, 0)`` is the first point where the energies repeat.
    spin
        Length S of the spin of each atom, or of each kind of atom. By default it is half of the
        moment in Bohr magnetons.

    Returns
    -------
    energies
        Energies in meV, from low to high, with a row for each wave. If the pattern of the spins
        is larger than the cell, there is one for each atom of the pattern.

    References
    ----------
    J. H. P. Colpa, *Physica A* **93**, 327 (1978).

    Examples
    --------
    >>> from magmats import cubic
    >>> model = Material("model", cubic(), [1.0], moment=2)
    >>> magnons(model, [[0.5, 0.5, 0.5]])
    array([[12.]])
    """
    rows = np.atleast_2d(np.asarray(waves, dtype=float))
    if rows.shape[-1] != material.crystal.dimension:
        raise ValueError(f"each wave needs {material.crystal.dimension} numbers")
    return _spin_waves(material, rows, _spins(material, spin))[0]


def quantum_temperatures(run: Simulation, spin: float | Mapping[str, float] | None = None) -> Array:
    r"""Find the real temperature where the order is the one of a classical simulation.

    A classical spin can turn by any angle, so a cold simulation has too much disorder. The spin
    waves of a real magnet have quantum energies, and a cold one has few of them. For each
    temperature of the simulation, this function finds the temperature where the quantum waves
    make the same disorder. Draw ``run.magnetization`` or ``run.order`` against the result.

    When it is cold, the magnetization follows the law of Bloch, :math:`T^{3/2}`. Near the critical
    temperature the result is the one of the simulation multiplied by :math:`(S+1)/S`. There
    are no parameters to fit.

    Parameters
    ----------
    run
        Simulation without a field.
    spin
        Length S of the spin of each atom, or of each kind of atom. By default it is half of the
        moment in Bohr magnetons.

    Returns
    -------
    temperatures
        Temperatures in kelvin. In an antiferromagnet the spins have some disorder at zero
        temperature, so the coldest simulations have no real temperature, and there is a NaN.

    Notes
    -----
    It is for exchange constants of quantum spins, such as the ones of an insulator from neutrons.
    In a metal, the constants of first principles give the critical temperature without the last
    factor, so there only the ratio between the result and the one at the critical temperature
    has a meaning.

    Examples
    --------
    >>> from magmats import gadolinium, simulate
    >>> run = simulate(gadolinium(), [3.0, 290.0], size=6, steps=200, seed=1)
    >>> cold, warm = quantum_temperatures(run)
    >>> bool(cold > 7 * 3), bool(1.2 < warm / 290 < 1.3)
    (True, True)
    """
    material = run.material
    if np.any(run.fields != 0):
        raise ValueError("the simulation has to be without a field")
    if material.crystal.dimension < 3 and not material.easy_axis:
        raise ValueError("a layer without an easy axis has no order")
    lengths = _spins(material, spin)
    size = max(4, round((27_000 / material.crystal.atoms) ** (1 / 3)))
    if material.crystal.dimension < 3:
        size *= 4
    order = _Order(material, lengths, size)

    out = np.empty(run.temperatures.size)
    for i, (classical, size_) in enumerate(
        zip(run.temperatures.ravel(), run.order.ravel(), strict=True)
    ):
        size = float(max(size_, 1e-6))
        target = order.classical(classical, size)
        cold, hot = 1e-3 * classical, 2 * classical * (1 + 1 / lengths.min())
        if order.quantum(cold, size) < target:
            out[i] = np.nan
            continue
        while order.quantum(hot, size) > target:
            hot *= 2
        out[i] = brentq(lambda t, s=size, m=target: order.quantum(t, s) - m, cold, hot, rtol=1e-6)
    return np.asarray(out.reshape(run.temperatures.shape))


class _Order:
    """Order of a magnet with classical or with quantum spin waves.

    The energies of the waves are softer by a number, which is usually the order itself.
    """

    def __init__(self, material: Material, lengths: Array, size: int) -> None:
        waves, weights = _grid(size, material.crystal.dimension)
        cell = _magnetic_cell(material)
        energies, parts, zero = _spin_waves(material, waves / np.array(cell), lengths)
        self.energies = energies / BOLTZMANN
        # Atoms with the same kind have the same disorder.
        kinds = np.array(material.crystal.kinds * int(np.prod(cell)))
        names = list(dict.fromkeys(material.crystal.kinds))
        self.share = np.array([np.mean(kinds == name) for name in names])
        self.length = np.array([lengths[material.crystal.kinds.index(name)] for name in names])
        parts = np.stack([parts[:, kinds == name].mean(axis=1) for name in names])
        self.parts = parts * weights[:, None]
        self.rest = np.array([weights @ zero[:, kinds == name].mean(axis=1) for name in names])
        self.inverse = (self.parts / self.energies).sum(axis=(1, 2))

    def classical(self, temperature: float, soft: float) -> float:
        """Order with classical waves."""
        disorder = temperature * self.inverse / (soft * self.length)
        return float(self.share @ [_langevin(1 / x) for x in disorder])

    def quantum(self, temperature: float, soft: float) -> float:
        """Order with quantum waves."""
        with np.errstate(over="ignore"):
            number = 1 / np.expm1(self.energies * soft / temperature)
        waves = (self.parts * number).sum(axis=(1, 2)) + self.rest
        return float(self.share @ [_callen(n, s) for n, s in zip(waves, self.length, strict=True)])

    def critical(self, order: Callable[[float, float], float]) -> float:
        """Temperature in kelvin where the order goes away."""
        hot = 1.0
        while order(hot, LITTLE) > LITTLE:
            hot *= 2
        return float(brentq(lambda t: order(t, LITTLE) - LITTLE, hot / 1e3, hot, rtol=1e-9))


def _spins(material: Material, spin: float | Mapping[str, float] | None) -> Array:
    """Length of the spin of each atom of the cell."""
    lengths = material.moments / 2 if spin is None else material._each(spin)
    if not np.all(lengths > 0):
        raise ValueError("the spins need a positive length")
    return lengths


def _langevin(x: float) -> float:
    """Mean of a classical spin in a field."""
    return x / 3 if x < 1e-3 else float(1 / np.tanh(x) - 1 / x)


def _callen(number: float, length: float) -> float:
    """Relative mean of a quantum spin with a number of waves, from Callen (1963)."""
    if number < 1e-12:
        return 1 - number / length
    if number > 1e4:
        return (length + 1) / (3 * number)
    power = np.exp(-(2 * length + 1) * np.log1p(1 / number))
    return float((length - number + (length + 1 + number) * power) / (length * (1 - power)))


def _grid(size: int, dimension: int) -> tuple[Array, Array]:
    """Waves with more points near zero, where the energies are small, and their weights."""
    nodes, share = np.polynomial.legendre.leggauss(size // 2)
    nodes = np.concatenate([-(nodes + 1), nodes + 1]) / 4
    share = np.concatenate([share, share])
    waves = np.array(list(product(4 * nodes**3, repeat=dimension)))
    weights = np.prod(np.array(list(product(share * nodes**2, repeat=dimension))), axis=1)
    return waves, weights / weights.sum()


def _magnetic_cell(material: Material) -> tuple[int, ...]:
    """Cells of the smallest block where the pattern of the spins repeats."""
    if material.ising:
        raise ValueError("spins that only point up or down have no spin waves")
    if material.order.name in ("none", "other"):
        raise ValueError("the material needs an order")
    shape = []
    for turns in np.array(material.order.waves[:1] if material.order.name != "spiral" else
                          material.order.waves).T:  # fmt: skip
        counts = np.arange(1, 41)
        gaps = np.abs(counts[:, None] * turns - np.round(counts[:, None] * turns)).max(axis=1)
        shape.append(int(counts[np.argmax(gaps / counts < 2e-3)]))
    if material.order.name == "spiral" and material._misfit(shape) > 0.02:
        raise ValueError("the spiral is too long for its spin waves")
    return tuple(shape)


def _spin_waves(material: Material, waves: Array, lengths: Array) -> tuple[Array, Array, Array]:
    """Energies of the waves, their weight in each atom, and the disorder without heat."""
    shape = _magnetic_cell(material)
    if material.order.name == "spiral":
        spins = _first_spins(material, shape)
    else:
        pattern = np.cos(2 * np.pi * _cells(shape) @ np.array(material.order.waves[0]))
        signs = np.sign(np.outer(np.round(pattern), material.order.amplitudes[0])).ravel()
        spins = np.outer(signs, [0.0, 0.0, 1.0] if _upright(material) else [1.0, 0.0, 0.0])
    atoms, cells = material.crystal.atoms, _cells(shape).astype(int)
    count = len(spins)
    lengths = np.tile(lengths, len(cells))
    _, _, dmi = material._arrays
    x, y, z = dmi.T
    none = np.zeros(len(dmi))
    tensors = np.array([[none, z, -y], [-z, none, x], [y, -x, none]]).transpose(2, 0, 1)
    tensors += material._arrays[1][:, None, None] * np.diag([1, 1, material.axial])

    # Two directions across each spin, as a complex vector.
    other = np.where(np.abs(spins[:, :1]) > 0.7, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    first = np.cross(other, spins)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    across = first + 1j * np.cross(spins, first)

    # The energy with two operators for each atom: one that adds a wave and one that removes it.
    normal = np.zeros((len(waves), count, count), dtype=complex)
    opposite, pair = np.zeros_like(normal), np.zeros_like(normal)
    fields = np.zeros((count, 3))
    for bond, tensor in zip(material.bonds, tensors, strict=True):
        phase = np.exp(2j * np.pi * waves @ np.array(bond.cell))
        for start in range(len(cells)):
            end = np.ravel_multi_index(tuple((cells[start] + bond.cell) % shape), shape)
            i, j = start * atoms + bond.start, int(end) * atoms + bond.end
            fields[i] += tensor @ spins[j]
            fields[j] += spins[i] @ tensor
            scale = -0.5 / np.sqrt(lengths[i] * lengths[j])
            hop = scale * (across[i] @ tensor @ across[j].conj()) * phase
            normal[:, i, j] += hop
            normal[:, j, i] += hop.conj()
            back = scale * (across[i].conj() @ tensor @ across[j]) * phase
            opposite[:, i, j] += back
            opposite[:, j, i] += back.conj()
            create = scale * (across[i] @ tensor @ across[j])
            pair[:, i, j] += create * phase
            pair[:, j, i] += create * phase.conj()
    if material.dipoles:
        # Here each pair is twice, and an atom also feels its own copies.
        frame = np.array(material.crystal.vectors)
        places = ((cells @ frame)[:, None] + material.crystal.places).reshape(-1, 3)
        homes = np.repeat(cells, atoms, axis=0)
        moments = np.tile(material.moments, len(cells))
        steps = (places[None] - places[:, None]).reshape(-1, 3)
        turns = np.concatenate([np.zeros((1, waves.shape[1])), waves * shape])
        sums = lattice_sums(np.array(shape)[:, None] * frame, steps, turns)
        sums = sums.reshape(len(turns), count, count, 3, 3)
        sums = sums * (DIPOLE * np.outer(moments, moments))[:, :, None, None]
        fields += np.einsum("ijab,jb->ia", sums[0].real, spins)
        phases = np.exp(2j * np.pi * (homes[None] - homes[:, None]) @ waves.T)
        phases = phases * (-0.5 / np.sqrt(np.outer(lengths, lengths)))[:, :, None]
        parts = np.einsum("wijab,ijw->wijab", sums[1:], phases)
        normal += np.einsum("ia,wijab,jb->wij", across, parts, across.conj())
        opposite += np.einsum("ia,wijab,jb->wij", across.conj(), parts, across)
        pair += np.einsum("ia,wijab,jb->wij", across, parts, across)
    # The higher constants only change the energy of the spins that are not along the axis z.
    constants = np.tile(material._constants, (len(cells), 1))
    square = 1 - spins[:, 2] ** 2
    easy = (
        constants @ [1.0, 0.0, 0.0] + (2 * constants[:, 1] + 3 * constants[:, 2] * square) * square
    )
    fields[:, 2] += 2 * easy * spins[:, 2]
    along = (fields * spins).sum(axis=1)
    if np.abs(np.cross(fields, spins)).max() > 1e-6 * np.abs(fields).max():
        raise ValueError("the anisotropy changes the spiral, so its spin waves are not known")
    where = np.arange(count)
    diagonal = (along - easy * np.abs(across[:, 2]) ** 2) / lengths
    normal[:, where, where] += diagonal
    opposite[:, where, where] += diagonal
    pair[:, where, where] -= easy * across[:, 2] ** 2 / lengths
    matrix = np.block([[normal, pair], [pair.conj().transpose(0, 2, 1), opposite]])
    return _bogoliubov(matrix, float(np.abs(along / lengths).max()))


def _upright(material: Material) -> bool:
    """Whether the spins of an order without turns can point along the axis z."""
    flat = np.any(material._constants.sum(axis=1) < 0)
    return material.easy_axis or not (material.axial < 1 or bool(flat))


def _bogoliubov(matrix: Complex, scale: float) -> tuple[Array, Array, Array]:
    """Diagonalize the energy of the waves with the method of Colpa."""
    count = matrix.shape[-1] // 2
    values = np.linalg.eigvalsh(matrix)
    low = float(values.min())
    if low < -2e-3 * scale:
        raise ValueError("the order of the material is not the state with the least energy")
    matrix = matrix + (max(0.0, -low) + 1e-10 * scale) * np.eye(2 * count)
    root = np.linalg.cholesky(matrix).conj().transpose(0, 2, 1)
    signs = np.repeat([1.0, -1.0], count)
    values, vectors = np.linalg.eigh(root @ (signs[:, None] * root.conj().transpose(0, 2, 1)))
    energies, vectors = values[:, count:], vectors[:, :, count:]
    # The inverse of the root times each vector, which needs no slow system of equations.
    waves = signs[:, None] * (root.conj().transpose(0, 2, 1) @ vectors) / np.sqrt(energies)[:, None]
    parts = np.abs(waves) ** 2
    up, down = parts[:, :count], parts[:, count:]
    return energies, up + down, down.sum(axis=2)


def _longer(material: Material, lengths: Array) -> Material:
    """Material whose spins have the length of quantum spins, the root of S (S + 1)."""
    if np.any(material._constants[:, 1:]):
        raise ValueError("the quantum change is only for the first constant of the anisotropy")
    squares = lengths * (lengths + 1)
    roots = np.sqrt(squares) / lengths
    bonds = []
    for bond in material.bonds:
        factor = float(roots[bond.start] * roots[bond.end])
        x, y, z = (factor * value for value in bond.dmi)
        bonds.append(Bond(bond.start, bond.end, bond.cell, factor * bond.exchange, (x, y, z)))
    # The square of a component of a quantum spin has less weight than the one of a vector.
    easy = roots**2 * np.sqrt(np.maximum(1 - 0.75 / squares, 0))
    kinds = material.crystal.kinds
    return replace(
        material,
        exchange=bonds,
        dmi=(),
        moment=dict(zip(kinds, material.moments * roots, strict=True)),
        anisotropy=dict(zip(kinds, material.anisotropies * easy, strict=True)),
    )


def _quantum_shift(
    material: Material, temperature: float, shape: tuple[int, ...], lengths: Array, steps: int,
    copies: int, seed: int,
) -> tuple[float, float]:  # fmt: skip
    """Part of the critical temperature that quantum spins lose, and its error.

    The first quantum change of the weight of each state moves the cumulant of Binder as much as a
    change of the inverse of the temperature.
    """
    copies *= 8  # as many states as in the last simulation of the critical temperature
    series, spins = _run(
        material, np.array([temperature]), np.zeros(1), shape, steps, steps // 3, copies,
        seed=seed, roots=1 / np.sqrt(lengths * (lengths + 1)),
    )  # fmt: skip
    series = series[0, :, -(steps // _BLOCKS) * _BLOCKS :]
    values = _each_step(series[..., :-1], material, spins.shape[-2])
    square, fourth = values[..., 5], values[..., 6]
    parts = [part.reshape(copies * _BLOCKS, -1).mean(axis=1) for part in (
        square, fourth, series[..., 0], series[..., -1],
        square * series[..., 0], fourth * series[..., 0],
        square * series[..., -1], fourth * series[..., -1],
    )]  # fmt: skip
    blocks = np.array(parts)

    def shift(m: Array) -> Array:
        """Slope of the cumulant with the quantum change, over the one with the energy."""
        slopes = [m[5 + k] / m[1] - 2 * m[4 + k] / m[0] + m[2 + k // 2] for k in (0, 2)]
        return np.asarray(temperature * slopes[1] / slopes[0])

    count = blocks.shape[1]
    total = blocks.sum(axis=1)
    others = shift((total[:, None] - blocks) / (count - 1))
    return float(shift(total / count)), float(np.sqrt((count - 1) * others.var()))
