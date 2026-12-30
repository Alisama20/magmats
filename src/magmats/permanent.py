"""Permanent magnets: anisotropy energy and the field that a hot magnet resists."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _kernels
from .analysis import quantum_exchange
from .material import BOLTZMANN, MAGNETON, Material
from .simulate import _BLOCKS, _first_spins, _forces, _shape

Array = NDArray[np.float64]

_JOULE = 1.602176634e-22  # joules in a meV
_TESLA = 4e-7 * np.pi * 9.2740100783e6  # one Bohr magneton for each cubic angstrom, in tesla


@dataclass(frozen=True)
class PermanentMagnet:
    r"""Properties of a permanent magnet against the temperature.

    The energy of the magnet depends on the angle :math:`\theta` between its magnetization and the
    axis z as :math:`K_1 \sin^2 \theta + K_2 \sin^4 \theta + K_3 \sin^6 \theta`.

    Attributes
    ----------
    material
        The material.
    temperatures
        Temperatures in kelvin.
    angles
        Angles of the simulations in degrees.
    torques, torques_error
        Slope of the energy with the angle, in meV for each atom, with a row for each temperature.
    moments, moments_error
        Moment of each atom in Bohr magnetons, along the direction of each angle.
    constants, constants_error
        The three constants in meV for each atom, with a row for each temperature.
    """

    material: Material
    temperatures: Array
    angles: Array = dataclasses.field(repr=False)
    torques: Array = dataclasses.field(repr=False)
    torques_error: Array = dataclasses.field(repr=False)
    moments: Array = dataclasses.field(repr=False)
    moments_error: Array = dataclasses.field(repr=False)
    constants: Array
    constants_error: Array = dataclasses.field(repr=False)

    @property
    def _volume(self) -> float:
        """Volume of each atom in cubic angstrom."""
        crystal = self.material.crystal
        if crystal.dimension != 3:
            raise ValueError("a layer has no volume")
        return float(abs(np.linalg.det(np.array(crystal.vectors)))) / crystal.atoms

    @property
    def anisotropy(self) -> Array:
        """The three constants in MJ/m³, with a row for each temperature."""
        return self.constants * _JOULE * 1e24 / self._volume

    @property
    def anisotropy_error(self) -> Array:
        """Error of the constants in MJ/m³."""
        return self.constants_error * _JOULE * 1e24 / self._volume

    @property
    def easy_angle(self) -> Array:
        """Angle in degrees between the axis z and the direction with the least energy."""
        square = np.linspace(0, 1, 20001)
        first, second, third = self.constants.T[..., None]
        energy = (first + (second + third * square) * square) * square
        return np.asarray(np.degrees(np.arcsin(np.sqrt(square[energy.argmin(axis=1)]))))

    @property
    def magnetization(self) -> Array:
        """Moment of each atom in Bohr magnetons, along the direction with the least energy."""
        nearest = np.abs(self.angles - self.easy_angle[:, None]).argmin(axis=1)
        return np.take_along_axis(self.moments, nearest[:, None], axis=1)[:, 0]

    @property
    def saturation(self) -> Array:
        """Field of the magnet in tesla, if all its domains point in the same direction.

        It is the largest remanence that a magnet of this material can have.
        """
        return self.magnetization / self._volume * _TESLA

    @property
    def anisotropy_field(self) -> Array:
        """Opposite field in tesla that turns a perfect magnet around at once.

        The coercive field of a real magnet is smaller, because it has defects and its own field.
        If the easy direction is not the axis z, it is a NaN.
        """
        along = self.constants[:, 0] > 0
        field = 2 * self.constants[:, 0] / (self.moments[:, 0] * MAGNETON)
        return np.where(along & (self.easy_angle == 0), field, np.nan)

    @property
    def anisotropy_field_error(self) -> Array:
        """Error of the anisotropy field in tesla."""
        return 2 * self.constants_error[:, 0] / (self.moments[:, 0] * MAGNETON)

    @property
    def energy_product(self) -> Array:
        """Largest energy product in kJ/m³ that a magnet of this material can have."""
        return self.saturation**2 / (4 * 4e-7 * np.pi) / 1000


def permanent_magnet(
    material: Material,
    temperatures: ArrayLike,
    *,
    size: int | Sequence[int] | None = None,
    steps: int = 2000,
    warm: int | None = None,
    copies: int = 2,
    angles: int = 8,
    curie: float | None = None,
    metal: Sequence[str] | None = None,
    seed: int | None = None,
) -> PermanentMagnet:
    """Calculate the anisotropy and the saturation of a magnet at some temperatures.

    Each simulation holds the direction of the whole moment at an angle from the axis z, and the
    spins can move. The torque that they make is the slope of the free energy. This is the
    constrained Monte Carlo of P. Asselin et al., *Physical Review B* **82**, 054415 (2010).

    Parameters
    ----------
    material
        A ferromagnet or a ferrimagnet. The axis z is the one of its anisotropy.
    temperatures
        Temperatures in kelvin, below the critical one.
    size
        Number of cells of the crystal in each direction. By default there are about 4000 atoms.
    steps, warm, copies, seed
        As in `simulate`, for each angle.
    angles
        Number of angles between the axis z and the plane across it, without counting these two.
    curie, metal
        Measured critical temperature in kelvin, and the kinds of atoms of the metal. With them
        the temperatures are the real ones, because the exchange changes as in
        `quantum_exchange`. Without them, it is a simulation of classical spins.

    Examples
    --------
    >>> from magmats import cubic
    >>> model = Material("model", cubic(3), [10.0], moment=2, anisotropy=0.1)
    >>> found = permanent_magnet(model, [1, 100], size=8, steps=200, seed=1)
    >>> cold, warm = found.anisotropy[:, 0]
    >>> bool(0.55 < cold < 0.6), bool(warm < cold / 2)
    (True, True)
    """
    kelvin = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if kelvin.ndim != 1 or not np.all(kelvin > 0) or not np.all(np.isfinite(kelvin)):
        raise ValueError("the temperatures have to be positive")
    if material.order.name not in ("ferromagnet", "ferrimagnet"):
        raise ValueError("a permanent magnet has to be a ferromagnet or a ferrimagnet")
    if material.ising:
        raise ValueError("spins that only point up or down have no angle")
    if steps < _BLOCKS or copies < 1 or angles < 3:
        raise ValueError(f"there have to be at least {_BLOCKS} steps, one copy and three angles")
    if curie is None and metal is not None:
        raise ValueError("the metal needs its critical temperature")
    crystal = material.crystal
    if size is None:
        size = max(3, round((4000 / crystal.atoms) ** (1 / crystal.dimension)))
    shape = _shape(material, size)
    if warm is None:
        warm = steps // 3
    degrees = np.linspace(0, 90, angles + 2)
    theta = np.radians(degrees)
    axes = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], axis=1)
    signs = _first_spins(material, shape)[:, 2]
    if signs.reshape(-1, crystal.atoms)[0] @ material.moments < 0:
        signs = -signs
    # Each run has its own exchange, or there is only one with all the temperatures.
    runs = [(material, kelvin)]
    if curie is not None:
        changed = quantum_exchange(
            material, kelvin, curie, metal=metal, steps=1000, copies=2, seed=seed
        )
        runs = [(one, kelvin[k : k + 1]) for k, one in enumerate(changed)]
    count = len(axes) * copies
    seeds = np.random.SeedSequence(seed).generate_state(len(kelvin) * count).astype(np.int64)
    series = np.empty((len(kelvin) * count, steps, 2))
    first = 0
    for one, heat in runs:
        last = first + len(heat) * count
        order = np.tile(np.repeat(axes, copies, axis=0), (len(heat), 1))
        spins = signs[None, :, None] * order[:, None]
        _kernels.hold(
            spins, *_forces(one, shape), material.moments, order, np.repeat(heat, count), warm,
            steps, seeds[first:last], series[first:last],
        )  # fmt: skip
        first = last
    atoms = len(signs)
    length = steps // _BLOCKS
    blocks = series[:, -length * _BLOCKS :].reshape(len(kelvin), len(axes), -1, length, 2)
    means = blocks.mean(axis=3) / atoms
    values = means.mean(axis=2)
    errors = means.std(axis=2, ddof=1) / means.shape[2] ** 0.5
    torques, spread = values[..., 1] * BOLTZMANN, errors[..., 1] * BOLTZMANN

    # The slope of the energy for each constant, without the two angles where it is zero.
    square = np.sin(theta[1:-1]) ** 2
    slopes = np.sin(2 * theta[1:-1])[:, None] * np.stack(
        [np.ones_like(square), 2 * square, 3 * square**2], axis=1
    )
    # One error for each temperature is more reliable than one for each angle.
    noise = np.sqrt((spread[:, 1:-1] ** 2).mean(axis=1))
    inverse = np.linalg.inv(slopes.T @ slopes)
    constants = torques[:, 1:-1] @ slopes @ inverse
    return PermanentMagnet(
        material, kelvin, degrees, torques, spread, values[..., 0], errors[..., 0], constants,
        np.outer(noise, np.sqrt(np.diagonal(inverse))),
    )  # fmt: skip
