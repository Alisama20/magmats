"""Magnets of iron and rare earths, with the quantum levels of each ion."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .material import BOLTZMANN, MAGNETON
from .permanent import _JOULE, _TESLA

Array = NDArray[np.float64]


class _Ion(NamedTuple):
    """An ion of a rare earth with three electrons less, in its ground multiplet."""

    spin: float  # J
    factor: float  # of Lande
    stevens: tuple[float, float, float]
    radii: tuple[float, float, float]  # mean r^2, r^4 and r^6 in Bohr radii


# The factors of Stevens come from the rules of Hund, and the tests check them. The radii are the
# ones of A. J. Freeman and J. P. Desclaux, J. Magn. Magn. Mater. 12, 11 (1979).
_IONS: Final = {
    "Pr": _Ion(4, 4 / 5, (-52 / 2475, -4 / 5445, 272 / 4459455), (1.1963, 3.3335, 18.353)),
    "Nd": _Ion(4.5, 8 / 11, (-7 / 1089, -136 / 467181, -1615 / 42513471), (1.114, 2.910, 15.03)),
    "Gd": _Ion(3.5, 2, (0, 0, 0), (0.8671, 1.820, 7.831)),
    "Tb": _Ion(6, 3 / 2, (-1 / 99, 2 / 16335, -1 / 891891), (0.8220, 1.651, 6.852)),
    "Dy": _Ion(7.5, 4 / 3, (-2 / 315, -8 / 135135, 4 / 3864861), (0.7814, 1.505, 6.048)),
    "Ho": _Ion(8, 5 / 4, (-1 / 450, -1 / 30030, -5 / 3864861), (0.7446, 1.379, 5.379)),
    "Er": _Ion(7.5, 6 / 5, (4 / 1575, 2 / 45045, 8 / 3864861), (0.7111, 1.270, 4.816)),
    "Tm": _Ion(6, 7 / 6, (1 / 99, 8 / 49005, -5 / 891891), (0.6804, 1.174, 4.340)),
    "Yb": _Ion(3.5, 8 / 7, (2 / 63, -2 / 1155, 4 / 27027), (0.6522, 1.089, 3.932)),
}

# Measured critical temperatures of R2Fe14B in kelvin. The ions that are not above have no moment.
_CURIE: Final = {
    "Y": 565, "La": 530, "Ce": 424, "Pr": 565, "Nd": 585, "Gd": 661, "Tb": 620, "Dy": 598,
    "Ho": 573, "Er": 554, "Tm": 541, "Yb": 524, "Lu": 535,
}  # fmt: skip

# Field of the iron on the spin of each ion, 2 mu_B H / k_B in kelvin. The one of Pr and Nd is the
# mean of the constants of Toga et al. (2016), the one of Gd was measured with neutrons by
# M. Loewenhaupt et al., J. Appl. Phys. 69, 5593 (1991), and the one of the other ions is the one
# of Dy of M. Yamada et al., Phys. Rev. B 38, 620 (1988).
_EXCHANGE: Final = {"Pr": 621.0, "Nd": 621.0, "Gd": 435.0} | dict.fromkeys(
    ("Tb", "Dy", "Ho", "Er", "Tm", "Yb"), 290.0
)

# Crystal field of neodymium in kelvin, from M. Yamada et al. The other ions have it with their
# own radii.
_CRYSTAL_FIELD: Final = (295.3, -29.5, -22.8)

# Measured anisotropy of the iron in Y2Fe14B in MJ/m3, as D. Miura and A. Sakuma write it.
_IRON: Final = (0.77, 1.21, 0.11)

_VOLUME: Final = 8.80**2 * 12.19  # of a cell in cubic angstrom
_SITES: Final = 8  # rare earths in a cell
_IRON_MOMENT: Final = 125.34  # of a cell in Bohr magnetons
_STIFFNESS: Final = 7.7  # of Nd2Fe14B in pJ/m at 300 K, as J. Fischbacher et al. (2017) take it
_DENSITY: Final = _JOULE * 1e24 / _VOLUME  # from meV in a cell to MJ/m3


@dataclass(frozen=True)
class RareEarthMagnet:
    r"""Properties of a magnet R2Fe14B against the temperature.

    Attributes
    ----------
    ions
        Part of each rare earth. They add to one.
    temperatures
        Temperatures in kelvin.
    curie
        Critical temperature in kelvin.
    anisotropy
        Constants :math:`K_1`, :math:`K_2` and :math:`K_3` in MJ/m³ of the energy
        :math:`K_1 \sin^2 \theta + K_2 \sin^4 \theta + K_3 \sin^6 \theta`, where :math:`\theta` is
        the angle between the iron and the axis z. There is a row for each temperature.
    easy_angle
        Angle in degrees between the axis z and the magnetization.
    saturation
        Field of the magnet in tesla, if all its domains point in the same direction. It is the
        largest remanence that a magnet of this material can have.
    anisotropy_field
        Field in tesla across the axis z that turns the magnetization, as it is measured: the
        slope of the curve in a small field, up to the saturation. If the easy direction is not
        the axis z, it is a NaN. The coercive field of a real magnet is several times smaller.
    iron_moment
        Moment of the iron in Bohr magnetons for each formula.
    ion_moments
        Moment of each ion along the iron in Bohr magnetons, when the iron is along the axis z.
        It is negative if it is opposite to the iron.
    """

    ions: dict[str, float]
    temperatures: Array
    curie: float
    anisotropy: Array
    easy_angle: Array
    saturation: Array
    anisotropy_field: Array
    iron_moment: Array = dataclasses.field(repr=False)
    ion_moments: dict[str, Array] = dataclasses.field(repr=False)

    @property
    def stiffness(self) -> Array:
        """Exchange stiffness in pJ/m, from the measured one of Nd2Fe14B at 300 K.

        It goes with the square of the moment of the iron.
        """
        usual = _IRON_MOMENT / 4 * _iron_order(np.array([300 / _CURIE["Nd"]]))
        return np.asarray(_STIFFNESS * (self.iron_moment / usual) ** 2)

    @property
    def energy_product(self) -> Array:
        """Largest energy product in kJ/m³ that a magnet of this material can have."""
        return np.asarray(self.saturation**2 / (4 * 4e-7 * np.pi) / 1000)


def rare_earth_magnet(
    ions: str | Mapping[str, float],
    temperatures: ArrayLike,
    *,
    curie: float | None = None,
    crystal_field: Sequence[float] = _CRYSTAL_FIELD,
    exchange: Mapping[str, float] | None = None,
) -> RareEarthMagnet:
    """Calculate the properties of R2Fe14B, where R is one rare earth or a mixture.

    Each ion has its quantum levels in the crystal field and in the exchange field of the iron.
    The iron has the measured critical temperature and the measured anisotropy of Y2Fe14B. This is
    the theory of M. Yamada et al., *Physical Review B* **38**, 620 (1988). All the compounds have
    the same crystal field, which they found from magnetization curves.

    Parameters
    ----------
    ions
        One rare earth, such as ``"Nd"``, or the amount of each one, such as
        ``{"Nd": 0.9, "Dy": 0.1}``. Only their ratios count. Cerium has no moment here, because in
        this compound it has four electrons less. Samarium and europium are not here, because
        their excited levels are too close.
    temperatures
        Temperatures in kelvin.
    curie
        Critical temperature in kelvin. By default it is the mean of the measured ones of the
        compounds with only one rare earth.
    crystal_field
        Three constants in kelvin for neodymium, of the orders 2, 4 and 6. Each one is a
        coefficient of the field times the mean power of the radius.
    exchange
        Field of the iron on the spin of some ions, ``2 mu_B H / k_B`` in kelvin at zero
        temperature, instead of the ones of the package.

    Examples
    --------
    >>> magnet = rare_earth_magnet({"Nd": 0.9, "Dy": 0.1}, [293, 423])
    >>> print(magnet.saturation.round(2), magnet.anisotropy_field.round(1))
    [1.53 1.29] [8.2 5.8]
    """
    kelvin = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if kelvin.ndim != 1 or not np.all(kelvin > 0) or not np.all(np.isfinite(kelvin)):
        raise ValueError("the temperatures have to be positive")
    amounts = {ions: 1.0} if isinstance(ions, str) else dict(ions)
    for name, amount in amounts.items():
        if name not in _CURIE:
            raise ValueError(f"the rare earth {name!r} is not one of {', '.join(_CURIE)}")
        if not amount >= 0 or not np.isfinite(amount):
            raise ValueError("the amounts cannot be negative")
    whole = sum(amounts.values())
    if whole <= 0:
        raise ValueError("there has to be some rare earth")
    parts = {name: amount / whole for name, amount in amounts.items() if amount > 0}
    if curie is None:
        curie = sum(part * _CURIE[name] for name, part in parts.items())
    if not curie > 0 or np.any(kelvin >= curie):
        raise ValueError(f"the temperatures have to be below the critical one, {curie:.0f} K")
    if len(crystal_field) != 3:
        raise ValueError("the crystal field has three constants")
    for name in exchange or {}:
        if name not in _IONS:
            raise ValueError(f"{name!r} is not a rare earth with a moment")
    fields = _EXCHANGE | dict(exchange or {})

    order = _iron_order(kelvin / curie)
    iron = _iron_anisotropy(order) / _DENSITY
    theta = np.radians(np.linspace(0, 90, 181))
    square = np.sin(theta) ** 2
    energy = iron[:, None] * square
    # Second derivatives of the energy with the angle of the iron and a field across.
    stiffness, mixed, soft = 2 * iron, -_IRON_MOMENT * order * MAGNETON, np.zeros(len(kelvin))
    sites = []
    moments = {}
    axis = np.zeros(len(kelvin))
    for name, part in parts.items():
        if name not in _IONS:
            continue
        ion = _IONS[name]
        # Field on J in meV. The spin of the electrons is (g - 1) J, and it is against the iron.
        force = (1 - ion.factor) * fields[name] * BOLTZMANN * order
        site = _Site(ion, _crystal_levels(ion, crystal_field), force, BOLTZMANN * kelvin)
        count = part * _SITES
        sites.append((count, site))
        energy += count * site.energy(theta)
        up = site.moment(axis)[1]
        moments[name] = up
        give = site.susceptibility()
        stiffness += count * (force * up / ion.factor - force**2 * give)
        mixed -= count * force * give * ion.factor * MAGNETON
        soft -= count * give * (ion.factor * MAGNETON) ** 2

    easy = theta[energy.argmin(axis=1)]
    whole_moment = _IRON_MOMENT * order * np.stack([np.sin(easy), np.cos(easy)])
    for count, site in sites:
        whole_moment += count * site.moment(easy)
    size = np.hypot(*whole_moment)
    first = stiffness / 2
    powers = np.stack([square**2, square**3], axis=1)
    rest = np.linalg.lstsq(powers, (energy - first[:, None] * square).T, rcond=None)[0]
    along = (easy == 0) & (stiffness > 0)
    slope = mixed**2 / np.where(along, stiffness, np.nan) - soft
    return RareEarthMagnet(
        parts, kelvin, curie, np.column_stack([first, *rest]) * _DENSITY,
        np.abs(np.degrees(np.arctan2(*whole_moment))), size / _VOLUME * _TESLA,
        size * MAGNETON / slope, _IRON_MOMENT / 4 * order, moments,
    )  # fmt: skip


class _Site(NamedTuple):
    """An ion in the crystal field and in the field of the iron, at some temperatures."""

    ion: _Ion
    levels: Array  # energy in meV of each value of Jz, from -J to J
    force: Array  # field on J in meV, for each temperature
    heat: Array  # the temperatures in meV

    def _matrix(self, force: Array, theta: Array) -> Array:
        """Energy of the ion, with the iron at an angle from the axis z."""
        up = np.diag(np.arange(-self.ion.spin, self.ion.spin + 1))
        across = _across(self.ion.spin)
        side, along = (force * one for one in (np.sin(theta), np.cos(theta)))
        return np.asarray(
            np.diag(self.levels) - side[..., None, None] * across - along[..., None, None] * up
        )

    def energy(self, theta: Array) -> Array:
        """Free energy for each temperature and angle, from the one of the first angle."""
        energies = np.linalg.eigvalsh(self._matrix(self.force[:, None], theta))
        heat = self.heat[:, None]
        least = energies[..., 0]
        sums = np.exp(-(energies - least[..., None]) / heat[..., None]).sum(axis=-1)
        free = least - heat * np.log(sums)
        return np.asarray(free - free[:, :1])

    def moment(self, theta: Array) -> Array:
        """Moment across the axis z and along it, with one angle for each temperature."""
        energies, states = np.linalg.eigh(self._matrix(self.force, theta))
        weights = np.exp(-(energies - energies[:, :1]) / self.heat[:, None])
        weights /= weights.sum(axis=1, keepdims=True)
        up = np.arange(-self.ion.spin, self.ion.spin + 1)
        means = [(weights * (states * (one @ states)).sum(axis=1)).sum(axis=1)
                 for one in (_across(self.ion.spin), np.diag(up))]  # fmt: skip
        return self.ion.factor * np.stack(means)

    def susceptibility(self) -> Array:
        """Mean of Jx for each meV of a small field across, with the iron along the axis z."""
        up = np.arange(-self.ion.spin, self.ion.spin + 1)
        energies = (self.levels - self.force[:, None] * up) / self.heat[:, None]
        weights = np.exp(energies.min(axis=1, keepdims=True) - energies)
        weights /= weights.sum(axis=1, keepdims=True)
        # Jx only joins a level with the next one, and each pair counts twice.
        gap = np.diff(energies, axis=1)
        same = np.abs(gap) < 1e-6
        change = np.where(same, weights[:, 1:], -np.diff(weights, axis=1) / np.where(same, 1, gap))
        beside = np.diag(_across(self.ion.spin), 1)
        return np.asarray(2 * (beside**2 * change).sum(axis=1) / self.heat)


def _iron_order(ratio: Array) -> Array:
    """Order of the iron against the temperature over the critical one.

    It is the measured shape for these compounds. M. D. Kuz'min, Phys. Rev. Lett. 94, 107204.
    """
    return np.asarray(np.cbrt(1 - 0.6 * ratio**1.5 - 0.4 * ratio**2.5))


def _iron_anisotropy(order: Array) -> Array:
    """Anisotropy of the iron in MJ/m³, which grows with the temperature up to 400 K."""
    one, two, three = _IRON
    third, tenth, last = order**3, order**10, order**21
    middle = 8 / 7 * (third - 18 / 11 * tenth + 7 / 11 * last)
    return np.asarray(one * third + 8 / 7 * two * (third - tenth) + three * middle)


def _crystal_levels(ion: _Ion, crystal_field: Sequence[float]) -> Array:
    """Energy in meV of each value of Jz in the crystal field, from -J to J."""
    spin = np.arange(-ion.spin, ion.spin + 1)
    square = ion.spin * (ion.spin + 1)
    operators = (
        3 * spin**2 - square,
        35 * spin**4 - (30 * square - 25) * spin**2 + 3 * square**2 - 6 * square,
        231 * spin**6 - (315 * square - 735) * spin**4
        + (105 * square**2 - 525 * square + 294) * spin**2
        - 5 * square**3 + 40 * square**2 - 60 * square,
    )  # fmt: skip
    ratios = np.divide(ion.radii, _IONS["Nd"].radii)
    scales = np.multiply(crystal_field, ion.stevens) * ratios * BOLTZMANN
    return np.asarray(sum(a * b for a, b in zip(scales, operators, strict=True)))


def _across(spin: float) -> Array:
    """Matrix of Jx, with the values of Jz from -J to J."""
    low = np.arange(-spin, spin)
    beside = np.sqrt(spin * (spin + 1) - low * (low + 1)) / 2
    return np.asarray(np.diag(beside, 1) + np.diag(beside, -1))
