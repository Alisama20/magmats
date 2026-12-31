"""Coercive field of the grains of a permanent magnet, with defects, shells and heat."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from . import _kernels
from .rare_earth import RareEarthMagnet

Array = NDArray[np.float64]

# Lengths are in nm, fields in tesla and energies in 1e-21 J, so a density is in MJ/m3.
_BOLTZMANN: Final = 1.380649e-2
_VACUUM: Final = 0.4 * np.pi  # the product of two fields divided by this is a density
_ATTEMPTS: Final = 1e11  # times that a nucleus tries to grow in a second
_CELL: Final = 0.75  # side of a cell in units of sqrt(A / K1)
_BOX: Final = 16  # the same for the part of the grain that can turn
_MOST_CELLS: Final = 64


@dataclass(frozen=True)
class HardMagnet:
    """Constants of a material with one easy axis against the temperature.

    Use it for measured constants, or for a material that is not in the package.

    Attributes
    ----------
    temperatures
        Temperatures in kelvin.
    saturation
        Saturation in tesla at each temperature.
    anisotropy
        Constants K1, K2 and K3 in MJ/m³, with a row for each temperature. If there is only one
        number for each temperature, it is K1.
    stiffness
        Exchange stiffness in pJ/m at each temperature.

    Examples
    --------
    >>> magnet = HardMagnet([300, 450], [1.61, 1.29], [4.3, 2.09], [7.7, 4.89])
    >>> print(magnet.anisotropy_field.round(2))
    [6.71 4.07]
    """

    temperatures: Array
    saturation: Array
    anisotropy: Array
    stiffness: Array

    def __post_init__(self) -> None:
        for name in ("temperatures", "saturation", "stiffness"):
            values = np.atleast_1d(np.asarray(getattr(self, name), dtype=float))
            if values.ndim != 1 or not np.all(np.isfinite(values)) or not np.all(values > 0):
                raise ValueError(f"the {name} has to be positive")
            object.__setattr__(self, name, values)
        count = len(self.temperatures)
        given = np.asarray(self.anisotropy, dtype=float)
        if given.ndim < 2:
            given = np.atleast_1d(given)[:, None]
        if given.ndim != 2 or given.shape[1] > 3 or not np.all(np.isfinite(given)):
            raise ValueError("the anisotropy has from one to three constants for each temperature")
        object.__setattr__(self, "anisotropy", np.pad(given, ((0, 0), (0, 3 - given.shape[1]))))
        if {len(self.saturation), len(self.stiffness), len(given)} != {count}:
            raise ValueError("there has to be a value for each temperature")

    @property
    def anisotropy_field(self) -> Array:
        """Field in tesla that turns a perfect magnet without a field of its own."""
        return np.asarray(2 * self.anisotropy[:, 0] * _VACUUM / self.saturation)


@dataclass(frozen=True)
class CoerciveField:
    """Coercive field of a magnet against the temperature.

    Attributes
    ----------
    temperatures
        Temperatures in kelvin.
    field
        Coercive field in tesla, with heat.
    static
        The same without heat.
    nucleus
        Activation volume in nm³: how much the barrier falls with the field, divided by the
        saturation. A nucleus that has turned around completely has half of it. It is infinite if
        the whole grain turns at once.
    """

    temperatures: Array
    field: Array
    static: Array
    nucleus: Array


def coercive_field(
    magnet: RareEarthMagnet | HardMagnet,
    *,
    size: float = 5000.0,
    skin: float = 0.0,
    shell: tuple[RareEarthMagnet | HardMagnet, float] | None = None,
    neighbors: float = 0.0,
    angle: float = 10.0,
    seconds: float = 1.0,
) -> CoerciveField:
    """Calculate the opposite field that a grain of a permanent magnet resists.

    The grain is a cube with its easy axis along a side, and the reversal starts at a corner. The
    atoms are not here: the magnetization is continuous, with the exchange, the anisotropy, the
    field of the grain on itself and the applied field. Without heat, the grain turns when it is
    not stable. With heat, it turns when the barrier is only ``ln(1e11 seconds)`` times ``k_B T``,
    which is 25 for one second. It takes some seconds for each temperature.

    A large grain has to be hard: with an anisotropy field below twice the saturation the result is
    NaN. The field of a grain like that turns its inside far from the corner, and here only the
    corner can turn.

    Parameters
    ----------
    magnet
        The material: the result of :func:`rare_earth_magnet`, or measured constants in a
        :class:`HardMagnet`. Its easy direction has to be the axis.
    size
        Side of the grain in nm. The default is the one of a sintered magnet.
    skin
        Thickness in nm of a damaged layer without anisotropy on the surface of the grain. Real
        magnets have one, and it takes away a large part of the coercive field.
    shell
        Another magnet, at the same temperatures, and its thickness in nm. It is below the skin,
        such as the layer with dysprosium that the diffusion in the boundaries of the grains makes.
    neighbors
        Field of the grains around against this one, as a part of the saturation. It is zero if
        each grain turns on its own, because at the coercive field half of them have turned and
        their fields cancel. It is one half if the reversal goes from grain to grain, because the
        ones above the corner have already turned.
    angle
        Angle in degrees between the field and the easy axis, up to 45.
    seconds
        Time that the magnet has to resist.

    Examples
    --------
    >>> from magmats import coercive_field, rare_earth_magnet
    >>> magnet = rare_earth_magnet({"Nd": 0.9, "Dy": 0.1}, [293, 423])
    >>> hot = coercive_field(magnet, skin=0.5, neighbors=0.5)  # doctest: +SKIP
    """
    for name, value in (("size", size), ("seconds", seconds)):
        if not value > 0 or not np.isfinite(value):
            raise ValueError(f"the {name} has to be positive")
    if not skin >= 0 or not neighbors >= 0 or not np.isfinite(skin + neighbors):
        raise ValueError("the skin and the neighbors cannot be negative")
    if not 0 <= angle <= 45:
        raise ValueError("the angle has to be between 0 and 45 degrees")
    if _ATTEMPTS * seconds <= np.e:
        raise ValueError("the time is too short")
    cores = _phases(magnet)
    layers: list[list[tuple[float, _Phase]]] = [[] for _ in cores]
    outer = cores
    if shell is not None:
        other, thickness = shell
        if not thickness > 0 or not np.isfinite(thickness):
            raise ValueError("the thickness of the shell has to be positive")
        if not np.array_equal(other.temperatures, magnet.temperatures):
            raise ValueError("the shell has to be at the same temperatures")
        outer = _phases(other)
        layers = [[(thickness, phase)] for phase in outer]
    if skin > 0:
        for phase, below in zip(outer, layers, strict=True):
            below.insert(0, (skin, phase._replace(anisotropy=np.zeros(3))))
    if 2 * sum(thickness for thickness, _ in layers[0]) >= size:
        raise ValueError("the layers do not fit in the grain")
    trials = np.log(_ATTEMPTS * seconds)

    def solve(number: int) -> tuple[float, float, float]:
        corner = _corner(size, [*layers[number], (0.0, cores[number])], angle)
        if np.isfinite(corner.limit) and corner.top < 2 * corner.core.saturation:
            return np.nan, np.nan, np.nan
        return _resist(corner, trials * _BOLTZMANN * magnet.temperatures[number])

    _demagnetization(8)  # compile and load before the threads
    with ThreadPoolExecutor(max(1, min(len(cores), (os.cpu_count() or 2) // 2))) as pool:
        field, static, nucleus = np.transpose(list(pool.map(solve, range(len(cores)))))
    less = neighbors * magnet.saturation
    return CoerciveField(
        magnet.temperatures, np.maximum(field - less, 0), np.maximum(static - less, 0), nucleus
    )


class _Phase(NamedTuple):
    """Constants of one material of the grain at one temperature."""

    saturation: float  # tesla
    stiffness: float  # pJ/m
    anisotropy: Array  # three constants in MJ/m3


def _phases(magnet: RareEarthMagnet | HardMagnet) -> list[_Phase]:
    """Constants of a magnet at each temperature."""
    constants = magnet.anisotropy.copy()
    # The ions of a rare earth lag behind the iron, and the measured field has that inside.
    constants[:, 0] = magnet.anisotropy_field * magnet.saturation / (2 * _VACUUM)
    if not np.all(constants[:, 0] > 0):
        raise ValueError("the easy direction of the magnet has to be the axis")
    rows = zip(magnet.saturation, magnet.stiffness, constants, strict=True)
    return [_Phase(float(field), float(exchange), three) for field, exchange, three in rows]


def _corner(size: float, layers: Sequence[tuple[float, _Phase]], angle: float) -> _Corner:
    """Make the corner of a grain with cells that are small enough."""
    core = layers[-1][1]
    wall = np.sqrt(core.stiffness / core.anisotropy[0])
    side = _CELL * wall
    cells = int(np.ceil((sum(thickness for thickness, _ in layers) + _BOX * wall) / side))
    if cells * side > size:
        cells = max(int(np.ceil(size / side)), 4)
        side = size / cells
    if cells > _MOST_CELLS:
        raise ValueError("the layers are too thick")
    return _Corner(size, cells, side, layers, angle)


class _Corner:
    """The corner of a grain with the shape of a cube, where the reversal starts.

    The cells of the corner can turn. The rest of the grain is uniform and only makes a field.
    """

    def __init__(
        self, size: float, cells: int, side: float, layers: Sequence[tuple[float, _Phase]],
        angle: float,
    ):  # fmt: skip
        width = cells * side
        shape = (cells,) * 3
        self.cells, self.side = cells, side
        self.saturation = np.zeros(shape)
        self.stiffness = np.zeros(shape)
        self.anisotropy = np.zeros((*shape, 3))
        self.outside = np.zeros((*shape, 3, 3))
        edges = np.arange(cells + 1) * side
        depth = 0.0
        before = _Phase(0.0, 0.0, np.zeros(3))
        for thickness, phase in layers:
            top = np.minimum(edges[1:], size - depth)
            inside = np.clip(top - np.maximum(edges[:-1], depth), 0, None) / side
            part = np.einsum("i,j,k->ijk", inside, inside, inside)
            more = phase.saturation - before.saturation
            self.saturation += part * more
            self.stiffness += part * (phase.stiffness - before.stiffness)
            self.anisotropy += part[..., None] * (phase.anisotropy - before.anisotropy)
            if size > width:
                middle = (edges[1:] + edges[:-1]) / 2
                self.outside += more * _cube_field(middle, depth, size - depth)
                self.outside -= more * _cube_field(middle, depth, width)
            depth += thickness
            before = phase
        self.core = before
        self.density = self.saturation[..., None] / _VACUUM
        self.factors = _demagnetization(cells)
        tilt = np.radians(angle)
        self.direction = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
        reach = sum(thickness for thickness, _ in layers[:-1])
        wall = np.sqrt(before.stiffness / before.anisotropy[0])
        middle = (edges[1:] + edges[:-1]) / 2
        square = middle**2
        far = np.sqrt(square[:, None, None] + square[:, None] + square)
        self.window = np.exp(-((far / (reach + 7 * wall)) ** 4))
        self.wall = wall
        self.deep = min(int((reach + 6 * wall) / side), cells // 2 if size <= width else cells - 2)
        self.scale = before.anisotropy[0]
        self.top = 2 * self.scale * _VACUUM / before.saturation
        # Strong enough to stop a nucleus of some walls, or the whole of a very small grain.
        volume = min((2 * wall) ** 3, size**3 / 3)
        self.spring = self.top * _VACUUM / before.saturation / volume
        self.nucleus: Array | None = None
        # A nucleus at the end of the corner would cost only a half, so the last cells are still.
        self.free = np.ones((*shape, 1))
        if size > width:
            self.free[-1] = self.free[:, -1] = self.free[:, :, -1] = 0
        bend = 2 - 2 * np.cos(np.pi * np.arange(cells) / cells)
        bend = bend[:, None, None] + bend[:, None] + bend
        self.waves = 2 * before.stiffness / side**2 * bend + 2 * self.scale
        # In a small grain all the cells can turn, and there is nothing outside.
        self.limit = self.whole() if size > width else np.inf

    def rest(self, field: float) -> Array:
        """Direction of the inside of a large grain in an opposite field, or NaN if it turns."""
        theta = np.linspace(0, np.pi / 2, 9001)
        square = np.sin(theta) ** 2
        first, second, third = self.core.anisotropy
        up = self.direction[2] * np.cos(theta) + self.direction[0] * np.sin(theta)
        energy = square * (first + square * (second + square * third))
        energy -= self.core.saturation * field / _VACUUM * up
        falls = np.flatnonzero(np.diff(energy) > 0)
        best = theta[falls[0]] if len(falls) else np.nan
        return np.array([np.sin(best), 0.0, np.cos(best)])

    def whole(self) -> float:
        """Find the opposite field where the inside of a large grain turns by itself."""
        low, high = 0.0, self.top
        while np.isfinite(self.rest(high)[0]):
            low, high = high, 1.5 * high
        while high - low > 1e-4 * high:
            middle = (low + high) / 2
            if np.isfinite(self.rest(middle)[0]):
                low = middle
            else:
                high = middle
        return low

    def own_field(self, spins: Array) -> Array:
        """Field that the cells of the corner make on themselves, in tesla."""
        cells = self.cells
        double = 2 * cells
        # The cells outside the corner are zero, and their lines need no transform.
        waves = np.moveaxis(self.saturation[..., None] * spins, 3, 0)
        waves = fft.rfft(waves, double, axis=3)
        waves = fft.fft(waves, double, axis=2)
        waves = fft.fft(waves, double, axis=1)
        _kernels.grain_waves(self.factors, waves)
        waves = fft.ifft(waves, axis=1)[:, :cells]
        waves = fft.ifft(waves, axis=2)[:, :, :cells]
        return np.asarray(-np.moveaxis(fft.irfft(waves, double, axis=3)[..., :cells], 0, 3))

    def energy(self, spins: Array, applied: Array) -> tuple[float, Array]:
        """Energy, and its slope for each cell divided by the volume of the cell."""
        slope = np.empty_like(spins)
        energy = _kernels.grain_energy(spins, self.stiffness, self.anisotropy, self.side, slope)
        own = self.own_field(spins)
        slope -= self.density * (own + applied)
        energy -= float(np.sum(self.density * spins * (own / 2 + applied)))
        return energy * self.side**3, slope

    def relax(
        self, spins: Array, field: float, hold: float | None = None, precision: float = 5e-4,
    ) -> tuple[Array, float, float]:  # fmt: skip
        """Least energy close to some spins: the spins, the energy, and the push of the spring.

        The spring holds the moment of the corner along the field at the value ``hold``.
        """
        applied = field * self.direction
        if np.isfinite(self.limit):
            applied = applied + self.outside @ self.rest(field)
        pull = self.window[..., None] * self.density * self.direction

        def slope_of(spins: Array) -> tuple[float, float, Array]:
            energy, slope = self.energy(spins, applied)
            push = 0.0
            if hold is not None:
                push = self.spring * (hold - self.held(spins))
                slope -= push * pull
            return energy, push, _across(slope, spins) * self.free

        def way(slope: Array, spins: Array) -> Array:
            found = self.smooth(slope)
            if hold is not None:
                line = _across(pull, spins) * self.free
                soft = self.smooth(line)
                stiff = self.spring * self.side**3
                part = stiff * np.sum(line * found) / (1 + stiff * np.sum(line * soft))
                found -= part * soft
            return _across(found, spins) * self.free

        energy, push, slope = slope_of(spins)
        step = 0.5
        for turn in range(1000):
            if np.abs(slope).max() < precision * self.scale:
                break
            if hold is None and turn % 5 == 0 and self.turned(spins):
                break
            new = spins - step * way(slope, spins)
            new /= np.linalg.norm(new, axis=-1, keepdims=True)
            energy, push, changed = slope_of(new)
            # The steps of J. Barzilai and J. M. Borwein (1988).
            moved = new - spins
            both = float(np.sum(moved * (changed - slope)))
            step = step * float(-np.sum(moved * slope)) / both if both > 0 else 2 * step
            step = min(max(step, 0.05), 10.0)
            spins, slope = new, changed
        return spins, energy, push

    def smooth(self, slope: Array) -> Array:
        """Solve the exchange and the anisotropy of a uniform crystal for some slope."""
        axes = (0, 1, 2)
        waves = fft.dctn(slope, axes=axes)
        return np.asarray(fft.idctn(waves / self.waves[..., None], axes=axes))

    def held(self, spins: Array) -> float:
        """Moment of the corner along the field that the spring holds, in 1e-21 J/T."""
        along = spins @ self.direction
        return float(np.sum(self.window * self.density[..., 0] * along)) * self.side**3

    def moment(self, spins: Array) -> float:
        """Moment of all the cells along the field, in 1e-21 J/T."""
        return float(np.sum(self.density[..., 0] * (spins @ self.direction))) * self.side**3

    def turned(self, spins: Array) -> bool:
        """Whether the inside of the grain has already turned around."""
        return bool(spins[(self.deep,) * 3][2] < 0)

    def start(self) -> Array:
        """Give the spins without a field."""
        return np.broadcast_to([0.0, 0.0, 1.0], (*self.saturation.shape, 3)).copy()

    def static(self, precision: float) -> float:
        """Find the largest field that the grain resists without heat."""
        spins = self.start()
        field, step = 0.0, self.top / 5
        while step > precision * max(field, 0.05 * self.top):
            step = min(step, self.limit - field)
            new = self.relax(spins, field + step)[0]
            if self.turned(new):
                step /= 2
            elif field + step >= self.limit:
                return self.limit
            else:
                field, spins = field + step, new
        return float(field + step / 2)

    def saddle(
        self, field: float, spins: Array, stride: float = 1.0, ends: float = np.inf
    ) -> tuple[Array, float]:
        """Move the spring from some spins to a nucleus where it does not push.

        It gives the nucleus and its energy, which is infinite if it is above ``ends``. ``stride``
        changes the first step of the spring.
        """
        unit, small = 0.2 * self.top, 2e-3 * self.top
        usual = self.spring
        step = stride * unit / usual
        hold = self.held(spins)
        # Before the nucleus: hold, push, spins and energy. After it: hold and push.
        below: tuple[float, float, Array, float] | None = None
        above: tuple[float, float] | None = None
        for turn in range(200):
            if below is None:
                trial = hold + step if above is None else above[0] - step
            elif above is None:
                trial = below[0] + step
            else:
                part = max(below[1] / (below[1] - above[1]), 0.1) if turn % 3 else 0.5
                trial = below[0] + part * (above[0] - below[0])
            start = spins if below is None else below[2]
            both = below is not None and above is not None
            new, energy, push = self.relax(start, field, trial, 5e-4 if both else 4e-3)
            if both and abs(push) < small:
                return new, energy
            if push > 0:
                if above is None and energy > ends:
                    break
                if below is not None and abs(push - below[1]) < unit / 4:
                    step *= 1.3
                below = (trial, push, new, energy)
            else:
                above = (trial, push)
                if below is None:
                    # The last nucleus is too large for this field. Pull it back harder.
                    if turn == 12:
                        break
                    step *= 1.5
                    if not self.turned(new):
                        spins = new
            if below is None or above is None:
                continue
            gap = (above[0] - below[0]) * self.spring / unit
            if below[1] < small:
                return below[2], below[3]
            if gap < 0.1 and below[1] - above[1] > unit / 4:
                # The nucleus jumps over the top, so the spring is too soft.
                if self.spring > 20 * usual:
                    # With any spring there are two states here, and it only goes down from now on.
                    self.spring = usual
                    return below[2], below[3]
                self.spring *= 3
                step = unit / self.spring
                below = (self.held(below[2]) + below[1] / self.spring, *below[1:])
                above = None
            elif gap < 1e-3:
                return below[2], below[3]
        return spins, np.inf

    def barrier(self, field: float, most: float) -> tuple[float, float]:
        """Energy that the grain needs to turn around, and its slope with the field.

        The energy is infinite if it is above ``most``.
        """
        if field > self.limit:
            return 0.0, 0.0
        spins, rest, _ = self.relax(self.start(), field)
        if self.turned(spins):
            return 0.0, 0.0
        first = self.moment(spins)
        if self.nucleus is not None:
            nucleus, energy = self.saddle(field, self.nucleus, 0.1)
            if np.isfinite(energy) and energy > rest:
                self.nucleus = nucleus
                return energy - rest, self.moment(nucleus) - first
        highest, slope, lowest, stride = 0.0, 0.0, rest, 1.0
        for _ in range(8):  # some nuclei stop at a layer and need a second jump
            nucleus, energy = self.saddle(field, spins, stride, lowest + most)
            if not np.isfinite(energy):
                return np.inf, 0.0
            if energy - lowest > highest:
                highest, slope = energy - lowest, self.moment(nucleus) - first
                self.nucleus = nucleus
            hold = self.held(nucleus) + 0.6 * stride * self.top / self.spring
            after, energy, _ = self.relax(self.relax(nucleus, field, hold)[0], field)
            if self.turned(after):
                return highest, slope
            if self.held(after) <= self.held(nucleus):
                stride *= 3  # it came back, so that was not the top
            else:
                spins, lowest = after, min(lowest, energy)
        return np.inf, 0.0


def _across(vectors: Array, spins: Array) -> Array:
    """Part of some vectors across the spins."""
    return np.asarray(vectors - np.sum(vectors * spins, axis=-1, keepdims=True) * spins)


def _resist(corner: _Corner, heat: float) -> tuple[float, float, float]:
    """Field that a grain resists with and without heat, and its activation volume in nm³.

    ``heat`` is the energy that the grain finds, in 1e-21 J.
    """
    cold = corner.static(0.03)
    low, high = 0.0, cold
    field = 0.85 * cold
    volume = 0.0
    if cold == corner.limit and corner.barrier(0.998 * cold, heat)[0] > heat:
        return cold, cold, np.inf  # the inside turns before the heat can make a nucleus
    while high - low > 2e-3 * cold:
        energy, slope = corner.barrier(field, 3 * heat)
        if slope > 0:
            volume = slope * _VACUUM / corner.core.saturation
        if abs(energy - heat) < 0.01 * heat:
            break
        if energy > heat:
            low = field
        else:
            high = field
        guess = (low + high) / 2
        if 0 < energy < np.inf:
            # Close to its end the barrier is a power of the field that is left.
            power = np.clip(slope * (cold - field) / energy, 1, 3)
            better = cold - (cold - field) * (heat / energy) ** (1 / power)
            guess = better if low < better < high else guess
        field = guess
    return field, cold, volume


@lru_cache(maxsize=4)
def _demagnetization(cells: int) -> Array:
    """Fourier transform of the factors between cubic cells, of A. J. Newell et al. (1993)."""
    steps = np.arange(-cells - 1, cells + 2, dtype=float)
    x, y, z = np.meshgrid(steps, steps, steps, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)

    def log(a: Array, b: Array, c: Array) -> Array:
        size = np.hypot(b, c)
        return np.asarray(np.arcsinh(np.divide(a, size, out=np.zeros_like(a), where=size > 0)))

    def angle(a: Array, b: Array, c: Array) -> Array:
        down = c * r
        return np.asarray(np.arctan(np.divide(a * b, down, out=np.zeros_like(a), where=down != 0)))

    along = (
        y / 2 * (z**2 - x**2) * log(y, x, z)
        + z / 2 * (y**2 - x**2) * log(z, x, y)
        - x * y * z * angle(y, z, x)
        + (2 * x**2 - y**2 - z**2) * r / 6
    )
    across = (
        x * y * z * log(z, x, y)
        + y / 6 * (3 * z**2 - y**2) * log(x, y, z)
        + x / 6 * (3 * z**2 - x**2) * log(y, x, z)
        - z**3 / 6 * angle(x, y, z)
        - z * y**2 / 2 * angle(x, z, y)
        - z * x**2 / 2 * angle(y, z, x)
        - x * y * r / 3
    )
    inner = (slice(1, -1),) * 3
    x, y, z, r = x[inner], y[inner], z[inner], r[inner]
    far = r > 12  # there the differences lose their digits, and a cell is a dipole
    power = np.divide(1, r**5, out=np.zeros_like(r), where=far)
    waves = []
    for table, dipole in ((along, (r**2 - 3 * x**2) * power), (across, -3 * x * y * power)):
        for axis in range(3):
            table = -np.diff(table, 2, axis=axis)
        table = np.where(far, dipole, table) / (4 * np.pi)
        table = np.roll(table[:-1, :-1, :-1], -cells, axis=(0, 1, 2))
        table[cells] = table[:, cells] = table[:, :, cells] = 0
        waves.append(np.asarray(fft.fftn(table, workers=-1).real))
    xx, xy = waves
    tables = [xx, xx.transpose(1, 0, 2), xx.transpose(2, 1, 0)]
    tables += [xy, xy.transpose(0, 2, 1), xy.transpose(2, 1, 0)]
    return np.ascontiguousarray(np.stack(tables)[..., : cells + 1])


def _cube_field(middle: Array, low: float, high: float) -> Array:
    """Field that a cube makes at some points for each direction of its moment.

    The cube goes from ``low`` to ``high`` in the three axes, and its saturation is 1.
    """
    found = np.zeros((*(len(middle),) * 3, 3, 3))
    grid = np.meshgrid(middle, middle, middle, indexing="ij")
    for sign_x, end_x in ((1, high), (-1, low)):
        for sign_y, end_y in ((1, high), (-1, low)):
            for sign_z, end_z in ((1, high), (-1, low)):
                ends = [end_x - grid[0], end_y - grid[1], end_z - grid[2]]
                sign = sign_x * sign_y * sign_z / (4 * np.pi)
                r = np.sqrt(ends[0] ** 2 + ends[1] ** 2 + ends[2] ** 2)
                for i in range(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    found[..., i, i] -= sign * np.arctan2(
                        ends[j] * ends[k] * np.sign(ends[i]), np.abs(ends[i]) * r
                    )
                    other = sign * np.log(np.maximum(ends[k] + r, 1e-12))
                    found[..., i, j] += other
                    found[..., j, i] += other
    return found
