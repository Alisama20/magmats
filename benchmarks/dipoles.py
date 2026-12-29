"""Compare the force between dipoles with other simulations and with measurements.

Run ``python benchmarks/dipoles.py``, or give the names of some parts.
"""

import sys
import time
from dataclasses import replace

import numpy as np
from quantum import EUROPIUM, europium

from magmats import (
    BOLTZMANN,
    Crystal,
    Material,
    curie_temperature,
    ground_state,
    quantum_temperatures,
    simulate,
    square,
)
from magmats.dipoles import DIPOLE


def holmium_fluoride(exchange):
    """LiHoF4 as the Ising model of Biltmo and Henelius, with the exchange in kelvin."""
    side = 5.175
    crystal = Crystal(
        ((side, 0, 0), (0, side, 0), (0, 0, 10.75)),
        ((0, 0, 0.5), (0, 0.5, 0.75), (0.5, 0.5, 0), (0.5, 0, 0.25)),
    )
    moment = np.sqrt(0.214 * BOLTZMANN * side**3 / DIPOLE)  # 0.214 K between two at this side
    return Material("LiHoF4", crystal, [-exchange * BOLTZMANN], moment, ising=True, dipoles=True)


def holmium():
    """Critical temperature of a magnet that is made by its dipoles."""
    for exchange, known in ((0.0, "1.91"), (0.12, "1.53")):
        material = holmium_fluoride(exchange)
        found = curie_temperature(material, size=(5, 5, 3), steps=1500, seed=1)
        print(
            f"LiHoF4, exchange {exchange} K: {found.temperature:.3f} +- {found.error:.3f} K"
            f"   other simulation {known} K   mean field {material.mean_field:.2f} K",
            flush=True,
        )


def film(ratio):
    """Ising spins in a square layer. The exchange has the unit of the dipoles of two neighbours."""
    return Material("film", square(), [ratio * DIPOLE], 1.0, ising=True, dipoles=True)


def stripes():
    """Order of a layer where the dipoles are against the exchange."""
    for ratio in (0.38, 0.47, 1.0, 1.5):
        found = ground_state(film(ratio), size=24, steps=1500, copies=4, seed=1)
        spins = found.spins[:, 2].reshape(24, 24)
        walls = [np.mean(spins != np.roll(spins, 1, axis)) for axis in (0, 1)]
        name = "a chessboard" if min(walls) > 0.9 else f"stripes of {1 / max(walls):.0f} atoms"
        print(f"film, exchange {ratio}: {name}, energy {found.energy / DIPOLE:.4f}")
    # The energies of both patterns with whole blocks, where the exchange changes one for another.
    rows, columns = np.indices((4, 4)).reshape(2, -1)
    energies = []
    for pattern in ((-1) ** (rows + columns), (-1) ** rows):
        spins = pattern[:, None] * np.array([0.0, 0.0, 1.0])
        energies.append(ground_state(film(0), size=4, steps=0, start=spins).energy / DIPOLE)
    print(f"film: the stripes begin at {(energies[1] - energies[0]) / 2:.4f}   known 0.425")


def critical(name):
    """Critical temperature of EuO or EuS with dipoles."""
    material = replace(europium(name), dipoles=True)
    found = curie_temperature(material, size=4, steps=1000, seed=1, spin=3.5)
    print(
        f"{name} with dipoles: {found.temperature:.2f} +- {found.error:.2f} K, and without the"
        f" quantum change {found.classical:.2f} K",
        flush=True,
    )
    return found.classical / (1 + 1 / 3.5)


def europiums():
    """Critical temperature and magnetization of EuO and EuS with and without dipoles."""
    grid = np.array([0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.86])
    grid = np.append(grid, [0.91, 0.95, 0.98, 1.0])
    for name, points in EUROPIUM.items():
        x, measured = np.array(points).T
        material = replace(europium(name), dipoles=True)
        run = simulate(material, critical(name) * grid, size=7, steps=300, seed=1)
        found = np.interp(x, quantum_temperatures(run), run.order)
        print(f"{name}:  temperature, measured, with dipoles")
        for row in zip(x, measured, found, strict=True):
            print("   {:6.2f}  {:.3f}  {:.3f}".format(*row))
        gap = np.abs(found - measured)
        print(f"   mean difference {gap.mean():.3f}, largest {gap.max():.3f}", flush=True)


PARTS = {f.__name__: f for f in (stripes, holmium, europiums)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        start = time.perf_counter()
        PARTS[name]()
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
