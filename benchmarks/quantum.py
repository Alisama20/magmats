"""Compare the quantum critical temperatures, the spin waves and the real temperatures.

Run ``python benchmarks/quantum.py``, or give the names of some parts. All of them take about
fifteen minutes with fifteen threads.
"""

import sys
import time

import numpy as np

from magmats import (
    BOLTZMANN,
    Crystal,
    Material,
    bcc,
    cobalt,
    cubic,
    curie_temperature,
    fcc,
    gadolinium,
    iron,
    magnons,
    nickel,
    quantum_temperatures,
    simulate,
    yttrium_iron_garnet,
)

# Critical temperatures in units of J S (S + 1), for ferromagnets and antiferromagnets with spins of
# 1/2, 1 and 3/2. They are series from table 6 of Oitmaa and Zheng. The ones of diamond are quantum
# Monte Carlo from Barwolf and others, and they are only for spins of 1/2.
KNOWN = {
    ("simple cubic", 1): (1.119, 1.2994, 1.37),
    ("simple cubic", -1): (1.259, 1.3676, 1.404),
    ("body-centred cubic", 1): (1.6803, 1.894, 1.97),
    ("body-centred cubic", -1): (1.8350, 1.967, 2.009),
    ("diamond", 1): (0.44447 / 0.75,),
    ("diamond", -1): (0.52782 / 0.75,),
}

# Magnetization of EuO and EuS from neutrons, read from figure 2 of Kolokolov, L'vov and Pomyalov.
EUROPIUM = {
    "EuO": [
        (6.0, 0.990), (12.0, 0.978), (18.0, 0.964), (24.0, 0.941), (30.0, 0.913), (36.0, 0.875),
        (42.1, 0.817), (47.7, 0.762), (54.6, 0.678), (59.8, 0.583), (64.1, 0.462), (67.6, 0.306),
    ],
    "EuS": [
        (2.34, 0.976), (4.08, 0.956), (5.94, 0.932), (7.64, 0.900), (9.38, 0.854), (11.30, 0.779),
        (12.76, 0.697), (14.08, 0.604), (14.91, 0.523), (15.78, 0.404), (16.19, 0.312),
    ],
}  # fmt: skip


def europium(name):
    """EuO or EuS, with spins of 7/2 and the constants of El Mendili and Zhitomirsky."""
    side, exchange = {"EuO": (5.14, (1.25, 0.25)), "EuS": (5.97, (0.442, -0.2))}[name]
    return Material(name, fcc(side), [BOLTZMANN * value * 3.5**2 for value in exchange], 7.0)


def manganese_fluoride():
    """MnF2, with spins of 5/2 and constants from neutrons."""
    crystal = Crystal(
        ((4.873, 0, 0), (0, 4.873, 0), (0, 0, 3.31)), ((0, 0, 0), (0.5, 0.5, 0.5)), ("Mn", "Mn")
    )
    exchange = [2.5**2 * value for value in (0.0677, -0.3022, 0.0044)]
    single = 0.0189 * 2.5 / 2  # the gap of the waves gives (2 S - 1) D
    return Material("MnF2", crystal, exchange, 5.0, single * 2.5**2)


def oxide(name):
    """MnO or NiO, with the constants of table II of Pavizhakumari and Olsen."""
    side, spin, exchange = {
        "MnO": (4.445, 2.5, (-0.8617, -0.9479)),
        "NiO": (4.17, 1.0, (1.37, -19.01)),
    }[name]
    return Material(name, fcc(side), [spin**2 * value for value in exchange], 2 * spin)


def diamond():
    """Crystal of diamond, where each atom has four neighbours."""
    return Crystal(((0, 2, 2), (2, 0, 2), (2, 2, 0)), ((0, 0, 0), (0.25, 0.25, 0.25)))


def models():
    """Critical temperature of quantum spins against series and quantum Monte Carlo.

    With one exchange the change is a number over S (S + 1), so a simulation gives all the spins.
    """
    crystals = {"simple cubic": cubic(), "body-centred cubic": bcc(), "diamond": diamond()}
    for (name, sign), known in KNOWN.items():
        material = Material(name, crystals[name], [sign * BOLTZMANN], 1.0)
        found = curie_temperature(material, spin=0.5, seed=1)
        classical = found.classical / 3
        number = 0.75 * (found.classical / found.temperature - 1)
        noise = 0.75 * found.error / found.temperature
        print(f"{name}, exchange {sign:+d}: classical {classical:.4f}, change {number:.3f}")
        for spin, value in zip((0.5, 1.0, 1.5), known, strict=False):
            square = spin * (spin + 1)
            result = classical / (1 + number / square)
            print(
                f"   spin {spin}: {result:.4f} +- {result * noise / square:.4f}   known {value:.4f}"
                f"   difference {100 * (result / value - 1):+.1f} %",
                flush=True,
            )


def temperatures():
    """Critical temperature of insulators with constants from neutrons."""
    for material, other, measured in (
        (europium("EuO"), "70", "69"),
        (europium("EuS"), "15.3", "16.2"),
        (manganese_fluoride(), "69", "67.7"),
        (oxide("MnO"), "114", "120"),
        (oxide("NiO"), "620", "525"),
    ):
        found = curie_temperature(material, steps=1500, seed=1, spin=material.moment / 2)
        print(
            f"{material.name}: {found.temperature:.2f} +- {found.error:.2f} K, and without the"
            f" quantum change {found.classical:.2f} K   other simulation {other} K   measured"
            f" {measured} K",
            flush=True,
        )


def curve(material, critical, size, points, scale=1.0, steps=600):
    """Order of a material against the real temperature, and the largest differences."""
    x, measured = np.array(points).T
    grid = np.array([0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.86])
    grid = np.append(grid, [0.91, 0.95, 0.98, 1.0])
    run = simulate(material, critical * grid, size=size, steps=steps, seed=1)
    ratio = 1 + 2 / material.moment
    quantum = np.interp(x, quantum_temperatures(run) * scale, run.order)
    classical = np.interp(x, run.temperatures * ratio * scale, run.order)
    print(f"{material.name}:  temperature, measured, quantum, classical")
    for row in zip(x, measured, quantum, classical, strict=True):
        print("   {:6.2f}  {:.3f}  {:.3f}  {:.3f}".format(*row))
    for name, values in (("quantum", quantum), ("classical", classical)):
        gap = np.abs(values - measured)
        print(f"   {name}: mean difference {gap.mean():.3f}, largest {gap.max():.3f}")


def europiums():
    """Magnetization of EuO and EuS in kelvin, without parameters."""
    curve(europium("EuO"), 54.6, 12, EUROPIUM["EuO"])
    curve(europium("EuS"), 11.89, 12, EUROPIUM["EuS"])


def metals():
    """Magnetization of metals against the temperature divided by the critical one.

    The measured curves are the fits of Evans, Atxitia and Chantrell, with an error below 3 %.
    """
    x = np.arange(0.1, 0.95, 0.1)
    for material, critical, power, size in (
        (gadolinium(), 293, 1.278, 16),
        (iron(), 1048.7, 2.876, 12),
        (cobalt(), 1388.7, 2.369, 10),
        (nickel(), 331.7, 2.322, 10),
    ):
        points = np.stack([x, (1 - x**power) ** 0.34], axis=1)
        scale = 1 / (critical * (1 + 2 / material.moment))
        curve(material, critical, size, points, scale, steps=300)


def stiffness(material, spin=None):
    """Energy of the long waves divided by the square of the wave, in meV angstrom^2."""
    wave = np.array([0.03, 0.0, 0.0])
    turns = np.array(material.crystal.vectors) @ wave / (2 * np.pi)
    return magnons(material, turns, spin)[0, 0] / 0.03**2


def waves():
    """Energies of the spin waves."""
    # The constants of the garnet have S (S + 1) inside. With this length the energies have S.
    garnet = yttrium_iron_garnet()
    top = magnons(garnet, np.random.default_rng(1).random((300, 3)), spin=3.5).max()
    print(f"garnet: highest wave {top:.1f} meV   other calculation about 90 meV")
    print(f"garnet: stiffness {stiffness(garnet, 3.5):.0f} meV A^2   measured 533 and 580(60)")
    for material, other in ((iron(), "250(7)"), (cobalt(), "663(6)"), (nickel(), "756(29)")):
        value = stiffness(material)
        print(f"{material.name}: stiffness {value:.0f} meV A^2   other calculation {other}")


PARTS = {f.__name__: f for f in (models, temperatures, europiums, metals, waves)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        start = time.perf_counter()
        PARTS[name]()
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
