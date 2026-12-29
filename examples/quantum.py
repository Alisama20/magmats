"""Magnetization of EuO at its real temperature, and the spin waves of yttrium iron garnet.

The circles are the measurements with neutrons that Kolokolov, L'vov and Pomyalov show in Physical
Review B 111, 104433 (2025). The lines of EuO come from exchange constants, without parameters.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import (
    BOLTZMANN,
    Material,
    fcc,
    magnons,
    quantum_temperatures,
    simulate,
    yttrium_iron_garnet,
)

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MEASURED = [
    (6.0, 0.990), (12.0, 0.978), (18.0, 0.964), (24.0, 0.941), (30.0, 0.913), (36.0, 0.875),
    (42.1, 0.817), (47.7, 0.762), (54.6, 0.678), (59.8, 0.583), (64.1, 0.462), (67.6, 0.306),
]  # fmt: skip


def draw_oxide(axis):
    exchange = [BOLTZMANN * value * 3.5**2 for value in (1.25, 0.25)]
    material = Material("EuO", fcc(5.14), exchange, moment=7.0)
    temperatures = [0.5, 2, 5, 9, 14, 20, 26, 32, 38, 43, 47, 50, 52, 53.5, 55, 58]
    run = simulate(material, temperatures, size=12, steps=400, seed=1)
    real = quantum_temperatures(run)
    print("real temperature", real.round(1))
    axis.plot(run.temperatures * 4.5 / 3.5, run.order, "--", color="#c98500", lw=1.8)
    axis.plot(real, run.order, color="#2a78d6", lw=2.2)
    axis.plot(*np.transpose(MEASURED), "o", color="0.15", mfc="white", ms=6)
    axis.text(8, 0.78, "classical spins", color="0.25", ha="left")
    axis.text(38, 0.93, "quantum_temperatures", color="0.25", ha="left")
    axis.text(63, 0.17, "measured", color="0.25", ha="right")
    axis.annotate("", (66.8, 0.29), (63.3, 0.2), arrowprops={"arrowstyle": "-", "color": "0.5"})
    axis.set(xlabel="temperature (K)", ylabel="magnetization / largest one", title="EuO")
    axis.set(xlim=(0, 75), ylim=(0, 1.04))


def draw_garnet(axis):
    garnet = yttrium_iron_garnet()
    side = 12.376
    # From the point N to the centre of the zone and to the point H, in turns for each side.
    corners = np.array([[0.5, 0.5, 0], [0, 0, 0], [1, 0, 0]])
    steps = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    places = np.array([0, steps[0], steps.sum()])
    x = np.linspace(0, places[-1], 121)
    path = np.stack([np.interp(x, places, values) for values in corners.T], axis=1)
    waves = path @ np.array(garnet.crystal.vectors).T / side
    # The constants of this material have S (S + 1) inside. With S + 1 the energies have S.
    energies = magnons(garnet, waves, spin=3.5)
    print("highest wave", energies.max().round(1), "meV")
    axis.plot(x, energies, color="#1baf7a", lw=1.3)
    axis.plot(x, energies[:, 0], color="#4a3aa7", lw=2.4)
    axis.set(xlim=(0, places[-1]), ylim=(0, 95), ylabel="energy (meV)", title="Y₃Fe₅O₁₂")
    axis.set_xticks(places, ["N", "Γ", "H"])
    axis.axvline(places[1], color="0.8", lw=1, zorder=0)
    axis.set_xlabel("wave")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    draw_oxide(axes[0])
    draw_garnet(axes[1])
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "quantum.png", dpi=110)


if __name__ == "__main__":
    main()
