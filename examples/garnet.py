"""Magnetization of yttrium iron garnet, a ferrimagnet of microwave devices.

The iron atoms of the two kinds have opposite moments, and the magnet has the difference.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import simulate, yttrium_iron_garnet

IMAGES = Path(__file__).parent.parent / "docs" / "images"


def main():
    material = yttrium_iron_garnet()
    temperatures = np.array([5, 80, 160, 240, 320, 380, 430, 470, 500, 520, 545, 590, 650])
    run = simulate(material, temperatures, size=5, steps=1000, copies=2, seed=1)
    lines = [
        ("3 atoms inside tetrahedra", 12 * run.sublattices["d"] / 4, "#2a78d6"),
        ("2 atoms inside octahedra", 8 * run.sublattices["a"] / 4, "#c98500"),
        ("whole crystal", 20 * run.magnetization / 4, "0.2"),
    ]
    fig, axis = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for (label, values, colour), height in zip(lines, (1.2, -1.6, 1.0), strict=True):
        axis.plot(temperatures, values, "o-", color=colour, ms=4, lw=1.5)
        axis.text(12, values[0] + height, label, color=colour)
    axis.axhline(0, color="0.75", lw=0.8)
    axis.set(
        title=material.name,
        xlabel="temperature (K)",
        ylabel="moment of Y$_3$Fe$_5$O$_{12}$\n(Bohr magnetons)",
        xlim=(0, 660),
        ylim=(-13, 18),
    )
    axis.spines[["top", "right"]].set_visible(False)
    print("moment of a unit Y3Fe5O12:", (20 * run.magnetization / 4).round(2))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "garnet.png", dpi=110)


if __name__ == "__main__":
    main()
