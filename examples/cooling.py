"""Magnetic cooling of gadolinium, the material of most magnetic refrigerators.

The program only knows its Curie temperature, its moment and its crystal.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import cooling, gadolinium

IMAGES = Path(__file__).parent.parent / "docs" / "images"
COLOURS = {1: "#a9cbf0", 2: "#2a78d6", 5: "#154a8a"}


def main():
    temperatures = np.array([225, 245, 262, 276, 286, 294, 302, 312, 325, 342, 365])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for field, colour in COLOURS.items():
        found = cooling(gadolinium(), temperatures, field, size=13, steps=600, seed=field)
        print(
            f"{field} T: entropy {found.entropy.min():.1f} J/(kg K), rise {found.rise.max():.1f} K"
        )
        axes[0].errorbar(
            temperatures, -found.entropy, found.error, fmt="o-", ms=4, color=colour, lw=1.5
        )
        axes[1].plot(temperatures, found.rise, "o-", ms=4, color=colour, lw=1.5)
        for axis, values in zip(axes, (-found.entropy, found.rise), strict=True):
            top = int(np.argmax(values))
            axis.annotate(
                f"{field} T", (temperatures[top], values[top]), (0, 7), textcoords="offset points",
                ha="center", color=colour,
            )  # fmt: skip
    axes[0].set(title="Heat that the spins release", ylabel="change of entropy, J/(kg K)")
    axes[1].set(title="Rise of the temperature", ylabel="kelvin")
    for axis in axes:
        axis.set_xlabel("temperature (K)")
        axis.set_ylim(0, 1.15 * axis.dataLim.y1)
        axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "cooling.png", dpi=100)


if __name__ == "__main__":
    main()
