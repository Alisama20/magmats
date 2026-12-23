"""Magnetization of three metals and of a layer of CrI3 from their exchange constants.

The circles come from the simulation. The vertical lines are the measured Curie temperatures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import chromium_triiodide, cobalt, gadolinium, iron, simulate

IMAGES = Path(__file__).parent.parent / "docs" / "images"
CASES = [
    (cobalt(), 1388, 6, "#c98500"),
    (iron(), 1044, 7, "#2a78d6"),
    (gadolinium(), 293, 10, "#1baf7a"),
    (chromium_triiodide(), 45, 32, "#4a3aa7"),
]


def main():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), layout="constrained")
    for axis, (material, measured, size, colour) in zip(axes, CASES, strict=True):
        temperatures = measured * np.array([0.1, 0.3, 0.5, 0.65, 0.8, 0.88, 0.94, 1, 1.06, 1.2])
        run = simulate(material, temperatures, size=size, steps=1000, copies=2, seed=1)
        print(material.name, run.magnetization.round(3))
        axis.plot(temperatures, run.magnetization, "o-", color=colour, lw=1.5, ms=5)
        axis.axvline(measured, color="0.45", ls="--", lw=1)
        axis.text(measured, 1.02 * material.moment, f"{measured} K ", ha="right", color="0.35")
        axis.set(title=material.name, xlabel="temperature (K)", ylim=(0, 1.12 * material.moment))
        axis.set_xlim(0)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("moment of an atom (Bohr magnetons)")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "magnetization.png", dpi=100)


if __name__ == "__main__":
    main()
