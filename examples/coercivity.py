"""Why a real magnet resists five times less than its anisotropy field, and how much it does hot.

The magnet is sintered Nd15Fe77B8, with grains of 5 micrometres. The bars are at 20 °C, and each one
adds one cause. The circles of the second chart are the measurements of Sagawa and others, *Journal
of Applied Physics* 61, 3559 (1987), from figure 2 of arXiv:1903.11922. The constants of the
crystal are measured ones, and the only number chosen for the magnet is its damaged skin of 0.5 nm.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import HardMagnet, coercive_field

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, GRAY = "#2a78d6", "#9aa3ad"
KELVIN = [293, 333, 373, 412, 433, 453]
MEASURED = [1.25, 0.80, 0.50, 0.33, 0.25, 0.18]


def main():
    magnet = HardMagnet(
        KELVIN,
        saturation=[1.61, 1.55, 1.46, 1.36, 1.31, 1.26],
        anisotropy=[
            [4.01, 0.86], [3.14, 0.51], [2.54, 0.57], [2.09, 0.36], [1.85, 0.23], [1.53, 0.16],
        ],
        stiffness=[7.8, 7.2, 6.4, 5.5, 5.1, 4.8],
    )  # fmt: skip
    perfect = coercive_field(magnet)
    alone = coercive_field(magnet, skin=0.5)
    real = coercive_field(magnet, skin=0.5, neighbors=0.5)
    causes = {
        "anisotropy field": magnet.anisotropy_field[0],
        "+ own field, tilt of 10°": perfect.static[0],
        "+ damaged skin of 0.5 nm": alone.static[0],
        "+ heat": alone.field[0],
        "+ grains around": real.field[0],
        "measured": MEASURED[0],
    }
    print(", ".join(f"{name} {value:.2f} T" for name, value in causes.items()))
    print("hot", dict(zip(KELVIN, np.round(real.field, 2), strict=True)))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), layout="constrained")
    names = list(causes)
    colors = [BLUE] * (len(names) - 1) + [GRAY]
    axes[0].barh(names, list(causes.values()), color=colors, height=0.62)
    axes[0].invert_yaxis()
    for row, value in enumerate(causes.values()):
        axes[0].text(value + 0.1, row, f"{value:.1f} T", va="center", color="0.25")
    axes[0].set(xlabel="opposite field that it resists (T)", xlim=(0, 7.2),
                title="Where the anisotropy field goes")  # fmt: skip
    axes[0].tick_params(axis="y", length=0)

    celsius = np.array(KELVIN) - 273
    axes[1].plot(celsius, real.field, color=BLUE, lw=2.2)
    axes[1].plot(celsius, MEASURED, "o", color="0.15", mfc="white", ms=7)
    axes[1].text(48, 0.98, "calculated", color=BLUE)
    axes[1].annotate("measured", (100, 0.50), (38, 0.36), color="0.25",
                     arrowprops={"arrowstyle": "-", "color": "0.6"})  # fmt: skip
    axes[1].set(xlabel="temperature (°C)", ylabel="coercive field (T)", ylim=(0, 1.4),
                title="The same magnet when it is hot")  # fmt: skip
    for axis, along in zip(axes, ("x", "both"), strict=True):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="0.93", lw=0.8, axis=along)
        axis.set_axisbelow(True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "coercivity.png", dpi=110)


if __name__ == "__main__":
    main()
