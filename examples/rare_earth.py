"""Dysprosium in the magnet of a hot motor: what it protects and what it costs.

The first chart has the anisotropy field of neodymium magnets with dysprosium against the
temperature. The circles are measured crystals without dysprosium, of Susner and others,
arXiv:1508.07792, and of the review of Herbst. The second one has the field against the energy
product at 150 °C, when a part of the neodymium changes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import rare_earth_magnet

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SHADES = {0.0: "0.15", 0.1: "#8ab8ef", 0.2: "#2a78d6", 0.3: "#174a8a"}
COLORS = {"Tb": "#c98500", "Dy": "#2a78d6", "Ce": "#15946a"}
NAMES = {"Tb": "terbium", "Dy": "dysprosium", "Ce": "cerium"}
HOT = 423


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    kelvin = np.arange(280, 500, 5.0)
    for part, color in SHADES.items():
        field = rare_earth_magnet({"Nd": 1 - part, "Dy": part}, kelvin).anisotropy_field
        axes[0].plot(kelvin, field, color=color, lw=2.2)
        axes[0].text(276, field[0], f"{part:.0%} Dy", ha="right", va="center", color="0.25")
    axes[0].plot([295, 300, 400], [7.3, 8.1, 5.5], "o", color="0.15", mfc="white", ms=7, zorder=5)
    axes[0].annotate("measured, without Dy", (400, 5.5), (312, 4.2), color="0.25",
                     arrowprops={"arrowstyle": "-", "color": "0.6"})  # fmt: skip
    axes[0].axvline(HOT, color="0.8", lw=1, zorder=0)
    axes[0].text(HOT + 3, 9.7, "150 °C", color="0.35")
    axes[0].set(xlabel="temperature (K)", ylabel="anisotropy field (T)", xlim=(236, 500),
                ylim=(3, 10.4), title="Dysprosium protects a hot magnet")  # fmt: skip

    parts = np.linspace(0, 0.3, 7)
    for name, color in COLORS.items():
        found = [rare_earth_magnet({"Nd": 1 - x, name: x}, HOT) for x in parts]
        product = [one.energy_product[0] for one in found]
        field = [one.anisotropy_field[0] for one in found]
        print(NAMES[name], np.round(product), np.round(field, 2))
        axes[1].plot(product, field, "o-", color=color, lw=2.2, ms=5)
        side = 0.18 if field[-1] > field[0] else -0.32
        axes[1].text(product[-1] - 2, field[-1] + side, NAMES[name], color="0.25")
    axes[1].plot(product[0], field[0], "o", color="0.15", ms=8, zorder=5)
    axes[1].text(product[0] + 4, field[0] - 0.05, "Nd₂Fe₁₄B", color="0.15", va="center")
    axes[1].set(xlabel="largest energy product (kJ/m³)", ylabel="anisotropy field (T)",
                xlim=(255, 400), ylim=(3.6, 8.6), title="Its price at 150 °C")  # fmt: skip
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="0.93", lw=0.8)
        axis.set_axisbelow(True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "rare_earth.png", dpi=110)


if __name__ == "__main__":
    main()
