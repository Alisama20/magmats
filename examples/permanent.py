"""A neodymium magnet against the temperature: its field and the anisotropy that protects it.

The circles are measurements. The magnetization is from the crystals of Hirosawa and others, and
the anisotropy from Durst and Kronmueller, as in the figures of arXiv:1902.05636 and
arXiv:1606.00333. The lines come from first principles and the measured critical temperature.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import neodymium_iron_boron, permanent_magnet

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SATURATION = [
    (39, 1.863), (123, 1.823), (201, 1.747), (262, 1.664), (301, 1.600), (337, 1.540),
    (374, 1.457), (400, 1.388), (452, 1.260), (495, 1.122), (530, 0.958), (559, 0.759),
]  # fmt: skip
ANISOTROPY = [
    (107.7, -2.04), (132.7, 0.70), (147.3, 2.06), (169.8, 3.62), (199.7, 4.42), (219.5, 4.87),
    (247.0, 4.78), (270.0, 4.51), (288.1, 4.13), (325.4, 3.26), (372.7, 2.54), (421.2, 1.99),
    (472.7, 1.15), (522.0, 0.72), (569.7, 0.44),
]  # fmt: skip
BLUE, ORANGE = "#2a78d6", "#c98500"


def main():
    temperatures = np.array([100, 120, 140, 160, 180, 210, 250, 300, 350, 400, 450, 500, 550])
    found = permanent_magnet(
        neodymium_iron_boron(),
        temperatures,
        size=4,
        steps=1000,
        curie=585,
        metal=["Fe"],
        seed=1,
    )
    print("saturation (T)", found.saturation.round(2))
    print("K1 (MJ/m3)", found.anisotropy[:, 0].round(2))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    lines = (
        (axes[0], found.saturation, None, SATURATION, BLUE),
        (axes[1], found.anisotropy[:, 0], found.anisotropy_error[:, 0], ANISOTROPY, ORANGE),
    )
    for axis, values, errors, measured, color in lines:
        axis.axvspan(373, 473, color="0.93", lw=0)
        axis.errorbar(temperatures, values, errors, color=color, lw=2.2, capsize=0)
        axis.plot(*np.transpose(measured), "o", color="0.15", mfc="white", ms=6)
        axis.set(xlabel="temperature (K)", xlim=(80, 600))
    axes[0].set(ylabel="saturation (T)", title="Field of the magnet", ylim=(0, 2))
    axes[1].set(ylabel="K₁ (MJ/m³)", title="Anisotropy", ylim=(-4, 6))
    axes[1].axhline(0, color="0.6", lw=0.8)
    axes[0].text(250, 1.78, "measured", color="0.25")
    axes[0].text(110, 1.55, "magmats", color=BLUE)
    axes[0].text(423, 0.1, "100 to\n200 °C", color="0.35", ha="center")
    axes[1].text(275, 4.75, "measured", color="0.25")
    axes[1].text(210, 2.3, "magmats", color=ORANGE)
    axes[1].text(150, -2.6, "the magnetization leans\nfrom the axis", color="0.35")
    axes[1].text(423, -3.6, "100 to\n200 °C", color="0.35", ha="center")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "permanent.png", dpi=110)


if __name__ == "__main__":
    main()
