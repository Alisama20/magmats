"""What the force between dipoles does: the order of EuS, and the stripes of a thin film.

The circles are the measurements with neutrons that Kolokolov, L'vov and Pomyalov show in Physical
Review B 111, 104433 (2025). The lines of EuS come from exchange constants, without parameters.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magmats import BOLTZMANN, Material, fcc, ground_state, quantum_temperatures, simulate, square

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MEASURED = [
    (2.34, 0.976), (4.08, 0.956), (5.94, 0.932), (7.64, 0.900), (9.38, 0.854), (11.30, 0.779),
    (12.76, 0.697), (14.08, 0.604), (14.91, 0.523), (15.78, 0.404), (16.19, 0.312),
]  # fmt: skip


def draw_sulfide(axis):
    exchange = [BOLTZMANN * value * 3.5**2 for value in (0.442, -0.2)]
    parts = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.8, 0.86, 0.91, 0.95, 0.98, 1.0])
    for dipoles, last, style, color in (
        (False, 11.9, "--", "#c98500"),
        (True, 12.9, "-", "#2a78d6"),
    ):
        material = Material("EuS", fcc(5.97), exchange, moment=7.0, dipoles=dipoles)
        run = simulate(material, last * parts, size=7, steps=300, seed=1)
        real = quantum_temperatures(run)
        print("with dipoles" if dipoles else "without", real.round(1), run.order.round(2))
        axis.plot(real, run.order, style, color=color, lw=2.2)
    axis.plot(*np.transpose(MEASURED), "o", color="0.15", mfc="white", ms=6)
    axis.text(12.6, 0.77, "with dipoles", color="0.25", ha="left")
    axis.text(8.6, 0.68, "without dipoles", color="0.25", ha="right")
    axis.text(13.4, 0.2, "measured", color="0.25", ha="right")
    axis.annotate("", (15.9, 0.3), (13.6, 0.22), arrowprops={"arrowstyle": "-", "color": "0.5"})
    axis.set(xlabel="temperature (K)", ylabel="magnetization / largest one", title="EuS")
    axis.set(xlim=(0, 18), ylim=(0, 1.04))


def draw_film(axis):
    side, moment, atoms = 3.0, 3.0, 96
    # The exchange is three times the force between the dipoles of two neighbours.
    exchange = 3 * 0.62297 * BOLTZMANN * moment**2 / side**3
    film = Material("film", square(side), [exchange], moment, ising=True, dipoles=True)
    found = ground_state(film, size=atoms, steps=60, copies=1, seed=3)
    picture = found.spins[:, 2].reshape(atoms, atoms)
    axis.imshow(picture, cmap="RdBu_r", vmin=-1.3, vmax=1.3, interpolation="nearest")
    axis.set(title="Thin film that got cold fast", xticks=[], yticks=[])
    axis.set_xlabel(f"{atoms * side / 10:.0f} nm")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained", width_ratios=(1.35, 1))
    draw_sulfide(axes[0])
    draw_film(axes[1])
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "dipoles.png", dpi=110)


if __name__ == "__main__":
    main()
