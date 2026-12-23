"""A hot layer of CrI3 gets cold at once, and magnetic domains appear and grow."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

from magmats import chromium_triiodide, simulate

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SIDE = 160


def main():
    material = chromium_triiodide()
    vectors = np.array(material.crystal.vectors)[:, :2]
    cells = np.stack(np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij"), axis=-1)
    atoms = np.array(material.crystal.positions)[:, :2]
    places = ((cells[:, :, None] + atoms) @ vectors).reshape(-1, 2)
    width, height = SIDE * vectors[0, 0], SIDE * vectors[1, 1]
    places[:, 0] %= width
    pixels = np.stack(np.meshgrid(np.linspace(0, width, 500), np.linspace(0, height, 433)), -1)
    nearest = KDTree(places).query(pixels)[1]

    spins = simulate(material, 1000, size=SIDE, steps=20, copies=1, clusters=0, seed=4).spins
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), layout="constrained")
    done = 0
    for axis, steps in zip(axes, (0, 8, 20, 60), strict=True):
        if steps > done:
            run = simulate(
                material, 15, size=SIDE, steps=steps - done, warm=0, copies=1, clusters=0,
                start=spins, seed=steps,
            )  # fmt: skip
            spins, done = run.spins, steps
        picture = axis.imshow(
            spins[0, nearest, 2], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
            extent=(0, width / 10, 0, height / 10),
        )  # fmt: skip
        axis.set(title=f"{steps} steps" if steps else "hot", xticks=[], yticks=[])
    axes[0].set_xlabel(f"{width / 10:.0f} nm")
    bar = fig.colorbar(picture, ax=axes, shrink=0.9, ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["down", "in the layer", "up"])
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "domains.png", dpi=100)


if __name__ == "__main__":
    main()
