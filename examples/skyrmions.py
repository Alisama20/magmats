"""A layer of iron between palladium and iridium: a spiral, skyrmions, and only one skyrmion."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

from magmats import ground_state, palladium_iron_iridium

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SIZE = 35
WIDTH = 160  # of a picture, in angstrom


def draw(axis, state):
    """Draw the component z with colours and the others with arrows."""
    vectors = np.array(state.material.crystal.vectors)[:, :2] * SIZE
    copies = np.stack(np.meshgrid(*2 * [np.arange(-2, 5)]), axis=-1).reshape(-1, 1, 2) @ vectors
    places = (copies + state.places[:, :2]).reshape(-1, 2)
    spins = np.tile(state.spins, (len(copies), 1))
    fine = np.linspace(0, WIDTH, 480)
    nearest = KDTree(places).query(np.stack(np.meshgrid(fine, fine), axis=-1))[1]
    picture = axis.imshow(
        spins[nearest, 2], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
        extent=(0, WIDTH / 10, 0, WIDTH / 10),
    )  # fmt: skip
    coarse = np.linspace(4, WIDTH - 4, 24)
    grid = np.stack(np.meshgrid(coarse, coarse), axis=-1).reshape(-1, 2)
    near = np.unique(KDTree(places).query(grid)[1])
    axis.quiver(
        *places[near].T / 10, *spins[near, :2].T, pivot="mid", scale=26, width=0.005, color="k"
    )
    axis.set(xticks=[], yticks=[])
    return picture


def main():
    material = palladium_iron_iridium()
    spiral = ground_state(material, 0, size=SIZE, steps=3000, copies=8, seed=1)
    skyrmions = ground_state(material, 2.3, size=SIZE, steps=3000, copies=8, seed=1)

    # One round skyrmion in a layer that points up. At 3.5 T the layer without it has a bit less
    # energy, but the skyrmion stays there.
    x, y = (skyrmions.places - skyrmions.places.mean(axis=0))[:, :2].T
    radius = np.hypot(x, y)
    tilt = np.pi * np.clip(1 - radius / 35, 0, 1)
    side = np.sin(tilt) / np.maximum(radius, 1e-9)
    start = np.stack([-side * x, -side * y, np.cos(tilt)], axis=1)
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    one = ground_state(material, 3.5, size=SIZE, steps=0, copies=1, start=start)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for axis, state in zip(axes, (spiral, skyrmions, one), strict=True):
        picture = draw(axis, state)
        charge = round(state.charge) or 0
        axis.set_title(f"{state.field:g} T, topological charge {charge}")
    axes[0].set_xlabel(f"{WIDTH / 10:.0f} nm")
    bar = fig.colorbar(picture, ax=axes, shrink=0.9, ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["down", "in the layer", "up"])
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "skyrmions.png", dpi=100)


if __name__ == "__main__":
    main()
