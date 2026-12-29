"""Compare spirals and skyrmions with other simulations and with measurements.

Run ``python benchmarks/spirals.py``, or give the names of some parts. All of them take about five
minutes with ten threads.
"""

import sys
import time
from pathlib import Path

import numpy as np

from magmats import (
    BOLTZMANN,
    MAGNETON,
    Bond,
    Crystal,
    Material,
    curie_temperature,
    ground_state,
    palladium_iron_iridium,
    read_tb2j,
    simulate,
)

DATA = Path(__file__).parent.parent / "examples" / "data"


def triangles():
    """Neel temperature of layers of triangles with opposite spins, one on top of the other."""
    crystal = Crystal(((1, 0, 0), (-0.5, 0.75**0.5, 0), (0, 0, 1.2)))
    exchange = {("", "", 1.0): -BOLTZMANN, ("", "", 1.2): -BOLTZMANN}
    found = curie_temperature(Material("triangles", crystal, exchange), size=(9, 9, 10), seed=1)
    print(f"stacked triangles: {found.temperature:.4f} +- {found.error:.4f}   known 0.957")


def langasite():
    """Pitch and Neel temperature of Ba3NbFe3Si2O14, whose iron atoms make triangles.

    The constants are from neutrons, for spins of 5/2. The ones between two layers go to the next
    atom of the triangle, to the same one and to the previous one.
    """
    side, height, x = 8.539, 5.24, 0.2496
    crystal = Crystal(
        ((side, 0, 0), (-side / 2, side * 0.75**0.5, 0), (0, 0, height)),
        ((x, 0, 0.5), (0, x, 0.5), (-x, -x, 0.5)),
        ("Fe",) * 3,
    )
    inside, between, previous, same, following = (
        2.5**2 * value for value in (-0.85, -0.24, -0.053, -0.017, -0.24)
    )
    bonds = [Bond(0, 1, (0, 0, 0), inside), Bond(0, 2, (0, 0, 0), inside)]
    bonds.append(Bond(1, 2, (0, 0, 0), inside))
    for start, end, cell in (
        (0, 1, (0, -1, 0)), (0, 1, (1, 0, 0)), (0, 2, (1, 0, 0)), (0, 2, (1, 1, 0)),
        (1, 2, (0, 1, 0)), (1, 2, (1, 1, 0)),
    ):  # fmt: skip
        bonds.append(Bond(start, end, cell, between))
    for atom in range(3):
        bonds.append(Bond(atom, (atom + 1) % 3, (0, 0, 1), following))
        bonds.append(Bond(atom, atom, (0, 0, 1), same))
        bonds.append(Bond(atom, (atom + 2) % 3, (0, 0, 1), previous))
    material = Material("langasite", crystal, bonds, moment=5)
    pitch = material.order.period / height
    print(f"langasite: a turn in {pitch:.3f} cells   measured 7")
    # The eigenvalues of this wave are the patterns whose triangles turn in one way or the other.
    values = np.linalg.eigvalsh(material._exchange_of_waves(np.array([[0, 0, 1 / 7]]))[0])
    first, second = 1.4 * values[:-3:-1] / (3 * BOLTZMANN)
    print(f"           mean field with S(S + 1) {first:.1f} K, and {second:.1f} K if the triangles")
    print("           turn the other way   other calculation 41 K")
    found = curie_temperature(material, size=(6, 6, 7), steps=2000, seed=1)
    kelvin, error = found.temperature, found.error
    print(f"langasite: {kelvin:.2f} +- {error:.2f} K   with S(S + 1) {1.4 * kelvin:.1f} K")
    print("           other simulation 15 K, and with S(S + 1) 21 K   measured 27 K")


def ferrite():
    """Length of the spiral of BiFeO3 with the constants of TB2J."""
    order = read_tb2j(DATA / "BiFeO3.out", dmi=True).order
    print(f"BiFeO3: {order.name} with a turn in {order.period / 10:.0f} nm   measured 62 nm")
    print(f"        wave {np.round(np.array(order.waves[0]) - np.round(order.waves[0]), 5)}")


def stripes(material, turn):
    """Block with a spiral of a number of rows, and the spins to begin with."""
    first, second, _ = material.crystal._frame()
    crystal = Crystal((tuple(first), tuple(second - first)))
    along = np.cross(second - first, [0, 0, 1])
    along /= np.linalg.norm(along)
    angle = 2 * np.pi * np.repeat(np.arange(turn), 9) / turn
    spins = np.outer(np.cos(angle), [0, 0, 1.0])
    starts = [spins + side * np.outer(np.sin(angle), along) for side in (1, -1)]
    layer = Material("stripes", crystal, material.exchange, 3.0, 0.7, dmi=material.dmi)
    return layer, (turn, 9), np.stack(starts)


def lattice(material, size):
    """Block with three skyrmions, and the spins to begin with, from three waves."""
    cells = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1)
    reciprocal = np.linalg.inv(material.crystal._frame()).T[:2]
    starts = []
    for side in (1, -1):
        spins = np.tile([0.0, 0.0, 0.6], (size**2, 1))
        for wave in ((1, 1), (1, -2), (-2, 1)):
            along = np.array(wave) @ reciprocal
            along /= np.linalg.norm(along)
            angle = 2 * np.pi * cells.reshape(-1, 2) @ np.array(wave) / size
            spins += 0.7 * (side * np.outer(np.sin(angle), along))
            spins[:, 2] -= 0.7 * np.cos(angle)
        starts.append(spins / np.linalg.norm(spins, axis=1, keepdims=True))
    return material, size, np.stack(starts)


def least(blocks, field):
    """Energy of the best block at a field."""
    found = []
    for material, size, starts in blocks:
        state = ground_state(material, field, size=size, steps=0, copies=2, start=starts)
        found.append(state.energy)
    return min(found)


def skyrmions():
    """Fields and temperature of a layer of iron with skyrmions."""
    material = palladium_iron_iridium()
    print(f"Pd/Fe/Ir: a turn in {material.order.period / 10:.2f} nm   known 4.5 nm")
    rows = [stripes(material, turn) for turn in (34, 36, 38)]
    points = [lattice(material, size) for size in (36, 39, 42)]
    exchange = sum(bond.exchange for bond in material.bonds) + material.anisotropy
    for fields, name, known in (
        ((1.5, 2.0), "from the spiral to the skyrmions", 1.6),
        ((2.5, 3.0), "from the skyrmions to the ferromagnet", 2.6),
    ):
        gaps = []
        for field in fields:
            other = -exchange - field * material.moment * MAGNETON
            if name.startswith("from the spiral"):
                other = least(rows, field)
            gaps.append(least(points, field) - other)
        crossing = fields[0] - gaps[0] * (fields[1] - fields[0]) / (gaps[1] - gaps[0])
        print(f"          {crossing:.2f} T {name}   known {known} T")

    kelvin = np.arange(160, 271, 10.0)
    run = simulate(material, kelvin, size=35, steps=6000, copies=8, seed=1)
    noise = np.random.default_rng(1).standard_normal((400, len(kelvin)))
    tops = []
    for values in run.heat_capacity + noise * run.heat_capacity_error:
        curve, slope, _ = np.polyfit(kelvin - 215, values, 2)
        tops.append(215 - slope / (2 * curve))
    print(f"          {np.median(tops):.0f} +- {np.std(tops):.0f} K, maximum of the heat capacity")
    print("          known 214 K")


PARTS = {part.__name__: part for part in (triangles, langasite, ferrite, skyrmions)}


def main(names):
    for name in names or PARTS:
        start = time.perf_counter()
        PARTS[name]()
        print(f"          {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
