"""Compare critical temperatures with exact ones, with other simulations and with measurements.

Run ``python benchmarks/curie.py``, or give the names of some rows. All of them take about ten
minutes with ten threads.
"""

import sys
import time
from pathlib import Path

import numpy as np

from magmats import (
    BOLTZMANN,
    Material,
    bcc,
    chromium_triiodide,
    cobalt,
    cubic,
    curie_temperature,
    film,
    honeycomb,
    iron,
    nickel,
    read_tb2j,
    square,
    yttrium_iron_garnet,
)

DATA = Path(__file__).parent.parent / "examples" / "data"


def model(crystal, exchange=1, ising=False):
    return Material("model", crystal, [exchange * BOLTZMANN], ising=ising)


def ferrite():
    """Return BiFeO3 with the exchange of Jeong et al. from the magnons, for a spin of 5/2."""
    square = 2.5 * 3.5  # of the length of a quantum spin
    return Material("BiFeO3", cubic(3.965), [-4.38 * square, -0.15 * square])


# Each row has a material, the known temperature and where it comes from.
ROWS = {
    # Exact.
    "ising square": (
        model(square(), ising=True),
        2 / np.log(1 + 2**0.5),
        "Onsager, Physical Review 65, 117 (1944)",
    ),
    "ising honeycomb": (
        model(honeycomb(), ising=True),
        2 / np.log(2 + 3**0.5),
        "Houtappel, Physica 16, 425 (1950)",
    ),
    # Other simulations with the same constants.
    "ising cubic": (
        model(cubic(), ising=True),
        1 / 0.221654626,
        "Ferrenberg, Xu and Landau, Physical Review E 97, 043301 (2018)",
    ),
    "ising 2 layers": (
        film(model(cubic(), ising=True), 2),
        3.2076,
        "Laosiritaworn, Poulter and Staunton, Physical Review B 70, 104413 (2004)",
    ),
    "ising 4 layers": (
        film(model(cubic(), ising=True), 4),
        3.8701,
        "Laosiritaworn, Poulter and Staunton, Physical Review B 70, 104413 (2004)",
    ),
    "vectors cubic": (
        model(cubic()),
        1 / 0.693035,
        "Chen, Ferrenberg and Landau, Physical Review B 48, 3249 (1993)",
    ),
    "vectors bcc": (
        model(bcc()),
        1 / 0.486798,
        "Chen, Ferrenberg and Landau, Physical Review B 48, 3249 (1993)",
    ),
    "opposite cubic": (
        model(cubic(), -1),
        1 / 0.693035,
        "the same as with parallel spins, because of a symmetry",
    ),
    "SrMnO3": (
        Material("SrMnO3", cubic(3.81), [2 * -7.70, 2 * -0.02, 2 * 0.11]),
        240,
        "He et al., Computer Physics Communications 264, 107938 (2021)",
    ),
    "garnet": (
        yttrium_iron_garnet(),
        520,
        "Barker and Bauer, Physical Review Letters 117, 217201 (2016)",
    ),
    # Measurements.
    "iron": (iron(), 1044, "Pajda et al., Physical Review B 64, 174402 (2001)"),
    "cobalt": (cobalt(), 1388, "Pajda et al., Physical Review B 64, 174402 (2001)"),
    "nickel": (nickel(), 624, "Pajda et al., Physical Review B 64, 174402 (2001)"),
    "CrI3": (chromium_triiodide(), 45, "Huang et al., Nature 546, 270 (2017)"),
    "BiFeO3": (ferrite(), 650, "Jeong et al., Physical Review Letters 108, 077202 (2012)"),
    "BiFeO3 file": (
        read_tb2j(DATA / "BiFeO3.out"),
        650,
        "Jeong et al., Physical Review Letters 108, 077202 (2012)",
    ),
}


def main(names):
    for name in names or ROWS:
        material, known, source = ROWS[name]
        start = time.perf_counter()
        found = curie_temperature(material, seed=1)
        print(
            f"{name:16s} {found.temperature:9.4f} +- {found.error:.4f}   known {known:9.4f}"
            f"   {100 * (found.temperature / known - 1):+.2f} %"
            f"   {time.perf_counter() - start:.0f} s   {source}",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
