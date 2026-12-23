"""Compare Curie temperatures with exact ones, with other simulations and with measurements.

Run ``python benchmarks/curie.py``, or give the names of some rows. It takes a few minutes.
"""

import sys
import time

import numpy as np

from magmats import (
    BOLTZMANN,
    Material,
    bcc,
    chromium_triiodide,
    cobalt,
    cubic,
    curie_temperature,
    honeycomb,
    iron,
    nickel,
    square,
)


def model(crystal, ising=False):
    return Material("model", crystal, [BOLTZMANN], ising=ising)


ROWS = {
    # Onsager (1944) and Houtappel (1950), exact.
    "ising square": (model(square(), True), 2 / np.log(1 + 2**0.5)),
    "ising honeycomb": (model(honeycomb(), True), 2 / np.log(2 + 3**0.5)),
    # Ferrenberg, Xu and Landau, Physical Review E 97, 043301 (2018).
    "ising cubic": (model(cubic(), True), 1 / 0.221654626),
    # Chen, Ferrenberg and Landau, Physical Review B 48, 3249 (1993).
    "vectors cubic": (model(cubic()), 1 / 0.693035),
    "vectors bcc": (model(bcc()), 1 / 0.486798),
    # Measurements in table II of Pajda et al. (2001), and in the paper of Torelli and Olsen.
    "iron": (iron(), 1044),
    "cobalt": (cobalt(), 1388),
    "nickel": (nickel(), 624),
    "CrI3": (chromium_triiodide(), 45),
}


def main(names):
    for name in names or ROWS:
        material, known = ROWS[name]
        start = time.perf_counter()
        found = curie_temperature(material, seed=1)
        print(
            f"{name:16s} {found.temperature:9.4f} +- {found.error:.4f}   known {known:9.4f}"
            f"   {100 * (found.temperature / known - 1):+.2f} %"
            f"   {time.perf_counter() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
