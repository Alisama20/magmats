"""Compare permanent magnets with an exact law, with another simulation and with measurements.

Run ``python benchmarks/permanent.py``, or give the names of some parts.
"""

import sys
import time

import numpy as np

from magmats import Material, cubic, curie_temperature, neodymium_iron_boron, permanent_magnet

# K1, K2 and K3 in MJ/m3 of the simulation of Toga and others, from their figure 10.
SIMULATED = {
    150: (0.84, 7.88, -2.15),
    200: (2.99, 3.23, -0.74),
    250: (3.39, 1.41, -0.29),
    300: (3.20, 0.64, -0.12),
    350: (2.83, 0.29, -0.06),
    400: (2.43, 0.12, -0.03),
    500: (1.69, 0.01, 0.00),
    600: (1.07, -0.02, 0.00),
}
# Measurements of Durst and Kronmueller, from the same figure: kelvin and MJ/m3.
FIRST = [
    (107.7, -2.04), (132.7, 0.70), (147.3, 2.06), (169.8, 3.62), (199.7, 4.42), (219.5, 4.87),
    (247.0, 4.78), (270.0, 4.51), (288.1, 4.13), (325.4, 3.26), (372.7, 2.54), (421.2, 1.99),
    (443.3, 1.72), (472.7, 1.15), (522.0, 0.72), (552.1, 0.62), (569.7, 0.44),
]  # fmt: skip
SECOND = [
    (108.9, 19.0), (133.2, 15.81), (145.9, 10.84), (157.3, 9.96), (170.9, 6.58), (199.2, 3.50),
    (218.8, 2.76), (247.4, 2.03), (270.2, 1.69), (289.9, 0.91), (325.4, 0.50), (373.0, 0.57),
    (421.7, 0.33), (443.0, 0.15), (472.4, 0.18), (521.9, 0.14), (552.4, 0.01),
]  # fmt: skip
# Saturation in tesla of the crystals of Hirosawa and others, from figure 2 of Gong and others.
SATURATION = [
    (39, 1.863), (123, 1.823), (201, 1.747), (262, 1.664), (301, 1.600), (337, 1.540),
    (374, 1.457), (400, 1.388), (452, 1.260), (495, 1.122), (530, 0.958), (559, 0.759),
]  # fmt: skip


def law():
    """Exponent of the anisotropy against the magnetization, which is exactly 3 when it is cold."""
    material = Material("model", cubic(3), [10.0], 2.0, 0.1)
    found = permanent_magnet(material, [20, 40, 60, 80, 100], size=12, steps=4000, seed=1)
    order = found.moments[:, 0] / 2
    ratio = found.constants.sum(axis=1) / 0.1
    exponents = np.log(ratio) / np.log(order)
    print("magnetization", order.round(3), "anisotropy", ratio.round(3))
    print("exponent", exponents.round(3), "  exact when it is cold: 3")


def critical():
    """Critical temperature with the published constants."""
    material = neodymium_iron_boron()
    found = curie_temperature(material, steps=1000, copies=2, seed=1)
    print(f"mean field {material.mean_field:.1f} K   other calculation 1171 K")
    print(f"critical temperature {found.temperature:.0f} +- {found.error:.0f} K   other 870 K")


def published():
    """Constants of Toga and others, without a correction of the temperature."""
    found = permanent_magnet(
        neodymium_iron_boron(), list(SIMULATED), size=4, steps=2000, copies=2, seed=1
    )
    for kelvin, own, error in zip(SIMULATED, found.anisotropy, found.anisotropy_error, strict=True):
        print(
            f"{kelvin} K: K1 K2 K3 {own.round(2)} +- {error.round(2)}   other {SIMULATED[kelvin]}"
        )


def measured():
    """Real temperatures, with only the measured critical temperature."""
    temperatures = [100, 130, 150, 175, 200, 250, 293, 350, 373, 423, 473, 523, 550]
    found = permanent_magnet(
        neodymium_iron_boron(), temperatures, size=4, steps=1500, curie=585, metal=["Fe"], seed=1
    )
    for k, kelvin in enumerate(temperatures):
        own, error = found.anisotropy[k], found.anisotropy_error[k]
        known = [np.interp(kelvin, *np.transpose(some)) for some in (FIRST, SECOND, SATURATION)]
        print(
            f"{kelvin} K: K1 {own[0]:.2f} +- {error[0]:.2f} measured {known[0]:.2f}"
            f"   K2 {own[1]:.2f} +- {error[1]:.2f} measured {known[1]:.2f}   K3 {own[2]:.2f}"
            f"   saturation {found.saturation[k]:.3f} T measured {known[2]:.3f} T"
            f"   angle {found.easy_angle[k]:.1f}   field {found.anisotropy_field[k]:.2f} T"
            f"   product {found.energy_product[k]:.0f} kJ/m3",
            flush=True,
        )


PARTS = {"law": law, "critical": critical, "published": published, "measured": measured}

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        start = time.perf_counter()
        PARTS[name]()
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
