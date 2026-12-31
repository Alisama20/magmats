"""Compare the coercive field with other calculations and with measured magnets.

Run ``python benchmarks/coercivity.py``. It takes one or two minutes.

There is one number that I choose with the measurements: the damaged skin of 0.5 nm, for the magnets
of the second table. All the others use the same skin. A magnet with its grains apart has
``neighbors=0``, and one with grains that touch has ``neighbors=0.5``.
"""

import numpy as np
from permanent import FIRST, SATURATION, SECOND

from magmats import HardMagnet, coercive_field, rare_earth_magnet

SKIN = 0.5
# Grain in nm and coercive field in tesla of magnets without dysprosium at room temperature. In the
# first three an alloy of Nd and Cu, or a lot of Nd, keeps the grains apart. The last one is a usual
# sintered magnet. S. Bance and others, arXiv:1603.08239.
GRAINS = {55: 2.66, 88: 2.61, 346: 2.41, 789: 1.95, 8326: 1.40}
# Sintered Nd15Fe77B8 of Sagawa and others (1987), from figure 2 of arXiv:1903.11922: kelvin, tesla.
SINTERED = [
    (293, 1.25), (333, 0.80), (373, 0.50), (412, 0.33), (433, 0.25), (453, 0.18), (473, 0.14),
]  # fmt: skip


def measured(kelvin):
    """Nd2Fe14B with the constants of Durst and Kronmueller, and Hirosawa and others."""
    kelvin = np.atleast_1d(np.asarray(kelvin, dtype=float))
    saturation, first, second = (
        np.interp(kelvin, *np.transpose(table)) for table in (SATURATION, FIRST, SECOND)
    )
    stiffness = 7.7 * (saturation / 1.6) ** 2
    return HardMagnet(kelvin, saturation, np.column_stack([first, second]), stiffness)


def calculations():
    """Print the cube of 40 nm of J. Fischbacher and others, arXiv:1708.01880."""
    magnet = HardMagnet([300], [1.61], [4.3], [7.7])
    found = coercive_field(magnet, size=40, angle=1)
    print("Cube of 40 nm without defects    magmats   published")
    print(f"  without heat (T)               {found.static[0]:.2f}      5.29")
    print(f"  with heat (T)                  {found.field[0]:.2f}      3.94")
    print(f"  side of the nucleus (nm)       {found.nucleus[0] ** (1 / 3):.2f}      4.38")


def grains():
    print("\nGrain (nm)   measured constants (T)   rare_earth_magnet (T)   measured (T)")
    for size, value in GRAINS.items():
        touch = 0.5 if size > 1000 else 0.0
        row = [
            coercive_field(magnet, size=size, skin=SKIN, neighbors=touch).field[0]
            for magnet in (measured(293), rare_earth_magnet("Nd", 293))
        ]
        print(
            f"  {size:5d}            {row[0]:.2f}                    {row[1]:.2f}           {value}"
        )


def heat():
    kelvin, values = np.transpose(SINTERED)
    rows = [
        coercive_field(magnet, skin=SKIN, neighbors=0.5).field
        for magnet in (measured(kelvin), rare_earth_magnet("Nd", kelvin))
    ]
    print("\nSintered, K   measured constants (T)   rare_earth_magnet (T)   measured (T)")
    for row in zip(kelvin, *rows, values, strict=True):
        print(
            "     {:.0f}             {:.2f}                    {:.2f}           {:.2f}".format(*row)
        )


def dysprosium():
    """Print the magnet with 20 % of dysprosium of X. Tang and others (2023)."""
    magnet = rare_earth_magnet({"Nd": 0.8, "Dy": 0.2}, 293)
    apart = coercive_field(magnet, size=5880, skin=SKIN).field[0]
    touch = apart - magnet.saturation[0] / 2
    print("\n20 % of dysprosium   grains apart (T)   grains that touch (T)   measured (T)")
    print(f"                        {apart:.2f}               {touch:.2f}                 3.32")


if __name__ == "__main__":
    calculations()
    grains()
    heat()
    dysprosium()
