"""Compare the magnets R2Fe14B with measurements, without a fit to them.

Run ``python benchmarks/rare_earth.py``. It takes a few seconds.
"""

import numpy as np

from magmats import rare_earth_magnet

# Saturation and anisotropy field in tesla at room temperature. The ones of Pr, Nd and Ce are from
# the review of Herbst, Rev. Mod. Phys. 63, 819 (1991), as Kolchugina and others give them, and the
# ones of Dy from Hirosawa and others, as Nishino and others give them.
ROOM = {"Nd": (1.61, 7.3), "Pr": (1.56, 8.7), "Dy": (0.69, 15.0), "Ce": (1.17, 2.6)}
# Temperatures in kelvin where the easy direction leaves the axis z.
TURN = {"Nd": 135, "Ho": 57.6, "Er": 326}
# Saturation of the crystals of Hirosawa and others, from figure 2 of arXiv:1902.05636.
SATURATION = [
    (39, 1.863), (123, 1.823), (201, 1.747), (262, 1.664), (301, 1.600), (337, 1.540),
    (374, 1.457), (400, 1.388), (452, 1.260), (495, 1.122), (530, 0.958), (559, 0.759),
]  # fmt: skip
# First constant in MJ/m3 of Durst and Kronmueller, from figure 10 of arXiv:1606.00333.
FIRST = [
    (107.7, -2.04), (132.7, 0.70), (147.3, 2.06), (169.8, 3.62), (199.7, 4.42), (219.5, 4.87),
    (247.0, 4.78), (270.0, 4.51), (288.1, 4.13), (325.4, 3.26), (372.7, 2.54), (421.2, 1.99),
    (472.7, 1.15), (522.0, 0.72),
]  # fmt: skip
# Anisotropy field in tesla at 300 and 400 K of the crystals of Susner and others,
# arXiv:1508.07792, with the part of cerium.
MIXTURE = {0.0: (8.1, 5.5), 0.38: (6.2, 4.7)}


def main():
    print("At 295 K        saturation (T)   measured   anisotropy field (T)   measured")
    for name, (saturation, field) in ROOM.items():
        found = rare_earth_magnet(name, 295)
        print(
            f"  {name}2Fe14B      {found.saturation[0]:.2f}             {saturation:.2f}"
            f"       {found.anisotropy_field[0]:4.1f}                   {field:.1f}"
        )

    print("\nTemperature where the easy direction leaves the axis (K)   measured")
    for name, measured in TURN.items():
        kelvin = np.arange(5, 400, 1.0)
        angles = rare_earth_magnet(name, kelvin).easy_angle
        print(f"  {name}2Fe14B  {kelvin[angles > 1][-1]:.0f}   {measured}")

    print("\nNd2Fe14B  K    saturation (T)   measured")
    kelvin, measured = np.transpose(SATURATION)
    found = rare_earth_magnet("Nd", kelvin).saturation
    for row in zip(kelvin, found, measured, strict=True):
        print("         {:4.0f}      {:.3f}          {:.3f}".format(*row))
    print(f"  largest difference {np.abs(found / measured - 1).max():.1%}")

    print("\nNd2Fe14B  K    K1 (MJ/m3)   measured")
    kelvin, measured = np.transpose(FIRST)
    for row in zip(kelvin, rare_earth_magnet("Nd", kelvin).anisotropy[:, 0], measured, strict=True):
        print("         {:4.0f}     {:5.2f}        {:5.2f}".format(*row))

    print("\nPart of cerium   anisotropy field at 300 and 400 K (T)   measured")
    for part, measured in MIXTURE.items():
        found = rare_earth_magnet({"Nd": 1 - part, "Ce": part}, [300, 400]).anisotropy_field
        print(f"  {part:.2f}            {found[0]:.1f}  {found[1]:.1f}    {measured}")


if __name__ == "__main__":
    main()
