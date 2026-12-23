from pathlib import Path

import numpy as np
import pytest

from magmats import read_tb2j

DATA = Path(__file__).parent.parent / "examples" / "data"

LAYER = """
==========
Cell (Angstrom):
 3.000   0.000   0.000
 0.000   3.000   0.000
 0.000   0.000  20.000

==========
Atoms:
Atom number      x         y         z     w_charge  w_magmom
Mn1             0.0000    0.0000    5.0000    4.7021    2.5000
S1              1.5000    1.5000    6.0000    5.4336    0.0000
Mn2             1.5000    1.5000    5.0000    4.7021   -2.5000
Total                                        42.0058    0.0000

==========
Exchange:
    i      j          R        J_iso(meV)          vector          distance(A)
----------
"""


def bond(one, other, cell, value):
    where = ", ".join(f"{n:3d}" for n in cell)
    return f"   {one}   {other}   ({where}) {value:7.4f}   ( 1.500\n"


@pytest.fixture
def layer(tmp_path):
    """Write a file with a layer of two atoms."""
    lines = []
    for cell in ((0, 0, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0)):
        lines.append(bond("Mn1", "Mn2", cell, -5.0))
        lines.append(bond("Mn2", "Mn1", [-n for n in cell], -5.0))
    path = tmp_path / "exchange.out"
    path.write_text(LAYER + "".join(lines))
    return path


def test_bismuth_ferrite():
    material = read_tb2j(DATA / "BiFeO3.out", mass=312.8)
    assert material.name == "BiFeO3"
    assert material.atoms == 5
    assert material.mass == 312.8
    assert material.order.name == "antiferromagnet"
    np.testing.assert_allclose(material.moments, 4.115, atol=0.001)
    # Table 4 of the paper of TB2J has -26.79 meV for the nearest ones, and each pair twice.
    nearest = sorted(bond.exchange for bond in material.bonds)[:6]
    np.testing.assert_allclose(nearest, 2 * -26.79, rtol=0.002)
    distance, number = material.crystal.shells(1)[0]
    assert (round(distance, 1), number) == (3.9, 6)


def test_a_bond_in_one_direction_only(layer):
    lines = layer.read_text().splitlines(keepends=True)
    complete = read_tb2j(layer).mean_field
    layer.write_text("".join(lines[:-1]))
    assert len(read_tb2j(layer).bonds) == 4
    assert read_tb2j(layer).mean_field == pytest.approx(complete)


def test_a_file_without_exchange_across_a_layer(layer):
    material = read_tb2j(layer, anisotropy=0.1, name="layer")
    assert material.name == "layer"
    assert material.crystal.dimension == 2
    assert material.crystal.kinds == ("Mn1", "Mn2")
    np.testing.assert_allclose(material.crystal.places, [(0, 0, 5), (1.5, 1.5, 5)])
    assert len(material.bonds) == 4
    assert material.mean_field == pytest.approx(4 * 10 / 3 / 0.08617333262)
    assert read_tb2j(layer).name == "Mn2S"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda text: "something else", "not a file"),
        (lambda text: text.replace("Mn2     ", "Mn3     "), "unknown atoms"),
        (lambda text: text[: text.index("   Mn1   Mn2")], "no bonds"),
        (lambda text: text.replace("-5.0000", "-7.0000", 1), "depends on the direction"),
        (
            lambda text: text[: text.index("   Mn1   Mn2")] + bond("Mn1", "Mn2", (0, 0, 0), 1.0),
            "do not leave",
        ),
    ],
)
def test_wrong_files(layer, change, message):
    layer.write_text(change(layer.read_text()))
    with pytest.raises(ValueError, match=message):
        read_tb2j(layer)
