import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    Crystal,
    Material,
    bcc,
    chain,
    chromium_triiodide,
    cobalt,
    cubic,
    fcc,
    gadolinium,
    hcp,
    honeycomb,
    iron,
    nickel,
    square,
    triangular,
)

# Number of neighbours in the first three shells, from any book of crystals.
SHELLS = [
    (chain, [2, 2, 2]),
    (square, [4, 4, 4]),
    (triangular, [6, 6, 6]),
    (honeycomb, [3, 6, 3]),
    (cubic, [6, 12, 8]),
    (bcc, [8, 6, 12]),
    (fcc, [12, 6, 24]),
    (hcp, [12, 6, 2]),
]


@pytest.mark.parametrize(("make", "numbers"), SHELLS)
def test_number_of_neighbours(make, numbers):
    assert [number for _, number in make(2.0).shells(3)] == numbers


@pytest.mark.parametrize(("make", "numbers"), SHELLS)
def test_each_bond_goes_both_ways(make, numbers):
    material = Material("test", make(), [3.0, 2.0])
    size = 5
    neighbours, planar, axial = material.table((size,) * material.crystal.dimension)
    atoms = size**material.crystal.dimension * material.crystal.atoms
    assert neighbours.shape == (atoms, sum(numbers[:2]))
    matrix = np.zeros((atoms, atoms))
    np.add.at(matrix, (np.arange(atoms)[:, None], neighbours), planar * BOLTZMANN)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(matrix.sum(axis=1), 3 * numbers[0] + 2 * numbers[1])
    np.testing.assert_allclose(planar, axial)
    assert np.all(np.diag(matrix) == 0)


def test_the_block_has_the_shape_that_it_is_given():
    neighbours, _, _ = Material("test", hcp(), [1.0]).table((3, 4, 5))
    assert len(neighbours) == 2 * 3 * 4 * 5


@pytest.mark.parametrize(
    ("material", "published"), [(iron(), 1414), (cobalt(), 1645), (nickel(), 397)]
)
def test_mean_field_temperature_of_the_metals(material, published):
    # Table II of Pajda et al. uses all the shells and here there are ten. For iron and cobalt
    # the rest does not matter. For nickel it is 6 %.
    assert material.mean_field == pytest.approx(published, rel=0.07)
    if material.name != "nickel":
        assert material.mean_field == pytest.approx(published, rel=0.007)


def test_gap_of_the_magnons_of_chromium_triiodide():
    # The paper gives 1.08 meV from A (2 S - 1) + 3 B S, with constants of two digits.
    material, spin = chromium_triiodide(), 1.5
    single = material.anisotropy / spin**2 * (2 * spin - 1)
    pair = (material.axial - 1) * material.exchange[0] / spin * 3
    assert single + pair == pytest.approx(1.08, abs=0.03)


def test_scaled_changes_the_energies_together():
    double = chromium_triiodide().scaled(2)
    assert double.mean_field == pytest.approx(2 * chromium_triiodide().mean_field)
    assert double.anisotropy == 2 * chromium_triiodide().anisotropy
    assert iron().scaled(0.5).mean_field == pytest.approx(iron().mean_field / 2)


def test_entropy_unit():
    assert gadolinium().entropy_unit == pytest.approx(8.314462618 / 0.15725)
    with pytest.raises(ValueError, match="mass"):
        _ = Material("test", cubic(), [1.0]).entropy_unit


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: Crystal(((1, 0),)), "three components"),
        (lambda: Crystal(((1, 0, 0), (2, 0, 0))), "independent"),
        (lambda: Crystal(cubic().vectors, ((0.0, 0.0),)), "one number"),
        (lambda: cubic().shells(0), "at least one"),
        (lambda: Crystal(cubic().vectors, ((0, 0, 0), (0.5, 0, 0), (0, 0, 0.3))).shells(1), "same"),
        (lambda: Material("test", cubic(), []), "at least one exchange"),
        (lambda: Material("test", hcp(), {(1, 0, 0): 1.0}), "cubic cell"),
        (lambda: Material("test", cubic(), [1.0], moment=0), "moment"),
        (lambda: Material("test", bcc(), {(0.3, 0, 0): 1.0}).table((4, 4, 4)), "no atoms"),
    ],
)
def test_errors(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()
