import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    Bond,
    Crystal,
    Material,
    bcc,
    chain,
    chromium_triiodide,
    cobalt,
    cubic,
    fcc,
    film,
    gadolinium,
    garnet,
    hcp,
    honeycomb,
    iron,
    nickel,
    square,
    triangular,
    yttrium_iron_garnet,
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
    neighbours, planar, axial, _ = material.table((size,) * material.crystal.dimension)
    atoms = size**material.crystal.dimension * material.crystal.atoms
    assert neighbours.shape == (atoms, sum(numbers[:2]))
    matrix = np.zeros((atoms, atoms))
    rows = np.arange(atoms)[:, None]
    np.add.at(matrix, (rows, neighbours), planar[rows % len(planar), np.arange(planar.shape[1])])
    matrix *= BOLTZMANN
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(matrix.sum(axis=1), 3 * numbers[0] + 2 * numbers[1])
    np.testing.assert_allclose(planar, axial)
    assert np.all(np.diag(matrix) == 0)


def test_the_block_has_the_shape_that_it_is_given():
    neighbours, *_ = Material("test", hcp(), [1.0]).table((3, 4, 5))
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


@pytest.mark.parametrize(
    ("material", "name", "waves"),
    [
        (Material("test", bcc(), [1.0]), "ferromagnet", [(0, 0, 0)]),
        (Material("test", cubic(), [-1.0]), "antiferromagnet", [(0.5, 0.5, 0.5)]),
        (Material("test", bcc(), [-1.0]), "antiferromagnet", [(0, 0, 0)]),
        # Layers of opposite spins.
        (
            Material("test", cubic(), [Bond(0, 0, (1, 0, 0), 1), Bond(0, 0, (0, 0, 1), -1)]),
            "antiferromagnet",
            [(0, 0, 0.5), (0, 0.5, 0.5)],
        ),
        # The spins of a triangle cannot be opposite to each other, and these ones cannot turn.
        (Material("test", triangular(), [-1.0], ising=True), "other", None),
        (Material("test", cubic(), [0.0]), "none", [(0, 0, 0)]),
        (yttrium_iron_garnet(), "ferrimagnet", [(0, 0, 0)]),
    ],
)
def test_order(material, name, waves):
    assert material.order.name == name
    if waves:
        assert list(material.order.waves) == waves


def test_the_oxides_of_metals_have_four_equivalent_patterns():
    # In MnO and NiO the exchange between second neighbours is the largest one.
    order = Material("test", fcc(), [-0.1, -1.0]).order
    assert order.name == "antiferromagnet"
    assert len(order.waves) == 4
    assert order.temperature == pytest.approx(2 / BOLTZMANN)


def test_mean_field_of_a_garnet():
    # With two kinds of atoms the temperature comes from a matrix of two rows.
    garnet, meV = yttrium_iron_garnet(), 1 / 1.602176634e-22
    octahedra, tetrahedra = [8 * -0.92, 6 * -9.6], [4 * -9.6, 4 * -3.24]
    top = np.linalg.eigvals(np.array([octahedra, tetrahedra]) * 1e-21 * meV).max()
    assert garnet.mean_field == pytest.approx(top / 3 / BOLTZMANN)
    assert garnet.crystal.kinds.count("d") == 12


def test_the_ways_to_give_the_exchange_are_equal():
    crystal = Crystal(bcc(2.0).vectors, bcc().positions, ("A", "B"))
    side = 2.0
    ways = [
        [3.0, 1.0],
        {(0.5, 0.5, 0.5): 3.0, (1, 0, 0): 1.0},
        {("A", "B", side * 0.75**0.5): 3.0, ("A", "A", side): 1.0, ("B", "B", side): 1.0},
    ]
    ways.append(list(Material("test", crystal, ways[0]).bonds))
    found = [sorted(Material("test", crystal, way).bonds) for way in ways]
    assert len(found[0]) == 8 + 3 + 3
    assert all(one == found[0] for one in found)
    assert Material("test", crystal, ways[3]).scaled(2).mean_field == pytest.approx(
        2 * Material("test", crystal, ways[2]).mean_field
    )


def test_positions_across_a_layer():
    double = Crystal(square().vectors, ((0, 0, 0), (0, 0, 1.0)))
    assert double.shells(1) == [(1.0, 5)]
    np.testing.assert_allclose(double.places, [(0, 0, 0), (0, 0, 1)])
    line = Crystal(chain().vectors, ((0, 0, 0), (0, 1.0, 0)))
    assert line.shells(1) == [(1.0, 3)]


def test_a_film_has_fewer_neighbours_at_its_surfaces():
    thin = film(Material("test", cubic(2.0), [1.0], moment=3), 4)
    neighbours, planar, *_ = thin.table((5, 5))
    assert neighbours.shape == (100, 6)
    np.testing.assert_allclose((planar * BOLTZMANN).sum(axis=1), [5, 6, 6, 5])
    np.testing.assert_allclose(thin.crystal.places[:, 2], [0, 2, 4, 6])
    # One layer of a cubic crystal is a square.
    single = film(Material("test", cubic(), [1.0]), 1)
    assert single.mean_field == pytest.approx(Material("test", square(), [1.0]).mean_field)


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
        (lambda: Material("test", bcc(), {(0.3, 0, 0): 1.0}), "no atoms"),
        (lambda: Material("test", bcc(), {("", "", 0.3): 1.0}), "no atoms"),
        (lambda: Material("test", bcc(), {(1, 0): 1.0}), "vectors, or two kinds"),
        (lambda: Material("test", bcc(), [np.nan]), "a number"),
        (lambda: Material("test", bcc(), [1.0], mass=-1), "mass"),
        (lambda: Material("test", garnet(), [1.0], moment={"a": 1.0}), "kinds of atoms"),
        (lambda: Material("test", cubic(), [Bond(0, 0, (1, 0, 0), 1)] * 2), "once"),
        (lambda: Material("test", cubic(), [Bond(0, 0, (1, 0), 1)]), "needs 3 numbers"),
        (lambda: Material("test", cubic(), [Bond(0, 1, (1, 0, 0), 1)]), "from 0 to 0"),
        (lambda: Material("test", cubic(), [1.0, 1.0, 1.0, 1.0]).table((2, 2, 2)), "too small"),
        (lambda: Crystal(cubic().vectors, kinds=("a", "b")), "kind"),
        (lambda: film(Material("test", square(), [1.0]), 2), "three directions"),
        (lambda: film(Material("test", cubic(), [1.0]), 0), "one cell"),
    ],
)
def test_errors(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()


def test_close_distances_have_their_own_exchange():
    """Two distances of the same kinds can differ less than the tolerance."""
    crystal = Crystal(((4.0, 0, 0), (0, 4.04, 0), (0, 0, 9)), kinds=("Fe",))
    exchange = {("Fe", "Fe", 4.0): 10.0, ("Fe", "Fe", 4.04): 1.0}
    material = Material("model", crystal, exchange)
    assert sorted(bond.exchange for bond in material.bonds) == [1.0, 10.0]
    assert material.mean_field == pytest.approx(2 * (10 + 1) / (3 * BOLTZMANN))
    with pytest.raises(ValueError, match="is twice"):
        Material("model", crystal, {("Fe", "Co", 4.0): 1.0, ("Co", "Fe", 4.0): 2.0})
