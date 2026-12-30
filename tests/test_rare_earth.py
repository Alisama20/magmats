from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from magmats import rare_earth_magnet
from magmats.material import BOLTZMANN, MAGNETON
from magmats.rare_earth import (
    _CRYSTAL_FIELD,
    _DENSITY,
    _EXCHANGE,
    _IONS,
    _IRON_MOMENT,
    _across,
    _crystal_levels,
    _iron_anisotropy,
    _iron_order,
)

ELECTRONS = {"Pr": 2, "Nd": 3, "Tb": 8, "Dy": 9, "Ho": 10, "Er": 11, "Tm": 12, "Yb": 13}


def operators(spin, up):
    """Operators of Stevens of the orders 2, 4 and 6 for a value of Jz."""
    s = spin * (spin + 1)
    return (
        3 * up**2 - s,
        35 * up**4 - (30 * s - 25) * up**2 + 3 * s**2 - 6 * s,
        231 * up**6 - (315 * s - 735) * up**4 + (105 * s**2 - 525 * s + 294) * up**2
        - 5 * s**3 + 40 * s**2 - 60 * s,
    )  # fmt: skip


@pytest.mark.parametrize("name", ELECTRONS)
def test_the_numbers_of_the_ions_come_from_the_rules_of_hund(name):
    count = ELECTRONS[name]
    orbits = [3, 2, 1, 0, -1, -2, -3]
    full = orbits[: min(count, 7)] + orbits[: max(0, count - 7)]
    spin = Fraction(min(count, 14 - count), 2)
    orbit = Fraction(sum(full))
    whole = orbit - spin if count < 7 else orbit + spin
    # The state with the largest Jz, as a sum of states with an orbital and a spin part.
    parts = {orbit: Fraction(1)}
    if count < 7:
        up, weight = orbit, Fraction(1)
        while whole - up < spin:
            side = whole - up
            weight *= spin * (spin + 1) - side * (side + 1)
            weight /= orbit * (orbit + 1) - up * (up - 1)
            up -= 1
            parts[up] = weight
    single = (Fraction(-2, 45), Fraction(2, 495), Fraction(-4, 3861))  # of one f electron
    factors = []
    for k in range(3):
        many = single[k] * sum(operators(Fraction(3), Fraction(one))[k] for one in full)
        many /= operators(orbit, orbit)[k]
        mean = sum(w * operators(orbit, up)[k] for up, w in parts.items()) / sum(parts.values())
        factors.append(float(many * mean / operators(whole, whole)[k]))
    square = whole * (whole + 1)
    lande = 1 + (square + spin * (spin + 1) - orbit * (orbit + 1)) / (2 * square)
    ion = _IONS[name]
    assert ion.spin == whole
    assert ion.factor == pytest.approx(float(lande))
    assert ion.stevens == pytest.approx(factors)


def energy(name, kelvin, order, theta, field=0.0):
    """Free energy in meV of a cell with a field across, from the matrix of the ion."""
    ion = _IONS[name]
    up = np.diag(np.arange(-ion.spin, ion.spin + 1))
    force = (1 - ion.factor) * _EXCHANGE[name] * BOLTZMANN * order
    matrix = np.diag(_crystal_levels(ion, _CRYSTAL_FIELD)) - ion.factor * MAGNETON * field * (
        _across(ion.spin)
    )
    matrix = matrix - force * (np.cos(theta) * up + np.sin(theta) * _across(ion.spin))
    levels = np.linalg.eigvalsh(matrix) / (BOLTZMANN * kelvin)
    free = levels[0] - np.log(np.exp(levels[0] - levels).sum())
    iron = _iron_anisotropy(order) / _DENSITY * np.sin(theta) ** 2
    iron -= _IRON_MOMENT * order * MAGNETON * field * np.sin(theta)
    return 8 * free * BOLTZMANN * kelvin + iron


@pytest.mark.parametrize("name", ["Pr", "Nd", "Tb", "Dy", "Ho"])
def test_the_field_across_turns_the_magnet_as_in_the_whole_calculation(name):
    kelvin = 400.0
    found = rare_earth_magnet(name, kelvin)
    order = float(_iron_order(kelvin / found.curie))

    def least(field):
        return minimize_scalar(
            lambda theta: energy(name, kelvin, order, theta, field),
            bounds=(-0.5, 0.5),
            method="bounded",
            options={"xatol": 1e-10},
        ).fun

    # The moment across is the slope of the least energy with the field.
    step = 0.2
    slope = -(least(step) - 2 * least(0) + least(-step)) / step**2 / MAGNETON
    along = _IRON_MOMENT * order + 8 * found.ion_moments[name][0]
    assert found.anisotropy_field[0] == pytest.approx(along / slope, rel=1e-3)


@pytest.mark.parametrize("name", ["Nd", "Dy", "Er"])
def test_the_three_constants_give_the_energy_of_each_angle(name):
    found = rare_earth_magnet(name, 350)
    order = float(_iron_order(350 / found.curie))
    square = np.linspace(0.02, 1, 9)
    exact = [energy(name, 350, order, np.arcsin(np.sqrt(s))) - energy(name, 350, order, 0)
             for s in square]  # fmt: skip
    fitted = found.anisotropy[0] @ np.stack([square, square**2, square**3])
    np.testing.assert_allclose(fitted, np.array(exact) * _DENSITY, atol=0.01)


def test_a_cold_ion_with_a_strong_exchange_is_a_vector():
    """The energy is the crystal field of the state with the largest spin along the iron."""
    spin = 4.5
    found = rare_earth_magnet("Nd", 1, exchange={"Nd": 1e6})
    turned = np.array([-(spin - 0.5), -(spin - 0.5) * (spin - 1) * (spin - 1.5)]) * spin
    beta = 7 / 1089, 136 / 467181
    second = 3 * 295.3 * -beta[0] * turned[0]
    fourth = 40 * -29.5 * -beta[1] * turned[1]
    sixth = 168 * -22.8 * -1615 / 42513471 * -np.prod(spin - np.arange(6) / 2)
    first = 8 * BOLTZMANN * _DENSITY * (second + fourth + sixth)
    assert found.anisotropy[0, 0] == pytest.approx(first + 0.77, rel=1e-3)
    assert found.ion_moments["Nd"][0] == pytest.approx(36 / 11)


def test_iron_alone_and_gadolinium_have_the_anisotropy_of_the_iron():
    yttrium = rare_earth_magnet("Y", [1, 295])
    assert yttrium.anisotropy[0] == pytest.approx([0.77, 0, 0], abs=2e-3)
    assert yttrium.ion_moments == {}
    np.testing.assert_allclose(
        yttrium.anisotropy_field,
        2 * yttrium.anisotropy[:, 0] / yttrium.saturation * 4e-1 * np.pi,
        rtol=1e-9,
    )
    # The charge of gadolinium is a sphere, but its moment can lean from the iron.
    gadolinium = rare_earth_magnet("Gd", 295, curie=565)
    np.testing.assert_allclose(gadolinium.anisotropy, yttrium.anisotropy[1:], atol=1e-9)
    assert gadolinium.saturation[0] < yttrium.saturation[1]


def test_each_ion_adds_its_energy_to_a_mixture():
    ends = [rare_earth_magnet(name, 420, curie=590) for name in ("Nd", "Dy")]
    mixed = rare_earth_magnet({"Nd": 3, "Dy": 1}, 420, curie=590)
    assert mixed.ions == {"Nd": 0.75, "Dy": 0.25}
    expected = 0.75 * ends[0].anisotropy + 0.25 * ends[1].anisotropy
    np.testing.assert_allclose(mixed.anisotropy, expected)
    assert mixed.saturation[0] == pytest.approx(
        0.75 * ends[0].saturation[0] + 0.25 * ends[1].saturation[0]
    )
    assert mixed.ion_moments["Nd"][0] > 0 > mixed.ion_moments["Dy"][0]


def test_measured_magnets_at_room_temperature():
    """Saturation and anisotropy field that Herbst and Nishino et al. give for the crystals."""
    neodymium, dysprosium = (rare_earth_magnet(name, 295) for name in ("Nd", "Dy"))
    assert neodymium.saturation[0] == pytest.approx(1.61, abs=0.02)
    assert neodymium.anisotropy_field[0] == pytest.approx(7.3, abs=0.4)
    assert neodymium.energy_product[0] == pytest.approx(515, abs=10)
    assert dysprosium.saturation[0] == pytest.approx(0.69, abs=0.02)
    assert dysprosium.anisotropy_field[0] == pytest.approx(15, abs=1)


def test_easy_direction_of_each_rare_earth():
    cold = {name: rare_earth_magnet(name, 5).easy_angle[0] for name in _IONS}
    assert {name for name, angle in cold.items() if angle == 0} == {"Pr", "Gd", "Tb", "Dy"}
    assert {name for name, angle in cold.items() if angle > 89} == {"Er", "Tm", "Yb"}
    found = rare_earth_magnet("Ho", [40, 90])
    assert found.easy_angle[0] > 10
    assert np.isnan(found.anisotropy_field[0])
    assert found.easy_angle[1] == 0


def test_dysprosium_protects_a_hot_magnet_and_makes_it_weaker():
    plain = rare_earth_magnet("Nd", 423)
    better = rare_earth_magnet({"Nd": 0.9, "Dy": 0.1}, 423)
    best = rare_earth_magnet({"Nd": 0.9, "Tb": 0.1}, 423)
    assert plain.anisotropy_field < better.anisotropy_field < best.anisotropy_field
    assert better.energy_product < 0.93 * plain.energy_product


@pytest.mark.parametrize(
    ("ions", "temperatures", "options", "message"),
    [
        ("Nd", 0, {}, "positive"),
        ("Nd", 600, {}, "below the critical one, 585 K"),
        ("Sm", 300, {}, "the rare earth 'Sm' is not one of"),
        ({"Nd": -1, "Dy": 2}, 300, {}, "negative"),
        ({}, 300, {}, "some rare earth"),
        ("Nd", 300, {"crystal_field": [300]}, "three constants"),
        ("Nd", 300, {"exchange": {"Fe": 1}}, "'Fe'"),
    ],
)
def test_wrong_input(ions, temperatures, options, message):
    with pytest.raises(ValueError, match=message):
        rare_earth_magnet(ions, temperatures, **options)
