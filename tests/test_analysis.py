import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    MAGNETON,
    Cooling,
    Material,
    calibrate,
    chain,
    cooling,
    cubic,
    curie_temperature,
    film,
    gadolinium,
    honeycomb,
    square,
    triangular,
)


@pytest.mark.parametrize(
    ("crystal", "exchange", "ising", "exact"),
    [
        # Onsager, Physical Review 65, 117 (1944), and Houtappel, Physica 16, 425 (1950).
        (square(), 1, True, 2 / np.log(1 + 2**0.5)),
        (honeycomb(), 1, True, 2 / np.log(2 + 3**0.5)),
        # Chen, Ferrenberg and Landau, Physical Review B 48, 3249 (1993).
        # The Neel temperature of the antiferromagnet is the same.
        (cubic(), -1, False, 1 / 0.693035),
    ],
)
def test_curie_temperature(crystal, exchange, ising, exact):
    size = 6 if crystal.dimension == 3 else 16
    material = Material("test", crystal, [exchange * BOLTZMANN], ising=ising)
    found = curie_temperature(material, size=size, steps=2000, seed=1)
    # Blocks of this size give a temperature that is about 0.3 % low.
    assert found.temperature == pytest.approx(exact, rel=0.006)
    assert found.error < 0.002 * exact
    assert found.sizes[1] == 2 * found.sizes[0]


def test_a_film_of_two_layers():
    # Laosiritaworn, Poulter and Staunton, Physical Review B 70, 104413 (2004).
    material = film(Material("test", cubic(), [BOLTZMANN], ising=True), 2)
    found = curie_temperature(material, size=12, steps=2000, seed=1)
    assert found.temperature == pytest.approx(3.2076, rel=0.01)


def test_calibrate():
    material = Material("test", square(), [5.0], ising=True)
    # Now the first guess is far from the solution, because the block is small.
    found = calibrate(material, 300, size=8, steps=1000, seed=1)
    assert found.exchange[0] == pytest.approx(300 * BOLTZMANN / 2.269, rel=0.02)


def test_a_chain_has_no_curie_temperature():
    material = Material("test", chain(), [BOLTZMANN], ising=True)
    with pytest.raises(ValueError, match="no Curie temperature above"):
        curie_temperature(material, size=200, steps=400, seed=1)


def test_cooling_of_free_spins():
    # Without exchange the entropy is the one of the function of Langevin.
    material = Material("salt", cubic(), [0.0], moment=7, mass=200, debye=300)
    temperature, field = np.array([3.0, 5.0, 8.0]), 2.0
    x = 7 * MAGNETON * field / (BOLTZMANN * temperature)
    exact = np.log(np.sinh(x) / x) - x * (1 / np.tanh(x) - 1 / x)
    found = cooling(material, temperature, field, size=8, steps=2000, seed=2)
    assert np.all(found.error < 0.02 * np.abs(found.entropy))
    np.testing.assert_array_less(
        np.abs(found.entropy - exact * material.entropy_unit), 4 * found.error
    )
    # Free spins keep the ratio of field and temperature, so their heat capacity is known too.
    heat = 1 - (x / np.sinh(x)) ** 2
    np.testing.assert_allclose(found.heat, heat * material.entropy_unit, rtol=0.05)


def test_rise_and_capacity():
    # A material with constant heat capacity: the rise is T (exp(-dS / C) - 1).
    grid = np.linspace(200, 400, 41)
    material = Material("test", cubic(), [1.0], mass=100, debye=1.0)
    entropy = -5 * np.exp(-(((grid - 300) / 30) ** 2))
    found = Cooling(material, grid, 2.0, entropy, np.zeros(41), np.zeros(41))
    dulong = 3 * material.entropy_unit
    np.testing.assert_allclose(found.rise, grid * np.expm1(-entropy / dulong), rtol=1e-3)
    half = 30 * np.log(2) ** 0.5
    fine = np.linspace(-half, half, 10001)
    exact = 5 * np.exp(-((fine / 30) ** 2)).mean() * 2 * half
    assert found.capacity == pytest.approx(exact, rel=0.01)


def test_gadolinium():
    # Another group found 4.5 J/(kg K) at 2 T with spins only (arXiv:2303.02565), and here it is
    # 4.7 for large blocks. This one is smaller and has less.
    found = cooling(gadolinium(), [293.0], 2.0, size=10, steps=800, seed=3)
    assert -5.0 < found.entropy[0] < -3.3


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: curie_temperature(Material("test", cubic(), [0.0])), "without exchange"),
        (lambda: curie_temperature(Material("test", triangular(), [-1.0])), "spiral"),
        (lambda: curie_temperature(Material("test", square(), [1.0])), "easy axis"),
        (lambda: curie_temperature(Material("test", triangular(), [-1.0], ising=True)), "many"),
        (lambda: curie_temperature(gadolinium(), size=1), "size"),
        (lambda: calibrate(gadolinium(), -5), "positive"),
        (lambda: cooling(gadolinium(), [300, 200], 2), "increase"),
        (lambda: cooling(gadolinium(), [300], 0), "field"),
        (lambda: cooling(Material("test", cubic(), [1.0]), [300], 2), "mass"),
    ],
)
def test_errors(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()


def test_results_that_need_more_data():
    grid = np.array([290.0, 300.0])
    material = Material("test", cubic(), [1.0], mass=100)
    found = Cooling(material, grid, 2.0, np.array([-3.0, -3.1]), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="Debye"):
        _ = found.rise
    with pytest.raises(ValueError, match="half of the maximum"):
        _ = found.capacity
