"""Compare the force between dipoles with exact sums, and the simulation with exact averages."""

from itertools import product

import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    MAGNETON,
    Crystal,
    Material,
    _kernels,
    chain,
    cubic,
    curie_temperature,
    fcc,
    ground_state,
    magnons,
    simulate,
    square,
)
from magmats.dipoles import DIPOLE, lattice_sums
from magmats.simulate import _cells, _forces

CUBE = np.eye(3)
HERE = np.zeros((1, 3))
CRYSTAL = Crystal(((3.0, 0, 0), (0.5, 3.3, 0), (0, 0.4, 4.0)), ((0, 0, 0), (0.4, 0.5, 0.45)), "AB")
MOMENTS = {"A": 3.0, "B": 5.0}


def test_the_unit_of_the_energy():
    # mu_0 mu_B^2 / (4 pi k) is 0.6229 K for one cubic angstrom.
    kelvin = DIPOLE / BOLTZMANN
    assert kelvin == pytest.approx(0.62297, rel=1e-4)


def test_patterns_of_a_simple_cubic_lattice():
    # Luttinger and Tisza, Physical Review 70, 954 (1946). The best pattern has columns along z.
    waves = np.array([[0, 0, 0], [0.5, 0.5, 0], [0, 0, 0.5]])
    sums = lattice_sums(CUBE, HERE, waves)[:, 0]
    np.testing.assert_allclose(sums.imag, 0, atol=1e-9)
    np.testing.assert_allclose(sums[0].real, 4 * np.pi / 3 * CUBE, atol=1e-7)
    np.testing.assert_allclose(sums[1:, 2, 2].real / 2, [2.67679, -4.84372], atol=1e-5)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_a_larger_cell_has_the_same_sum(dimension):
    vectors = np.array([[1, 0, 0], [0.3, 1.1, 0], [0.2, -0.4, 1.7]])[:dimension]
    steps = np.array([[0.3, 0.2, 0.1], [0, 0, 0]])
    wave = np.array([[0.1, 0.37, -0.2]]) if dimension == 3 else None
    once = lattice_sums(vectors, steps, wave)[0]
    twice = np.zeros_like(once)
    for cell in np.array(list(product((0, 1), repeat=dimension))):
        phase = 1 if wave is None else np.exp(2j * np.pi * wave[0] @ cell)
        double = None if wave is None else 2 * wave
        twice += phase * lattice_sums(2 * vectors, steps + cell @ vectors, double)[0]
    np.testing.assert_allclose(once, twice, atol=1e-4 if dimension < 3 else 1e-8)
    # Far from the other dipoles the field has no sources.
    trace = 4 * np.pi / np.linalg.det(vectors) if dimension == 3 and wave is None else 0
    np.testing.assert_allclose(np.trace(once, axis1=1, axis2=2).real, trace, atol=1e-8)


def test_a_layer_and_a_chain():
    layer = lattice_sums(CUBE[:2], HERE)[0, 0].real
    # The sum of 1 / r^3 in a square lattice is 9.03362.
    np.testing.assert_allclose(layer, 9.03362 * np.diag([0.5, 0.5, -1]), atol=5e-5)
    line = lattice_sums(CUBE[:1], HERE)[0, 0].real
    np.testing.assert_allclose(line, 2 * 1.2020569 * np.diag([2, -1, -1]), atol=5e-5)


def test_only_a_crystal_has_waves():
    with pytest.raises(ValueError, match="three directions"):
        lattice_sums(CUBE[:2], HERE, np.zeros((1, 2)))
    layer = Material("test", square(), [1.0], 3.0, 0.1, dipoles=True)
    with pytest.raises(ValueError, match="three directions"):
        magnons(layer, [0.1, 0.2])


def pairs(material, shape):
    """Tensor of the force between each pair of atoms of a block, in kelvin."""
    crystal = material.crystal
    vectors = np.array(crystal.vectors)
    places = ((_cells(shape) @ vectors)[:, None] + crystal.places).reshape(-1, 3)
    moments = np.tile(material.moments, len(places) // crystal.atoms)
    block = np.array(shape)[:, None] * vectors
    sums = np.array([lattice_sums(block, places - place)[0].real for place in places])
    return sums * (DIPOLE / BOLTZMANN * np.outer(moments, moments))[:, :, None, None]


@pytest.mark.parametrize(
    ("crystal", "shape"),
    [(CRYSTAL, (3, 2, 4)), (Crystal(CRYSTAL.vectors[:2], CRYSTAL.places, "AB"), (4, 3))],
)
def test_the_energy_of_a_block(crystal, shape):
    options = {"moment": MOMENTS, "anisotropy": 0.1}
    material = Material("test", crystal, [0.5], dipoles=True, **options)
    without = Material("test", crystal, [0.5], **options)
    spins = np.random.default_rng(1).standard_normal((2 * int(np.prod(shape)), 3))
    spins /= np.linalg.norm(spins, axis=1, keepdims=True)
    exact = -0.5 * np.einsum("ia,ijab,jb->", spins, pairs(material, shape), spins)
    exact += _kernels.energy(spins, *_forces(without, shape), np.zeros(2))
    found = _kernels.energy(spins, *_forces(material, shape), np.zeros(2))
    assert found == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("rule", ["heat bath", "metropolis"])
def test_all_the_states_of_some_ising_spins(rule):
    material = Material("test", CRYSTAL, [0.0], MOMENTS, ising=True, dipoles=True)
    shape, temperature = (2, 2, 2), 0.7
    states = np.array(list(product((-1, 1), repeat=16)))
    energies = -0.5 * np.einsum("si,ij,sj->s", states, pairs(material, shape)[:, :, 2, 2], states)
    weights = np.exp(-(energies - energies.min()) / temperature)
    weights /= weights.sum()
    exact = weights @ energies / 16 * BOLTZMANN
    run = simulate(material, [temperature] * 8, size=shape, steps=4000, seed=1, rule=rule)
    error = run.energy.std(ddof=1) / 8**0.5
    assert error < 0.01 * abs(exact)
    assert run.energy.mean() == pytest.approx(exact, abs=4 * error)


@pytest.mark.parametrize("rule", ["heat bath", "metropolis"])
def test_two_vectors_with_an_easy_axis(rule):
    # A chain along x with an easy axis z, so the dipoles want another direction.
    material = Material("test", chain(1.0), [0.0], 1.0, 0.5 * BOLTZMANN, dipoles=True)
    tensors, temperature = pairs(material, (2,)), 0.6
    heights, sizes = np.polynomial.legendre.leggauss(24)
    angles = 2 * np.pi * np.arange(24) / 24
    z, turn = (part.ravel() for part in np.meshgrid(heights, angles, indexing="ij"))
    flat = np.sqrt(1 - z**2)
    spins = np.stack([flat * np.cos(turn), flat * np.sin(turn), z], axis=1)
    alone = [-0.5 * np.einsum("na,ab,nb->n", spins, tensors[i, i], spins) for i in (0, 1)]
    energies = alone[0][:, None] + alone[1] - spins @ tensors[0, 1] @ spins.T
    energies = energies - 0.5 * (z[:, None] ** 2 + z**2)
    size = np.repeat(sizes, 24)
    weights = np.exp(-energies / temperature) * np.outer(size, size)
    exact = (weights * energies).sum() / weights.sum() / 2 * BOLTZMANN
    run = simulate(material, [temperature] * 8, size=2, steps=20000, seed=1, rule=rule)
    error = run.energy.std(ddof=1) / 8**0.5
    assert error < 0.01 * abs(exact)
    assert run.energy.mean() == pytest.approx(exact, abs=4 * error)


def test_the_ground_state_of_dipoles():
    # In a chain without exchange along the axis z the spins point along the chain.
    line = Material("test", chain(1.0), [1e-6], 1.0, dipoles=True)
    found = ground_state(line, size=6, steps=400, copies=2, seed=1)
    assert found.energy == pytest.approx(-2 * 1.2020569 * DIPOLE, rel=1e-4)
    assert abs(found.spins[:, 0]).min() > 0.999


def test_long_waves_of_a_ferromagnet():
    # Holstein and Primakoff, Physical Review 58, 1098 (1940).
    side, moment = 5.0, 7.0
    material = Material("test", fcc(side), [1.0], moment, dipoles=True)
    without = Material("test", fcc(side), [1.0], moment)
    density = 4 * moment / side**3
    extra = 4 * np.pi * DIPOLE * density * 2  # g mu_0 M, with g = 2
    for turns, part in (((0, 0, 0.004), 0), ((0.004, 0, 0), 1), ((0.003, 0, 0.003), 0.5)):
        alone = magnons(without, turns)[0, 0]
        exact = np.sqrt(alone * (alone + extra * part))
        assert magnons(material, turns)[0, 0] == pytest.approx(exact, rel=0.01)


def test_the_order_of_dipoles_with_an_easy_axis():
    # The columns of a simple cubic lattice win, and an exchange of 1 K makes a ferromagnet.
    columns = Material("test", cubic(3.0), [0.0], 5.0, ising=True, dipoles=True)
    unit = DIPOLE * 25 / 27 / BOLTZMANN
    assert columns.order.name == "antiferromagnet"
    assert columns.order.waves == ((0.5, 0.5, 0.0),)
    assert columns.mean_field == pytest.approx(2 * 2.67679 * unit, rel=1e-4)
    magnet = Material("test", cubic(3.0), [BOLTZMANN], 5.0, ising=True, dipoles=True)
    assert magnet.order.name == "ferromagnet"
    assert magnet.mean_field == pytest.approx(6 + 4 * np.pi / 3 * unit, rel=1e-6)


def test_the_energy_in_a_field_is_apart():
    material = Material("test", cubic(3.0), [1.0], 5.0, dipoles=True)
    spins = np.tile([0.0, 0.0, 1.0], (8, 1))
    forces = _forces(material, (2, 2, 2))
    field = np.array([5 * MAGNETON / BOLTZMANN])
    change = _kernels.energy(spins, *forces, field) - _kernels.energy(spins, *forces, 0 * field)
    assert change == pytest.approx(-8 * field[0])


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Material("test", cubic(), [0.0], dipoles=True), "need some exchange"),
        (lambda: Material("test", cubic(), [1.0], dipoles=True).scaled(2), "no scale"),
        (
            lambda: simulate(
                Material("test", cubic(), [1.0], dipoles=True), 1.0, size=2, clusters=1
            ),
            "no clusters",
        ),
        (
            lambda: curie_temperature(Material("test", cubic(), [1.0], ising=True), spin=1),
            "no length S",
        ),
    ],
)
def test_errors(make, message):
    with pytest.raises(ValueError, match=message):
        make()
