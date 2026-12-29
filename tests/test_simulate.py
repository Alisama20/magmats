"""Compare the simulation with exact results.

The tolerances are four standard errors, and there is a limit for the size of the error itself.
"""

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
    chromium_triiodide,
    cubic,
    fcc,
    simulate,
    square,
    yttrium_iron_garnet,
)
from magmats.simulate import _forces

RULES = [
    ("heat bath", 0, 0.0),
    ("metropolis", 0, 0.0),
    ("heat bath", 1, 0.0),
    ("heat bath", 1, 0.5),
]


def close(value, error, exact, limit):
    """Check a value with its error, which has to be small."""
    assert np.all(error < limit * np.abs(exact))
    np.testing.assert_array_less(np.abs(value - exact), 4 * error + 1e-12)


def all_states(material, size, temperature, field):
    """Energy, moment and heat capacity from the sum over all the states of an Ising model."""
    neighbours, _, axial, _ = material.table((size, size))
    states = np.array(list(product((-1, 1), repeat=size * size)))
    energy = -0.5 * np.einsum("si,sik,k->s", states, states[:, neighbours], axial[0])
    energy = energy - field * material.moment * MAGNETON / BOLTZMANN * states.sum(axis=1)
    weight = np.exp(-(energy - energy.min()) / temperature)
    weight /= weight.sum()
    moment = states.mean(axis=1) if field else np.abs(states.mean(axis=1))
    mean = weight @ energy
    heat = (weight @ energy**2 - mean**2) / temperature**2
    atoms = size * size
    return mean / atoms * BOLTZMANN, weight @ moment * material.moment, heat / atoms


@pytest.mark.parametrize(
    ("rule", "clusters"), [("heat bath", 0), ("metropolis", 0), ("heat bath", 1)]
)
@pytest.mark.parametrize("field", [0.0, 0.4])
def test_ising_against_all_the_states(rule, clusters, field):
    material = Material("Ising", square(), [BOLTZMANN], ising=True, moment=2)
    exact = all_states(material, 4, 2.4, field)
    run = simulate(
        material, 2.4, field, size=4, steps=60_000, rule=rule, clusters=clusters, copies=8, seed=2
    )
    close(run.energy, run.energy_error, exact[0], 0.01)
    close(run.magnetization, run.magnetization_error, exact[1], 0.01)
    close(run.heat_capacity, run.heat_capacity_error, exact[2], 0.02)


@pytest.mark.parametrize("field", [0.0, 0.5])
def test_two_kinds_of_atoms_against_all_the_states(field):
    # A chain with two moments, where the second neighbours of one kind also have exchange.
    crystal = Crystal(chain(2.0).vectors, ((0,), (0.5,)), ("big", "small"))
    exchange = {("big", "small", 1.0): -0.12, ("big", "big", 2.0): 0.05}
    material = Material("test", crystal, exchange, {"big": 3.0, "small": 1.0}, ising=True)
    cells, temperature = 6, 1.7
    states = np.array(list(product((-1, 1), repeat=2 * cells)))
    big, small = states[:, ::2], states[:, 1::2]
    energy = 0.12 * (big * (small + np.roll(small, 1, axis=1))).sum(axis=1)
    energy = energy - 0.05 * (big * np.roll(big, 1, axis=1)).sum(axis=1)
    moment = (3 * big + small).sum(axis=1)
    energy = energy - MAGNETON * field * moment
    weight = np.exp(-(energy - energy.min()) / (BOLTZMANN * temperature))
    weight /= weight.sum()
    atoms = 2 * cells
    run = simulate(material, temperature, field, size=cells, steps=60_000, copies=8, seed=2)
    assert material.order.name == "ferrimagnet"
    close(run.energy, run.energy_error, weight @ energy / atoms, 0.01)
    size = moment if field else np.abs(moment)
    close(run.magnetization, run.magnetization_error, weight @ size / atoms, 0.01)
    heat = (weight @ energy**2 - (weight @ energy) ** 2) / (BOLTZMANN * temperature) ** 2 / atoms
    close(run.heat_capacity, run.heat_capacity_error, heat, 0.02)


def test_a_cold_garnet_has_two_opposite_sublattices():
    run = simulate(yttrium_iron_garnet(), 5.0, size=3, steps=200, copies=2, seed=1)
    assert run.sublattices["a"] == pytest.approx(-5, rel=0.02)
    assert run.sublattices["d"] == pytest.approx(5, rel=0.02)
    # There are five atoms for each unit Y3Fe5O12, whose moment is 5.
    assert run.magnetization == pytest.approx(1, rel=0.02)
    assert run.order == pytest.approx(1, rel=0.02)
    assert run.order_error < 0.001


def test_an_antiferromagnet_has_order_without_moment():
    options = {"size": 6, "steps": 4000, "seed": 1}
    materials = [Material("test", cubic(), [sign * BOLTZMANN]) for sign in (1, -1)]
    magnet, opposite = (simulate(one, 1.0, **options) for one in materials)
    # A rotation of half of the spins changes one into the other.
    for name in ("energy", "order", "heat_capacity"):
        error = np.hypot(getattr(magnet, name + "_error"), getattr(opposite, name + "_error"))
        assert abs(getattr(magnet, name) - getattr(opposite, name)) < 4 * error
    assert opposite.magnetization < 0.1 * magnet.magnetization
    assert opposite.sublattices[""] == pytest.approx(opposite.order)


def test_several_patterns_have_no_sublattices():
    run = simulate(Material("test", fcc(), [0.0, -1.0]), 2.0, size=4, steps=50, seed=1)
    assert 0.9 < run.order < 1.01
    with pytest.raises(ValueError, match="equivalent patterns"):
        _ = run.sublattices


@pytest.mark.parametrize(("rule", "turns", "clusters"), RULES)
def test_chain_of_vectors(rule, turns, clusters):
    # Fisher, American Journal of Physics 32, 343 (1964). The ends do not matter in 64 spins.
    material = Material("chain", chain(), [BOLTZMANN])
    temperature = np.array([0.5, 1.0])
    exact = -(1 / np.tanh(1 / temperature) - temperature) * BOLTZMANN
    run = simulate(
        material, temperature, size=64, steps=20_000, rule=rule, turns=turns, clusters=clusters,
        seed=3,
    )  # fmt: skip
    close(run.energy, run.energy_error, exact, 0.003)


@pytest.mark.parametrize(("rule", "turns"), [("heat bath", 0), ("heat bath", 1), ("metropolis", 0)])
@pytest.mark.parametrize("anisotropy", [0.0, 0.15, -0.15])
def test_free_spins_in_a_field(rule, turns, anisotropy):
    # One spin has an integral over the component along the field.
    material = Material("free", chain(), [0.0], moment=3, anisotropy=anisotropy)
    temperature, field = 2.0, 0.7
    z, weight = np.polynomial.legendre.leggauss(100)
    energy = -3 * MAGNETON * field * z - anisotropy * z**2
    weight = weight * np.exp(-energy / (BOLTZMANN * temperature))
    weight /= weight.sum()
    run = simulate(
        material, temperature, field, size=64, steps=20_000, rule=rule, turns=turns, seed=4
    )
    close(run.magnetization, run.magnetization_error, 3 * weight @ z, 0.01)
    close(run.energy, run.energy_error, weight @ energy, 0.01)


def test_the_rules_agree_with_an_easy_axis():
    material = chromium_triiodide()
    runs = [
        simulate(material, 42.0, size=6, steps=10_000, rule=rule, turns=turns, clusters=c, seed=5)
        for rule, turns, c in RULES
    ]
    for one in runs[1:]:
        for name in ("energy", "magnetization", "binder"):
            gap = getattr(one, name) - getattr(runs[0], name)
            error = np.hypot(getattr(one, name + "_error"), getattr(runs[0], name + "_error"))
            assert abs(gap) < 4 * error


def test_the_energy_of_the_steps_is_the_one_of_the_spins():
    material = chromium_triiodide()
    run = simulate(material, 40.0, 0.5, size=6, steps=500, copies=1, seed=6)
    neighbours, planar, axial, _ = material.table((6, 6))
    spins = run.spins[0]
    around = spins[neighbours]
    pairs = (
        np.einsum("ic,ikc,kc->", spins, around, np.stack([planar[0], planar[0], axial[0]], axis=1))
        / 2
    )
    up = spins[:, 2]
    energy = -pairs - material.anisotropy / BOLTZMANN * (up**2).sum()
    energy -= 0.5 * material.moment * MAGNETON / BOLTZMANN * up.sum()
    assert run.steps[0, -1, 0] == pytest.approx(energy, rel=1e-9)
    np.testing.assert_allclose(run.steps[0, -1, 1:4], 3 * spins.sum(axis=0), atol=1e-9)
    np.testing.assert_allclose(run.steps[0, -1, 4:7], spins.sum(axis=0), atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(spins, axis=1), 1, rtol=1e-9)


@pytest.fixture
def without_compiler(monkeypatch):
    """Use the functions of Python that Numba compiles."""
    for name, function in list(vars(_kernels).items()):
        if hasattr(function, "py_func"):
            monkeypatch.setattr(_kernels, name, function.py_func)


CASES = [
    (Material("Ising", square(), [BOLTZMANN], ising=True), 2.3, 0.0),
    (chromium_triiodide(), 40.0, 0.0),
    (chromium_triiodide(), 40.0, 3.0),
    (yttrium_iron_garnet(), 300.0, 0.0),
    (Material("free", chain(), [0.0]), 2.0, 0.0),
    (Material("quarter turns", chain(), [0.0], dmi=[1.0], dmi_axis="bulk"), 5.0, 1.0),
    (Material("dipoles", square(), [0.1], 3.0, 0.1, dipoles=True), 2.0, 1.0),
]


@pytest.mark.parametrize("rule", ["heat bath", "metropolis"])
@pytest.mark.parametrize(("material", "temperature", "field"), CASES)
def test_the_compiled_code_does_the_same_as_python(rule, material, temperature, field, request):
    size = 2 if material.crystal.atoms > 8 else 4
    options = {
        "size": size,
        "steps": 8,
        "warm": 4,
        "copies": 2,
        "turns": 1,
        "seed": 8,
        "rule": rule,
    }
    compiled = simulate(material, temperature, field, clusters=0, **options)
    request.getfixturevalue("without_compiler")
    python = simulate(material, temperature, field, clusters=0, **options)
    np.testing.assert_allclose(python.steps, compiled.steps, rtol=1e-9, atol=1e-9)

    if material.twisted or material.dipoles:
        return
    # Numba and NumPy choose the first spin of a cluster in different ways, so here the test is
    # the sum of the changes of the energy against the energy of the spins at the end.
    run = simulate(material, temperature, field, clusters=1, **options)
    forces = _forces(material, (size,) * material.crystal.dimension)
    kelvin = field * material.moments * MAGNETON / BOLTZMANN
    for spins, steps in zip(run.spins, run.steps, strict=True):
        total = _kernels.energy(spins, *forces, kelvin)
        assert steps[-1, 0] == pytest.approx(total, abs=1e-8)


def test_the_errors_agree_with_the_spread():
    material = Material("test", cubic(), [BOLTZMANN])
    run = simulate(material, np.full(60, 1.6), size=4, steps=800, copies=2, seed=7)
    for name in ("energy", "magnetization", "heat_capacity", "binder"):
        spread = getattr(run, name).std(ddof=1)
        # The spread of 60 values has an error of 9 %, and blocks of 100 steps are a bit short.
        assert 0.7 < np.mean(getattr(run, name + "_error")) / spread < 1.3


def test_a_simulation_can_start_from_another_one():
    material = Material("test", square(), [BOLTZMANN], ising=True)
    first = simulate(material, [1.0, 5.0], size=6, steps=20, copies=2, seed=1)
    second = simulate(
        material, [0.01, 0.01], size=6, steps=8, copies=2, warm=0, clusters=0, start=first.spins
    )
    assert abs(second.steps[0, :, 0, 3]).min() > 30
    with pytest.raises(ValueError, match="unit vectors"):
        simulate(material, 1.0, size=6, start=np.ones(3))


def test_the_seed_repeats_a_simulation():
    material = Material("test", cubic(), [BOLTZMANN])
    runs = [simulate(material, [1.0, 2.0], size=4, steps=50, seed=s) for s in (1, 1, 2)]
    np.testing.assert_array_equal(runs[0].steps, runs[1].steps)
    assert not np.array_equal(runs[0].steps, runs[2].steps)
    assert runs[0].steps.shape[:3] == (2, 4, 50)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"temperatures": 0}, "temperatures"),
        ({"field": np.nan}, "field"),
        ({"size": (4, 4)}, "3 positive numbers"),
        ({"steps": 2}, "at least 8"),
        ({"rule": "glauber"}, "rule"),
    ],
)
def test_errors(options, message):
    material = Material("test", cubic(), [BOLTZMANN])
    with pytest.raises(ValueError, match=message):
        simulate(material, **({"temperatures": 1.0} | options))
    with pytest.raises(ValueError, match="even"):
        simulate(Material("test", cubic(), [-1.0]), 1.0, size=5)
