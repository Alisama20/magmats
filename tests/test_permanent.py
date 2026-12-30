"""Anisotropy with several constants, and permanent magnets."""

import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    MAGNETON,
    Bond,
    Crystal,
    Material,
    _kernels,
    cubic,
    curie_temperature,
    ground_state,
    iron,
    neodymium_iron_boron,
    permanent_magnet,
    quantum_exchange,
    quantum_temperatures,
    simulate,
    square,
)

NEODYMIUM = (-136.06, 267.39, -143.17)


def test_energy_of_the_three_constants():
    """Free spins have the energy of an integral over the angle."""
    given = (0.6, -0.9, 0.7)
    material = Material("model", cubic(3), [0.0], 2.0, given)
    temperatures = np.array([1.0, 4.0])
    run = simulate(material, temperatures, size=10, steps=4000, seed=1)
    height = np.linspace(0, 1, 20_001)
    square = 1 - height**2
    energy = given[0] * square + given[1] * square**2 + given[2] * square**3
    weights = np.exp(-energy / (BOLTZMANN * temperatures[:, None]))
    expected = (weights @ energy) / weights.sum(axis=1)
    # The zero of the energy has no meaning.
    assert np.diff(run.energy)[0] == pytest.approx(np.diff(expected)[0], abs=1e-3)


def test_neodymium_leans_from_the_axis():
    """One atom of neodymium leans 36.7 degrees, as in the paper of Toga and others."""
    material = Material("model", cubic(3), [50.0], 3.0, NEODYMIUM)
    state = ground_state(material, size=4, seed=1)
    lean = np.degrees(np.arccos(np.abs(state.spins[..., 2]))).ravel()
    np.testing.assert_allclose(lean, 36.7, atol=0.2)


def test_constants_of_a_cold_magnet():
    """Without heat the constants are the ones of the atoms."""
    given = np.array([0.3, 0.1, -0.05])
    material = Material("model", cubic(3), [20.0], 2.0, tuple(given))
    found = permanent_magnet(material, 0.5, size=4, steps=200, seed=1)
    np.testing.assert_allclose(found.constants[0], given, atol=2e-3)
    unit = 1.602176634e-22 / (3e-10) ** 3 / 1e6
    np.testing.assert_allclose(found.anisotropy[0], given * unit, rtol=0.02)
    assert found.easy_angle[0] == 0
    assert found.saturation[0] == pytest.approx(4e-7 * np.pi * 2 * 9.274e-24 / 27e-30, rel=1e-3)
    assert found.anisotropy_field[0] == pytest.approx(2 * 0.3 / (2 * MAGNETON), rel=0.02)
    assert found.energy_product[0] == pytest.approx(found.saturation[0] ** 2 / 5.0265e-3, rel=1e-3)
    assert found.anisotropy_field_error[0] > 0


def test_law_of_callen_and_callen():
    """The anisotropy of one atom goes with the cube of the magnetization."""
    material = Material("model", cubic(3), [10.0], 2.0, 0.1)
    found = permanent_magnet(material, [40, 80, 120], size=8, steps=1500, seed=2)
    order = found.moments[:, 0] / 2
    ratio = found.constants.sum(axis=1) / 0.1
    np.testing.assert_allclose(ratio, order**3, atol=0.03)


def _pair():
    """Two atoms with different moments and constants, which do not see their copies."""
    crystal = Crystal(((9, 0, 0), (0, 9, 0), (0, 0, 9)), ((0, 0, 0), (0.3, 0, 0)), ("a", "b"))
    moment = {"a": 1.0, "b": 2.5}
    anisotropy = {"a": (6.0, 0.0, 0.0), "b": (-4.0, 9.0, -3.0)}
    return Material("pair", crystal, [Bond(0, 1, (0, 0, 0), 5.0)], moment, anisotropy)


def test_exact_torque_of_two_atoms():
    """The free energy of a held moment, against an integral with random directions."""
    from magmats.simulate import _forces

    material = _pair()
    beta = 1 / 8.0
    random = np.random.default_rng(0)
    spins = random.standard_normal((400_000, 2, 3))
    spins /= np.linalg.norm(spins, axis=2, keepdims=True)
    moment = np.einsum("a,nax->nx", material.moments, spins)
    length = np.linalg.norm(moment, axis=1)

    def free(angle):
        """Free energy with the moment at an angle: each sample turns until it is there."""
        axis = np.array([np.sin(angle), 0, np.cos(angle)])
        unit = moment / length[:, None]
        middle = unit + axis
        middle /= np.linalg.norm(middle, axis=1, keepdims=True)
        height = 2 * np.einsum("nx,nax->na", middle, spins) * middle[:, None, 2] - spins[..., 2]
        square = 1 - height**2
        own = (material._constants[None] * np.stack([square, square**2, square**3], -1)).sum(-1)
        energy = own.sum(axis=1) - 5.0 * (spins[:, 0] * spins[:, 1]).sum(axis=1)
        return -np.log(np.mean(np.exp(-beta * energy))) / beta

    angle, step = np.radians(50), 0.05
    expected = (free(angle + step) - free(angle - step)) / (2 * step)
    axis = np.array([[np.sin(angle), 0, np.cos(angle)]])
    copies = 8
    order = np.repeat(axis, copies, axis=0)
    series = np.empty((copies, 40_000, 2))
    _kernels.hold(
        np.repeat(axis[:, None], 2, axis=1).repeat(copies, axis=0).copy(),
        *_forces(material, (1, 1, 1)), material.moments, order,
        np.full(copies, 1 / (beta * BOLTZMANN)), 2000, 40_000,
        np.arange(copies), series,
    )  # fmt: skip
    torque = series[..., 1].mean() * BOLTZMANN
    assert torque == pytest.approx(expected, abs=0.04)
    assert series[..., 0].mean() == pytest.approx(
        np.average(length, weights=_weights(material, beta, spins, moment, angle)), abs=0.02
    )


def _weights(material, beta, spins, moment, angle):
    """Weight of each sample when its moment points at an angle."""
    axis = np.array([np.sin(angle), 0, np.cos(angle)])
    middle = moment / np.linalg.norm(moment, axis=1, keepdims=True) + axis
    middle /= np.linalg.norm(middle, axis=1, keepdims=True)
    height = 2 * np.einsum("nx,nax->na", middle, spins) * middle[:, None, 2] - spins[..., 2]
    square = 1 - height**2
    own = (material._constants[None] * np.stack([square, square**2, square**3], -1)).sum(-1)
    return np.exp(-beta * (own.sum(axis=1) - 5.0 * (spins[:, 0] * spins[:, 1]).sum(axis=1)))


def test_neodymium_iron_boron():
    """The published crystal, mean field and constants."""
    material = neodymium_iron_boron()
    kinds = material.crystal.kinds
    assert material.crystal.atoms == 64
    assert sum(kind.startswith("Nd") for kind in kinds) == 8
    assert material.mean_field == pytest.approx(1171, abs=1)
    assert material.order.name == "ferromagnet"
    constants = material._constants[kinds.index("Nd f")]
    np.testing.assert_allclose(constants, NEODYMIUM, atol=0.01)


def test_real_temperatures():
    """The order is the one of the quantum waves, and the scale of the constants is free."""
    options = {"size": 6, "steps": 1000, "copies": 2, "seed": 1}
    metal = Material("model", cubic(3), [20.0], 2.0)
    critical = curie_temperature(metal, **options).temperature
    run = simulate(metal, 0.4 * critical, size=12, steps=1000, seed=1)
    # At the critical temperature the factor of quantum_temperatures is (S + 1) / S.
    real = 600 * float(quantum_temperatures(run)) / (2 * critical)
    cold, same = quantum_exchange(metal, [50, real], 600, **options)
    assert simulate(cold, 50, size=12, steps=300, seed=1).order > 0.985
    order = simulate(same, real, size=12, steps=1000, seed=1).order
    assert order == pytest.approx(float(run.order), abs=0.02)
    assert order > simulate(metal.scaled(600 / critical), real, size=12, seed=1).order + 0.05
    (twice,) = quantum_exchange(metal.scaled(2), [real], 600, **options)
    assert twice.bonds[0].exchange == pytest.approx(same.bonds[0].exchange, rel=0.02)
    found = permanent_magnet(metal, [real], size=6, steps=400, curie=600, seed=1)
    assert found.moments[0, 0] / 2 == pytest.approx(float(run.order), abs=0.03)


def test_only_the_metal_changes():
    """The exchange with the rare earth is always the same one."""
    material = neodymium_iron_boron()
    (cold,) = quantum_exchange(
        material, [50], 585, metal=["Fe"], size=2, steps=80, copies=1, seed=1
    )
    kinds = material.crystal.kinds
    ratios = {True: set(), False: set()}
    for old, new in zip(material.bonds, cold.bonds, strict=True):
        both = kinds[old.start].startswith("Fe") and kinds[old.end].startswith("Fe")
        ratios[both].add(round(new.exchange / old.exchange, 6))
    assert ratios[False] == {1.0}
    assert len(ratios[True]) == 1
    assert ratios[True].pop() > 1


def test_errors():
    material = Material("model", cubic(3), [10.0], 2.0, 0.1)
    with pytest.raises(ValueError, match="have to be positive"):
        permanent_magnet(material, [0, 10])
    with pytest.raises(ValueError, match="ferromagnet"):
        permanent_magnet(material.scaled(-1), 10)
    with pytest.raises(ValueError, match="no angle"):
        permanent_magnet(Material("ising", cubic(3), [10.0], 2.0, ising=True), 10)
    with pytest.raises(ValueError, match="three angles"):
        permanent_magnet(material, 10, angles=2)
    with pytest.raises(ValueError, match="needs its critical temperature"):
        permanent_magnet(material, 10, metal=["Fe"])
    with pytest.raises(ValueError, match="between zero and the critical one"):
        quantum_exchange(iron(), 1100, 1043)
    with pytest.raises(ValueError, match="no atoms 'Co'"):
        quantum_exchange(iron(), 300, 1043, metal=["Co"])
    with pytest.raises(ValueError, match="no exchange between"):
        quantum_exchange(neodymium_iron_boron(), 300, 585, metal=["Nd"])
    with pytest.raises(ValueError, match="ferromagnet"):
        quantum_exchange(iron().scaled(-1), 300, 1043)
    with pytest.raises(ValueError, match="one, two or three"):
        Material("model", cubic(3), [10.0], 2.0, (0.1, 0.2, 0.3, 0.4))


def test_cone_has_no_anisotropy_field():
    """If the easy direction leans, there is no field that turns the magnet at once."""
    material = Material("model", cubic(3), [20.0], 2.0, (-0.2, 0.3))
    found = permanent_magnet(material, 1.0, size=4, steps=200, seed=1)
    assert found.easy_angle[0] == pytest.approx(np.degrees(np.arcsin(3**-0.5)), abs=1)
    assert np.isnan(found.anisotropy_field[0])


def test_same_result_without_the_compiler(monkeypatch):
    """The compiled code is the same as the one of Python."""
    material = Material("model", cubic(3), [10.0], 2.0, (0.5, -0.3, 0.2))
    options = {"size": 3, "steps": 20, "warm": 5, "copies": 1, "angles": 3, "seed": 1}
    compiled = permanent_magnet(material, [5, 80], **options)
    for name, function in list(vars(_kernels).items()):
        if hasattr(function, "py_func"):
            monkeypatch.setattr(_kernels, name, function.py_func)
    found = permanent_magnet(material, [5, 80], **options)
    np.testing.assert_allclose(found.moments, compiled.moments, rtol=0.05)
    np.testing.assert_allclose(found.torques[0], compiled.torques[0], atol=0.05)


def test_a_layer_has_no_volume():
    """The constants for each atom are known, but not for each volume."""
    layer = Material("layer", square(3), [10.0], 2.0, 0.5)
    found = permanent_magnet(layer, 1.0, size=8, steps=100, seed=1)
    assert found.constants[0, 0] == pytest.approx(0.5, abs=0.01)
    with pytest.raises(ValueError, match="no volume"):
        _ = found.anisotropy
    with pytest.raises(ValueError, match="without an easy axis"):
        quantum_exchange(Material("layer", square(3), [10.0], 2.0), 10, 100)
