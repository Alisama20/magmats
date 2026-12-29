"""Compare the spin waves with exact formulas, and the temperatures with their limits."""

from itertools import product

import numpy as np
import pytest

from magmats import (
    BOLTZMANN,
    Material,
    _kernels,
    bcc,
    chain,
    chromium_triiodide,
    cubic,
    curie_temperature,
    gadolinium,
    magnons,
    quantum,
    quantum_temperatures,
    simulate,
    square,
    triangular,
    yttrium_iron_garnet,
)

RANDOM = np.random.default_rng(1).random((6, 3))


def folded(energy, waves, count):
    """Energies of the waves that a pattern of some cells puts together."""
    shifts = product(np.arange(count) / count, repeat=waves.shape[1])
    return np.sort(np.stack([energy(waves + shift) for shift in shifts], axis=1), axis=1)


def test_waves_of_a_ferromagnet():
    material = Material("test", cubic(), [1.0, 0.3], moment=5.0)
    x, y, z = np.cos(2 * np.pi * RANDOM.T)
    exact = (6 - 2 * (x + y + z) + 0.3 * (12 - 4 * (x * y + y * z + z * x))) / 2.5
    np.testing.assert_allclose(magnons(material, RANDOM)[:, 0], exact, rtol=1e-6)
    np.testing.assert_allclose(magnons(material, RANDOM, spin=5.0)[:, 0], exact / 2, rtol=1e-6)
    assert magnons(material, [0, 0, 0]) == pytest.approx(0, abs=1e-6)


def test_waves_of_an_antiferromagnet():
    def energy(waves):
        return 6 * np.sqrt(1 - np.cos(2 * np.pi * waves).mean(axis=1) ** 2)

    material = Material("test", cubic(), [-1.0], moment=2.0)
    np.testing.assert_allclose(magnons(material, RANDOM), folded(energy, RANDOM, 2), rtol=1e-6)


def test_waves_of_spins_at_120_degrees():
    # Jolicoeur and Le Guillou, Physical Review B 40, 2727 (1989).
    def energy(waves):
        x, y = 2 * np.pi * waves.T
        mean = (np.cos(x) + np.cos(y) + np.cos(x + y)) / 3
        return 3 * np.sqrt(np.maximum((1 - mean) * (1 + 2 * mean), 0))

    material = Material("test", triangular(), [-1.0], moment=2.0)
    waves = RANDOM[:, :2]
    np.testing.assert_allclose(magnons(material, waves), folded(energy, waves, 3), rtol=1e-6)


def test_waves_of_a_spiral_with_vectors():
    # In axes that turn with the spins, the exchange is sqrt(J^2 + D^2) across the chain.
    def energy(waves):
        wave = np.cos(2 * np.pi * waves[:, 0])
        return 2 * np.sqrt(2**0.5 * (1 - wave) * (2**0.5 - wave))

    material = Material("test", chain(), [1.0], moment=2.0, dmi=[1.0], dmi_axis="bulk")
    waves = RANDOM[:, :1]
    np.testing.assert_allclose(magnons(material, waves), folded(energy, waves, 8), rtol=1e-6)


@pytest.mark.parametrize("sign", [1, -1])
def test_gap_of_an_anisotropy(sign):
    # A uniform wave costs 2 K / S with an easy axis. In an easy plane it costs nothing.
    material = Material("test", cubic(), [1.0], 4.0, sign * 0.3)
    gap = magnons(material, [0, 0, 0])[0, 0]
    assert gap == pytest.approx(0.3 if sign > 0 else 0, abs=1e-4)
    wave = 2 * (1 - np.cos(2 * np.pi * 0.2)) / 2
    exact = wave + 0.3 if sign > 0 else np.sqrt(wave * (wave + 0.3))
    assert magnons(material, [0.2, 0, 0])[0, 0] == pytest.approx(exact)


def test_gap_of_chromium_triiodide():
    material = chromium_triiodide()
    pair = 3 * (material.axial - 1) * material.exchange[0] / 1.5
    exact = 2 * material.anisotropy / 1.5 + pair
    assert magnons(material, [0, 0])[0, 0] == pytest.approx(exact)


def test_a_ferrimagnet_has_a_wave_without_energy():
    energies = magnons(yttrium_iron_garnet(), [[0, 0, 0], [0.05, 0, 0]])
    assert energies.shape == (2, 20)
    assert energies[0, 0] == pytest.approx(0, abs=1e-3)
    assert 0 < energies[1, 0] < 2
    assert energies[0, 1] > 20


def test_stiffness_of_the_garnet():
    # Srivastava and Aiyar, Journal of Physics C 20, 1119 (1987), for spins of 5/2.
    material = yttrium_iron_garnet()
    side, wave = 12.376, 0.01
    exchange = {pair[:2]: value / 2.5 for pair, value in material.exchange.items()}
    mean = 8 * exchange["a", "a"] - 5 * exchange["a", "d"] + 3 * exchange["d", "d"]
    turns = np.array(material.crystal.vectors) @ [wave, 0, 0] / (2 * np.pi)
    energy = magnons(material, turns)[0, 0]
    assert energy / wave**2 == pytest.approx(side**2 * mean / 16, rel=5e-3)


@pytest.mark.parametrize(
    ("crystal", "size", "known"),
    # The spin that zero temperature takes from an antiferromagnet. Anderson, Physical Review 86,
    # 694 (1952), and Jolicoeur and Le Guillou for the triangles.
    [(cubic(), 12, 0.078), (bcc(), 12, 0.059), (square(), 40, 0.197), (triangular(), 40, 0.261)],
)
def test_disorder_at_zero_temperature(crystal, size, known):
    material = Material("test", crystal, [-1.0], moment=2.0)
    waves, weights = quantum._grid(size, crystal.dimension)
    cell = np.array(quantum._magnetic_cell(material))
    _, _, zero = quantum._spin_waves(material, waves / cell, np.ones(crystal.atoms))
    assert weights @ zero.mean(axis=1) == pytest.approx(known, abs=1e-3)


def test_the_grid():
    # The integral of Watson for a simple cubic crystal.
    waves, weights = quantum._grid(30, 3)
    value = weights @ (1 / (1 - np.cos(2 * np.pi * waves).mean(axis=1)))
    assert value == pytest.approx(1.516386, rel=2e-4)


def test_the_law_of_bloch():
    # In a cold ferromagnet each spin loses zeta(3/2) (kT / 4 pi D)^(3/2), with energies D q^2.
    material = Material("test", cubic(), [100 * BOLTZMANN], moment=7.0)
    classical = np.array([0.5, 1.0])
    run = simulate(material, classical, size=8, steps=400, clusters=0.5, seed=1)
    real = quantum_temperatures(run)
    stiffness = 100 / 3.5
    lost = 2.6124 * (real / (4 * np.pi * stiffness)) ** 1.5 / 3.5
    # In the classical spin, the loss is kT / E, and the mean of 1 / E is 1.516 / (6 J / S).
    np.testing.assert_allclose(lost, classical * 1.516386 / 600, rtol=0.05)
    assert np.all(real > 7 * classical)


def test_the_temperature_near_the_critical_one():
    # The square of a quantum spin is S (S + 1).
    material = gadolinium()
    hot = simulate(material, [285, 400.0], size=8, steps=300, seed=1)
    assert hot.order[1] < 0.1
    for spin in (0.5, 2.0, 10.0):
        ratio = quantum_temperatures(hot, spin) / hot.temperatures
        np.testing.assert_allclose(ratio, 1 + 1 / spin, rtol=0.03)
    # A very long spin is classical.
    long = quantum_temperatures(hot, 1e4)
    np.testing.assert_allclose(long, hot.temperatures, rtol=3e-3)


def test_a_cold_antiferromagnet_has_no_real_temperature():
    material = Material("test", cubic(), [-100 * BOLTZMANN], moment=2.0)
    run = simulate(material, [[1.0, 30.0], [60.0, 100.0]], size=6, steps=200, seed=1)
    real = quantum_temperatures(run)
    assert real.shape == (2, 2)
    assert np.isnan(real[0, 0])
    assert np.all(np.diff(real.ravel()[1:]) > 0)


def test_two_kinds_of_spins():
    # The exchange conserves the total spin, so both sides of a ferrimagnet lose the same.
    material = yttrium_iron_garnet()
    waves, weights = quantum._grid(4, 3)
    cell = np.array(quantum._magnetic_cell(material))
    lengths = np.full(material.crystal.atoms, 2.5)
    _, _, zero = quantum._spin_waves(material, waves / cell, lengths)
    lost = weights @ zero
    up = np.array(material.order.amplitudes[0]) > 0
    assert lost[up].sum() == pytest.approx(lost[~up].sum(), rel=1e-6)
    run = simulate(material, [50.0, 400.0], size=2, steps=60, copies=2, seed=1)
    cold, warm = quantum_temperatures(run, dict.fromkeys(material.crystal.kinds, 2.5))
    assert np.isnan(cold)
    assert 1.4 < warm / 400 < 1.5


def test_numbers_of_the_formula_of_callen():
    # A spin of 1/2 has 1 / (1 + 2 n), and a long one is the function of Langevin.
    for number in (1e-14, 0.01, 1.0, 1e5):
        assert quantum._callen(number, 0.5) == pytest.approx(1 / (1 + 2 * number), rel=1e-4)
        long = quantum._callen(number * 1000, 1000)
        assert long == pytest.approx(quantum._langevin(1 / number), rel=2e-3)


SPIRAL = Material("test", chain(), [1.0], dmi=[1.0], dmi_axis="bulk")


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: magnons(SPIRAL, [[0.1, 0.2]]), "1 numbers"),
        (lambda: magnons(SPIRAL, [0.1], spin=0), "positive length"),
        (lambda: magnons(Material("test", chain(), [1.0], ising=True), [0.1]), "only point up"),
        (lambda: magnons(Material("test", chain(), [0.0]), [0.1]), "needs an order"),
        (
            lambda: magnons(Material("test", square(), [1.0], 1.0, 0.1, dmi=[1.0]), [0.1, 0.1]),
            "changes the spiral",
        ),
        (
            lambda: magnons(Material("test", cubic(), [1.0], dmi=[0.02], dmi_axis="bulk"), RANDOM),
            "too long",
        ),
        (
            lambda: quantum_temperatures(simulate(gadolinium(), 100, 1.0, size=2, steps=8)),
            "without a field",
        ),
        (
            lambda: quantum_temperatures(
                simulate(Material("test", square(), [1.0]), 1.0, size=2, steps=8)
            ),
            "easy axis",
        ),
    ],
)
def test_errors(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()


def components(spin):
    """Matrices of the three components of a quantum spin."""
    heights = np.arange(spin, -spin - 1, -1)
    raising = np.diag(np.sqrt(spin * (spin + 1) - heights[1:] * (heights[1:] + 1)), 1)
    return np.array([(raising + raising.T) / 2, (raising - raising.T) / 2j, np.diag(heights)])


@pytest.mark.parametrize(
    ("bond", "easy"),
    [
        (np.eye(3), (0, 0)),
        (-np.eye(3), (0, 0)),
        (np.array([[1, 0.6, 0], [-0.6, 1, 0], [0, 0, 0.3]]), (0, 0)),
        (np.eye(3), (0.8, 0.8)),
        (np.zeros((3, 3)), (1.0, -1.0)),
    ],
)
def test_the_quantum_weight_of_two_spins(bond, easy):
    # The logarithm of the exact quantum sum, without the classical one, is the mean of the change
    # of the weight. The rest falls with the square of S (S + 1).
    spin, beta = 8, 1.0
    square = spin * (spin + 1)
    parts, one = components(spin), np.eye(2 * spin + 1)
    quantum_sum = -np.einsum("ab,aij,bkl->ikjl", bond, parts, parts) / square
    quantum_sum = quantum_sum.reshape(len(one) ** 2, -1)
    crystal = (parts[2] @ parts[2] / square - one / 3).real
    quantum_sum = quantum_sum - easy[0] * np.kron(crystal, one) - easy[1] * np.kron(one, crystal)
    levels = np.linalg.eigvalsh(quantum_sum)
    exact = np.log(np.exp(-beta * levels).mean())

    heights, sizes = np.polynomial.legendre.leggauss(16)
    vector = np.array([bond[1, 2], bond[2, 0], bond[0, 1]])
    table = (
        np.array([[1], [0]]), np.full((2, 1), bond[0, 0]), np.full((2, 1), bond[2, 2]),
        np.array([[vector], [-vector]]),
    )  # fmt: skip
    strength = np.array(easy) * np.sqrt(1 - 0.75 / square)
    roots = np.full(2, 1 / square**0.5)
    total = change = 0.0
    for (z, dz), (w, dw) in product(zip(heights, sizes, strict=True), repeat=2):
        for angle in 2 * np.pi * np.arange(16) / 16:
            flat = np.sqrt(1 - w * w)
            spins = np.array(
                [[np.sqrt(1 - z * z), 0, z], [flat * np.cos(angle), flat * np.sin(angle), w]]
            )
            energy = -spins[0] @ bond @ spins[1] - strength @ (spins[:, 2] ** 2 - 1 / 3)
            weight = dz * dw / 64 * np.exp(-beta * energy)
            total += weight
            change += weight * _kernels.quantum_weight(spins, *table, strength, roots, beta)
    difference = square * (exact - np.log(total))
    assert abs(difference) > 0.003
    assert square * change / total == pytest.approx(difference, rel=0.03)


def test_critical_temperature_of_quantum_spins():
    # Series of Oitmaa and Zheng, Journal of Physics: Condensed Matter 16, 8653 (2004), table 6.
    found = {}
    for sign, exact in ((1, 1.2994), (-1, 1.3676)):
        model = Material("test", cubic(), [sign * BOLTZMANN])
        run = curie_temperature(model, size=6, steps=1500, spin=1, seed=1)
        found[sign] = run.temperature / 2
        assert run.classical / 2 == pytest.approx(1.4429, rel=0.01)
        assert run.error / 2 < 0.01
        assert found[sign] == pytest.approx(exact, rel=0.02)
    assert found[1] < found[-1]


def test_long_quantum_spins_are_classical():
    model = Material("test", cubic(), [BOLTZMANN])
    run = curie_temperature(model, size=4, steps=400, spin=1000, seed=1)
    assert run.temperature == pytest.approx(run.classical, rel=1e-5)
    assert run.temperature == pytest.approx(1.443, rel=0.02)


def test_each_kind_has_its_length():
    garnet = yttrium_iron_garnet()
    kinds = sorted(set(garnet.crystal.kinds))
    longer = quantum._longer(garnet, np.where(np.array(garnet.crystal.kinds) == kinds[0], 1, 2.5))
    factors = np.where(np.array(garnet.crystal.kinds) == kinds[0], 2**0.5, 1.4**0.5)
    for one, other in zip(garnet.bonds, longer.bonds, strict=True):
        assert other.exchange == pytest.approx(one.exchange * factors[one.start] * factors[one.end])
    np.testing.assert_allclose(longer.moments, garnet.moments * factors)
