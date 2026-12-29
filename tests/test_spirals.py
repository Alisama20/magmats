"""Compare spirals and skyrmions with exact results."""

from pathlib import Path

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
    film,
    ground_state,
    honeycomb,
    palladium_iron_iridium,
    read_tb2j,
    simulate,
    square,
    topological_charge,
    triangular,
)

DATA = Path(__file__).parent.parent / "examples" / "data"
THIRDS = Material("120 degrees", triangular(), [-1.0])
STACKED = Material(
    "stacked triangles",
    Crystal(((1, 0, 0), (-0.5, 0.75**0.5, 0), (0, 0, 1.2))),
    {("", "", 1.0): -BOLTZMANN, ("", "", 1.2): -BOLTZMANN},
)


def turning(exchange, twist, **options):
    """Chain where each spin makes the angle arctan(D/J) with the next one."""
    return Material("turning", chain(), [exchange], dmi=[twist], dmi_axis="bulk", **options)


def skyrmion(crystal, size, centre=-1.0, turns=1):
    """One round skyrmion in the middle of a block."""
    cells = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1)
    atoms = np.array(crystal.positions)[:, :2]
    where = (cells[:, :, None] + atoms).reshape(-1, 2) - size / 2 + 0.01
    x, y = (where @ np.array(crystal.vectors)[:, :2]).T
    radius, angle = np.hypot(x, y), turns * np.arctan2(y, x)
    tilt = np.pi * np.clip(1 - radius / (size / 3), 0, 1)
    side = np.sin(tilt)
    return np.stack([side * np.cos(angle), side * np.sin(angle), -centre * np.cos(tilt)], axis=1)


def test_a_chain_with_two_exchanges():
    # The angle between two spins has the cosine -J1 / (4 J2).
    order = Material("test", chain(2.0), [1.0, -0.8]).order
    turn = np.arccos(1 / 3.2) / (2 * np.pi)
    assert order.name == "spiral"
    assert min(order.waves[0][0], 1 - order.waves[0][0]) == pytest.approx(turn, abs=1e-6)
    assert order.period == pytest.approx(2 / turn, rel=1e-5)


@pytest.mark.parametrize("twist", [0.02, 0.3, -1.0, 5.0])
def test_a_chain_with_a_vector(twist):
    material = turning(1.0, twist)
    period = 2 * np.pi / np.arctan(abs(twist))
    assert material.order.period == pytest.approx(period, rel=1e-4)
    assert material.mean_field == pytest.approx(2 / 3 * np.hypot(1, twist) / BOLTZMANN)


def test_a_long_spiral_in_three_directions():
    # For a small D the length is 2 pi J / D cells in any direction.
    material = Material("test", cubic(), [1.0], dmi=[0.05], dmi_axis="bulk")
    assert material.order.name == "spiral"
    assert material.order.period == pytest.approx(2 * np.pi / 0.05, rel=2e-3)


def test_vectors_at_an_interface():
    bonds = Material("test", square(), [1.0], dmi=[0.2]).bonds
    vectors = {bond.cell: bond.dmi for bond in bonds} | {
        b.reverse.cell: b.reverse.dmi for b in bonds
    }
    np.testing.assert_allclose(vectors[1, 0], (0, 0.2, 0), atol=1e-12)
    np.testing.assert_allclose(vectors[0, 1], (-0.2, 0, 0), atol=1e-12)
    np.testing.assert_allclose(vectors[-1, 0], (0, -0.2, 0), atol=1e-12)


def test_the_vectors_do_not_need_exchange():
    with_shells = Material("test", triangular(), [1.0], dmi=[0.0, 0.3])
    assert len(with_shells.bonds) == 6
    assert sum(bond.exchange != 0 for bond in with_shells.bonds) == 3
    assert with_shells.scaled(2).mean_field == pytest.approx(2 * with_shells.mean_field)
    listed = Material("test", triangular(), with_shells.bonds)
    assert listed.scaled(2).mean_field == pytest.approx(2 * with_shells.mean_field)


@pytest.mark.parametrize("sign", [1, -1])
def test_an_anisotropy_ends_a_long_spiral(sign):
    # In a continuum the limit is D = 4 sqrt(A K) / pi, and here the stiffness A is J / 2.
    limit = 4 / np.pi * np.sqrt(0.01 / 2)
    crystal = Crystal(((1.0, 0, 0), (0, 1, 0)))
    for factor, name in ((0.98, "ferromagnet"), (1.02, "spiral")):
        material = Material("test", crystal, [1.0], 1.0, sign * 0.01, dmi=[factor * limit])
        assert material.order.name == name


def test_the_limit_of_the_anisotropy_agrees_with_the_energies():
    # Below the limit, a turn in a chain costs energy. Above it, the turn gives energy.
    limit = 4 / np.pi * np.sqrt(0.01 / 2)
    x = np.arange(200) - 99.5
    angle = 4 * np.arctan(np.exp(x / np.sqrt(0.5 / 0.01)))
    for factor, sign in ((0.95, 1), (1.05, -1)):
        wide = Material("test", square(), [1.0], 1.0, 0.01, dmi=[factor * limit])
        half = angle / 2
        spins = np.stack([np.sin(half), 0 * half, np.cos(half)], axis=1)
        # Two walls of the same hand make one turn.
        spins = np.concatenate([spins, -spins])
        spins = np.repeat(spins[:, None], 2, axis=1).reshape(-1, 3)
        best = min(
            ground_state(wide, size=(400, 2), steps=0, copies=1, start=spins * [hand, 1, 1]).energy
            for hand in (1, -1)
        )
        assert np.sign(best - (-2 - 0.01)) == sign


def test_axial_exchange_and_spirals():
    # The spins of the triangle turn in a plane with the axis z, or in the layer.
    for axial, energy in ((0.5, -1.5), (1.0, -1.5)):
        material = Material("test", triangular(), [-1.0], axial=axial)
        assert ground_state(material, size=6, steps=300, seed=1).energy == pytest.approx(energy)
    easy = Material("test", triangular(), [-1.0], axial=1.2)
    assert easy.order.name == "spiral"
    assert ground_state(easy, size=6, steps=300, seed=1).energy < -1.5


def test_the_block_fits_the_spiral():
    assert THIRDS.block(4) == (6, 6)
    assert STACKED.block(6) == (6, 6, 6)
    assert Material("test", cubic(), [-1.0]).block(5) == (6, 6, 6)
    assert Material("test", cubic(), [1.0]).block(5) == (5, 5, 5)
    (cells,) = turning(1.0, 0.3).block(20)
    assert cells % 21.558 == pytest.approx(0, abs=0.6) or cells == 22


def test_the_order_of_a_cold_spiral():
    for material, size in ((THIRDS, 6), (turning(1.0, 1.0), 16), (STACKED, 6)):
        cold = simulate(material, material.mean_field / 1000, size=size, steps=16, copies=1, seed=1)
        assert cold.order[()] == pytest.approx(1, abs=0.01)
        assert cold.magnetization < 0.05
        hot = simulate(material, 10 * material.mean_field, size=size, steps=64, copies=1, seed=1)
        assert hot.order < 0.5
        with pytest.raises(ValueError, match="spiral"):
            _ = cold.sublattices


def test_a_warm_chain_with_a_vector():
    # In axes that turn with the spiral, the exchange is sqrt(J^2 + D^2) across the chain and J
    # along it. The largest eigenvalue of the matrix of transfer gives the free energy.
    exchange, temperature, step = 1.0, 0.6, 1e-4
    nodes, weights = np.polynomial.legendre.leggauss(48)
    side = np.sqrt(1 - nodes**2)

    def logarithm(beta):
        across = beta * np.hypot(exchange, exchange) * np.outer(side, side)
        matrix = np.exp(beta * exchange * np.outer(nodes, nodes)) * np.i0(across)
        half = np.sqrt(weights)
        return np.log(np.linalg.eigvalsh(matrix * np.outer(half, half))[-1])

    beta = 1 / temperature
    exact = -(logarithm(beta + step) - logarithm(beta - step)) / (2 * step)
    material = turning(exchange, exchange)
    for rule in ("heat bath", "metropolis"):
        run = simulate(material, temperature / BOLTZMANN, size=64, steps=20_000, rule=rule, seed=3)
        assert run.energy_error < 2e-3
        assert abs(run.energy - exact) < 4 * run.energy_error


def test_the_energy_of_the_steps_has_the_vectors():
    material = Material("test", square(), [1.0], 1.5, 0.1, dmi=[1.0])
    size = 8
    run = simulate(material, 5.0, 0.7, size=size, steps=300, copies=1, seed=6)
    spins = run.spins[0].reshape(size, size, 3)
    # The vector goes from one spin to the next one, and turns with the bond.
    right, up = np.roll(spins, -1, axis=0), np.roll(spins, -1, axis=1)
    energy = -(spins * right).sum() - (spins * up).sum()
    energy -= np.cross(spins, right)[..., 1].sum() - np.cross(spins, up)[..., 0].sum()
    energy -= 0.1 * (spins[..., 2] ** 2).sum() + 0.7 * 1.5 * MAGNETON * spins[..., 2].sum()
    assert run.steps[0, -1, 0] * BOLTZMANN == pytest.approx(energy, rel=1e-9)


def test_neel_temperature_of_stacked_triangles():
    # V. T. Ngo and H. T. Diep, Physical Review E 78, 031119 (2008), have 0.957.
    found = curie_temperature(STACKED, size=6, steps=1500, seed=2)
    assert found.sizes == (6, 12)
    assert found.temperature == pytest.approx(0.957, abs=0.02)


def test_a_block_with_other_sides_for_the_curie_temperature():
    # The spins turn a fifth of a circle along one direction.
    crystal = Crystal(((1, 0, 0), (0, 1, 0), (0, 0, 1.1)))
    twist = np.tan(2 * np.pi / 5)
    lengths = {("", "", 1.0): BOLTZMANN, ("", "", 1.1): BOLTZMANN}
    plain = Material("test", crystal, lengths)
    bonds = [
        bond._replace(dmi=(0.0, 0.0, twist * BOLTZMANN)) if bond.cell[2] else bond
        for bond in plain.bonds
    ]
    material = Material("test", crystal, bonds)
    found = curie_temperature(material, steps=300, copies=2, seed=1)
    assert found.sizes[1] == tuple(2 * n for n in found.sizes[0])
    assert found.sizes[0][2] % 5 == 0
    assert 1.44 < found.temperature < material.mean_field


def test_ground_states_with_exact_energy():
    assert ground_state(THIRDS, size=6, seed=1).energy == pytest.approx(-1.5)
    found = ground_state(turning(1.0, 1.0), size=16, copies=2, seed=1)
    assert found.energy == pytest.approx(-(2**0.5))
    assert found.energies.shape == (3,)
    # A field turns the spins of an antiferromagnet to it, and the moment is linear.
    opposite = Material("test", square(), [-1.0], 2.0)
    field = 8 / (2 * MAGNETON) / 2
    assert ground_state(opposite, field, seed=1).magnetization == pytest.approx(1.0, abs=1e-5)
    # Up and down spins, and spins that cannot leave the layer.
    up = ground_state(Material("test", cubic(), [1.0], ising=True), 0.5, size=4, seed=1)
    assert (up.energy, up.magnetization) == pytest.approx((-3 - 0.5 * MAGNETON, 1.0))
    flat = ground_state(Material("test", square(), [1.0], 1.0, -0.2), size=6, seed=1)
    assert flat.energy == pytest.approx(-2)
    assert np.abs(flat.spins[:, 2]).max() < 1e-4


@pytest.mark.parametrize(
    ("material", "field"),
    [
        (turning(1.0, 1.0, anisotropy=0.1), 0.0),
        (turning(1.0, 1.0, anisotropy=-0.1), 2.0),
        (Material("test", chain(), [1.0], ising=True), 0.5),
        (Material("test", chain(), [0.0], dmi=[0.0]), 0.0),
    ],
)
def test_the_compiled_code_does_the_same_as_python(material, field, monkeypatch):
    start = np.tile([[0.0, 0, 1], [0, 0, -1]], (4, 1))
    options = {"size": 8, "steps": 5, "copies": 1, "start": start, "seed": 4}
    if material.order.name == "none":
        options["steps"] = 0
    compiled = ground_state(material, field, **options)
    for name, function in list(vars(_kernels).items()):
        if hasattr(function, "py_func"):
            monkeypatch.setattr(_kernels, name, function.py_func)
    python = ground_state(material, field, **options)
    assert python.energy == pytest.approx(compiled.energy, abs=1e-9)
    np.testing.assert_allclose(python.spins, compiled.spins, atol=1e-6)


def test_free_spins_relax_to_the_field():
    free = Material("test", chain(), [0.0])
    start = np.tile([1.0, 0, 0], (4, 1))
    assert ground_state(free, 1.0, size=4, steps=0, start=start).magnetization == pytest.approx(1)
    assert ground_state(free, 0.0, size=4, steps=0, start=start).energy == 0


def test_places_of_the_atoms():
    found = ground_state(Material("test", honeycomb(2.0), [1.0]), size=(2, 3), steps=10, seed=1)
    assert found.shape == (2, 3)
    assert found.places.shape == found.spins.shape == (12, 3)
    distances = np.linalg.norm(found.places[:, None] - found.places, axis=-1)
    assert np.sort(distances[0])[1] == pytest.approx(2 / 3**0.5)


@pytest.mark.parametrize("make", [square, triangular, honeycomb])
@pytest.mark.parametrize("centre", [-1.0, 1.0])
def test_the_charge_of_a_skyrmion(make, centre):
    crystal = make()
    material, size = Material("test", crystal, [1.0]), 16
    one = skyrmion(crystal, size, centre)
    assert topological_charge(material, one, size) == pytest.approx(centre)
    other = skyrmion(crystal, size, centre, turns=-1)
    both = topological_charge(material, np.stack([one, other]), size)
    np.testing.assert_allclose(both, [centre, -centre], atol=1e-9)
    up = np.tile([0.0, 0, 1], (len(one), 1))
    assert topological_charge(material, up, (size, size)) == pytest.approx(0)


def test_the_charge_of_a_film_is_the_mean_of_its_layers():
    layers = film(Material("test", cubic(), [1.0], dmi=[0.1], dmi_axis="bulk"), 2)
    assert layers.twisted
    assert max(abs(bond.dmi[2]) for bond in layers.bonds) == pytest.approx(0.1)
    one = skyrmion(square(), 12)
    up = np.tile([0.0, 0, 1], (len(one), 1))
    spins = np.stack([one, up], axis=1).reshape(-1, 3)
    assert topological_charge(layers, spins, 12) == pytest.approx(-0.5)


def test_skyrmions_in_a_field():
    # Between the spiral and the ferromagnet, a lattice of skyrmions has the least energy.
    material = palladium_iron_iridium()
    assert material.order.name == "spiral"
    # The paper has 4.5 nm.
    assert 44 < material.order.period < 48
    size = material.block(30)[0]
    found = ground_state(material, 2.3, size=size, steps=1500, copies=8, seed=1)
    assert found.charge == pytest.approx(round(found.charge))
    assert found.charge <= -1
    assert found.energy < ferromagnet(material, 2.3)
    # Without a field, the perfect spiral has less energy than the cold copies with defects.
    free = ground_state(material, size=size, steps=20, copies=2, seed=1)
    assert free.energy == free.energies[-1] < free.energies[:-1].min()
    assert free.charge == pytest.approx(0)
    strong = ground_state(material, 8.0, size=size, steps=1500, copies=8, seed=1)
    assert strong.energy == pytest.approx(ferromagnet(material, 8.0))
    assert strong.charge == pytest.approx(0)


def ferromagnet(material, field):
    """Energy of an atom if all the spins point to the field."""
    exchange = sum(bond.exchange for bond in material.bonds)
    return -exchange - material.anisotropy - field * material.moment * MAGNETON


def test_vectors_of_tb2j():
    material = read_tb2j(DATA / "BiFeO3.out", dmi=True)
    assert material.twisted
    longest = max(np.linalg.norm(bond.dmi) for bond in material.bonds)
    # The file has 0.1580, 0.0931 and 0.3252 meV for the first bond, and each pair twice.
    assert longest == pytest.approx(2 * np.linalg.norm([0.1580, 0.0931, 0.3252]), rel=0.02)
    assert not read_tb2j(DATA / "BiFeO3.out").twisted
    # The spiral is in the plane across the axis (1, 1, 1), as in the measurements.
    wave = np.array(material.order.waves[0])
    assert (wave - np.round(wave)).sum() == pytest.approx(0, abs=1e-4)


def test_a_file_without_vectors(tmp_path):
    text = (DATA / "BiFeO3.out").read_text(encoding="utf8")
    path = tmp_path / "exchange.out"
    path.write_text(text.replace("DMI: (", "other: (", 1), encoding="utf8")
    with pytest.raises(ValueError, match="without Dzyaloshinskii"):
        read_tb2j(path, dmi=True)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: turning(1.0, 0.3, ising=True), "no Dzyaloshinskii"),
        (lambda: turning(1.0, np.nan), "has to be a number"),
        (lambda: Material("test", chain(), [1.0], dmi=[1.0], dmi_axis="other"), "dmi_axis"),
        (lambda: simulate(turning(1.0, 1.0), 5, size=8, clusters=0.5), "no clusters"),
        (lambda: simulate(THIRDS, 5, size=4), r"\(6, 6\) works"),
        (lambda: ground_state(THIRDS, np.inf), "field"),
        (lambda: ground_state(THIRDS, steps=-1), "steps"),
        (lambda: ground_state(Material("test", chain(), [0.0])), "nothing to cool"),
        (lambda: ground_state(THIRDS, size=6, start=np.ones(3)), "unit vectors"),
        (lambda: topological_charge(STACKED, np.zeros((1, 3)), 1), "needs a layer"),
        (lambda: topological_charge(THIRDS, np.zeros((4, 3)), 3), "fit together"),
    ],
)
def test_errors(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()
