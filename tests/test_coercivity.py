import numpy as np
import pytest
from scipy.optimize import brentq

from magmats import HardMagnet, _kernels, coercive_field, coercivity, rare_earth_magnet
from magmats.coercivity import _Corner, _corner, _cube_field, _demagnetization, _Phase

NEODYMIUM = _Phase(1.61, 7.7, np.array([4.3, 0.0, 0.0]))
FIELD = 2 * 4.3 * 0.4 * np.pi / 1.61  # anisotropy field in tesla


def without_own_field(corner):
    corner.factors = np.zeros_like(corner.factors)
    corner.outside = np.zeros_like(corner.outside)
    corner.free = np.ones_like(corner.free)
    return corner


def random_spins(corner, seed=1):
    spins = np.random.default_rng(seed).normal(size=(*corner.saturation.shape, 3))
    return spins / np.linalg.norm(spins, axis=-1, keepdims=True)


def test_published_grain():
    # J. Fischbacher et al. (2017): 5.29 T without heat, 3.94 T with heat, and a nucleus of
    # (4.38 nm)^3 in a cube of 40 nm.
    magnet = HardMagnet([300], [1.61], [4.3], [7.7])
    found = coercive_field(magnet, size=40, angle=1)
    np.testing.assert_allclose(found.static, 5.29, rtol=0.03)
    np.testing.assert_allclose(found.field, 3.94, rtol=0.04)
    np.testing.assert_allclose(found.nucleus ** (1 / 3), 4.38, rtol=0.02)


@pytest.mark.parametrize("angle", [1, 10, 40])
def test_uniform_grain_of_stoner_and_wohlfarth(angle):
    corner = without_own_field(_Corner(5.0, 5, 1.0, [(0.0, NEODYMIUM)], angle))
    tilt = np.radians(angle)
    exact = (np.cos(tilt) ** (2 / 3) + np.sin(tilt) ** (2 / 3)) ** -1.5
    assert corner.static(0.003) / FIELD == pytest.approx(exact, rel=0.006)


def test_layer_without_anisotropy():
    # A flat soft layer over a thick hard one: k tan(k t) = q, from the linear equations.
    thickness = 1.0

    def balance(field):
        push = field * NEODYMIUM.saturation / (0.4 * np.pi)
        inside = np.sqrt(push / (2 * NEODYMIUM.stiffness))
        outside = np.sqrt((2 * 4.3 - push) / (2 * NEODYMIUM.stiffness))
        return inside * np.sin(inside * thickness) - outside * np.cos(inside * thickness)

    # The field of the program is not exactly along the axis, and here the turn is almost uniform,
    # so I take the factor of a uniform grain.
    tilt = np.radians(0.2)
    exact = brentq(balance, 0.1, FIELD - 1e-6)
    exact *= (np.cos(tilt) ** (2 / 3) + np.sin(tilt) ** (2 / 3)) ** -1.5
    corner = without_own_field(_Corner(12.0, 24, 0.5, [(0.0, NEODYMIUM)], 0.2))
    corner.anisotropy[:2] = 0
    assert corner.static(0.005) == pytest.approx(exact, rel=0.015)


def test_field_of_a_uniform_cube():
    cells = 12
    corner = _Corner(12.0, cells, 1.0, [(0.0, _Phase(1.0, 7.7, np.array([4.3, 0, 0])))], 1.0)
    exact = _cube_field(np.arange(cells) + 0.5, 0.0, 12.0)
    for axis in range(3):
        spins = np.zeros((cells, cells, cells, 3))
        spins[..., axis] = 1
        own = corner.own_field(spins)
        np.testing.assert_allclose(own[3:9, 3:9, 3:9], exact[3:9, 3:9, 3:9, :, axis], atol=2e-3)
        # A cube has a mean factor of one third, by symmetry.
        assert own[..., axis].mean() == pytest.approx(-1 / 3, abs=1e-6)
    np.testing.assert_allclose(np.trace(exact, axis1=-2, axis2=-1), -1, atol=1e-9)


def test_only_the_corner_of_a_large_grain_has_cells():
    whole = _Corner(12.0, 12, 1.0, [(0.0, NEODYMIUM)], 1.0)
    part = _Corner(12.0, 6, 1.0, [(0.0, NEODYMIUM)], 1.0)
    up = np.array([0.0, 0.0, 1.0])
    inside = part.own_field(np.broadcast_to(up, (6, 6, 6, 3))) + part.outside @ up
    around = whole.own_field(np.broadcast_to(up, (12, 12, 12, 3)))[:6, :6, :6]
    np.testing.assert_allclose(inside[:4, :4, :4], around[:4, :4, :4], atol=3e-3)


def test_slope_of_the_energy():
    corner = _Corner(
        500.0,
        6,
        1.0,
        [(1.5, _Phase(1.2, 8.0, np.zeros(3))), (0.0, _Phase(1.6, 7.0, np.ones(3)))],
        5,
    )
    applied = 2 * corner.direction + corner.outside @ np.array([0.0, 0.0, 1.0])
    spins = random_spins(corner)
    change = 1e-5 * random_spins(corner, 2)
    # The spins stay on the sphere.
    ends = [spins + sign * change for sign in (1, -1)]
    ends = [end / np.linalg.norm(end, axis=-1, keepdims=True) for end in ends]
    slope = corner.energy(spins, applied)[1]
    up, down = (corner.energy(end, applied)[0] for end in ends)
    assert up - down == pytest.approx(np.sum(slope * (ends[0] - ends[1])), rel=1e-6)


def test_barrier_falls_with_the_moment_of_the_nucleus():
    corner = _corner(40.0, [(0.0, NEODYMIUM)], 1.0)
    energies, slopes = np.transpose([corner.barrier(field, 1e9) for field in (3.8, 3.9, 4.0)])
    assert np.all(np.diff(energies) < 0)
    assert (energies[2] - energies[0]) / 0.2 == pytest.approx(-slopes[1], rel=0.03)


def test_the_spring_does_not_change_the_barrier():
    material = _Phase(1.61, 7.7, np.array([4.0, 0.9, 0.0]))
    found = []
    for factor in (1, 0.1):
        corner = _corner(5000.0, [(0.0, material)], 10.0)
        corner.spring *= factor
        before = corner.spring
        found.append(corner.barrier(2.9, 1e9))
    assert corner.spring > before  # this one was too soft, and it changed by itself
    np.testing.assert_allclose(found[1], found[0], rtol=0.03)


def test_a_hard_shell_holds_a_small_soft_grain():
    core = _Phase(1.0, 1000.0, np.array([1.0, 0.0, 0.0]))
    shell = core._replace(anisotropy=np.array([10.0, 0.0, 0.0]))
    corner = _corner(4.0, [(0.5, shell), (0.0, core)], 45.0)
    mean = 10 - 9 * (3 / 4) ** 3  # MJ/m3, because all the grain turns together
    np.testing.assert_allclose(corner.static(0.002), 0.4 * np.pi * mean, rtol=0.01)


def test_the_inside_of_a_large_grain_turns_by_itself():
    result = coercive_field(HardMagnet([4], [1.61], [[4.0, 0.9]], [7.7]), angle=45)
    tilt = np.linspace(1e-4, np.pi / 2, 100001)
    torque = np.sin(2 * tilt) * (4.0 + 2 * 0.9 * np.sin(tilt) ** 2)
    whole = 0.4 * np.pi / 1.61 * np.max(torque / np.sin(tilt + np.pi / 4))
    np.testing.assert_allclose(result.field, whole, rtol=1e-3)
    assert result.field == result.static
    assert np.isinf(result.nucleus)


def test_a_large_grain_has_to_be_hard():
    magnet = HardMagnet([293, 400], [1.0, 1.0], [2.5, 0.75], [8.0, 6.0])  # 6.3 and 1.9 T
    result = coercive_field(magnet, skin=0.5)
    for values in (result.field, result.static, result.nucleus):
        np.testing.assert_array_equal(np.isfinite(values), [True, False])
    assert np.isfinite(coercive_field(magnet, size=10).field).all()


def test_barrier_of_a_soft_grain_with_any_spring():
    material = _Phase(1.5, 10.0, np.array([0.5, 0.0, 0.0]))
    found = []
    for factor in (1, 10):
        corner = _Corner(60.0, 12, 5.0, [(0.0, material)], 10.0)
        corner.spring *= factor
        found.append(corner.barrier(0.349, 1e9))
    np.testing.assert_allclose(found[1], found[0], rtol=0.02)


def test_barrier_with_two_states_for_the_same_moment():
    material = _Phase(1.61, 7.7, np.array([4.0, 0.9, 0.0]))
    corner = _corner(5000.0, [(0.0, material)], 45.0)
    usual = corner.spring
    energies = []
    for field in (3.2, 3.767):
        corner.nucleus = None
        energies.append(corner.barrier(field, 1e9)[0])
    assert corner.spring == usual
    assert np.all(np.diff(energies) < 0)
    assert energies[-1] > 0
    assert corner.barrier(4.0, 1e9) == (0, 0)  # here the whole crystal turns
    assert corner.static(0.01) < 4.0


def test_the_box_does_not_change_the_result(monkeypatch):
    magnet = HardMagnet([300], [1.61], [4.3], [7.7])
    whole = coercive_field(magnet, size=30)
    monkeypatch.setattr(coercivity, "_BOX", 13)
    part = coercive_field(magnet, size=30)
    np.testing.assert_allclose(part.field, whole.field, rtol=0.03)


def test_defects_shells_neighbors_and_time():
    magnet = rare_earth_magnet("Nd", 293)
    strong = rare_earth_magnet({"Nd": 0.7, "Dy": 0.3}, 293)
    clean = coercive_field(magnet, size=200)
    damaged = coercive_field(magnet, size=200, skin=1)
    covered = coercive_field(magnet, size=200, skin=1, shell=(strong, 3))
    surrounded = coercive_field(magnet, size=200, skin=1, neighbors=0.5)
    slow = coercive_field(magnet, size=200, skin=1, seconds=1e8)
    assert damaged.field < 0.9 * clean.field
    assert covered.field > 1.1 * damaged.field
    assert slow.field < 0.97 * damaged.field
    np.testing.assert_allclose(surrounded.field, damaged.field - magnet.saturation / 2)
    for found in (clean, damaged, covered):
        assert found.field < found.static < magnet.anisotropy_field


def test_several_temperatures():
    kelvin = [293, 423]
    magnet = rare_earth_magnet("Nd", kelvin)
    found = coercive_field(magnet, size=40)
    np.testing.assert_array_equal(found.temperatures, kelvin)
    assert found.field[1] < 0.7 * found.field[0]
    assert found.nucleus[1] > found.nucleus[0]
    alone = coercive_field(rare_earth_magnet("Nd", 423), size=40)
    np.testing.assert_allclose(alone.field[0], found.field[1])


def test_heat_turns_a_very_small_grain():
    magnet = HardMagnet([300], [1.61], [0.1], [7.7])
    assert coercive_field(magnet, size=5).field[0] == pytest.approx(0, abs=1e-3)


def test_constants_of_a_hard_magnet():
    magnet = HardMagnet([300, 400], [1.6, 1.4], [[4.0, 1.0], [2.0, 0.5]], [7.7, 6.0])
    np.testing.assert_array_equal(magnet.anisotropy, [[4, 1, 0], [2, 0.5, 0]])
    np.testing.assert_allclose(magnet.anisotropy_field, [2 * np.pi, 3.590392], rtol=1e-6)


def test_stiffness_of_a_rare_earth_magnet():
    # The value of J. Fischbacher et al. at 300 K, and the one of S. Bance et al. at 450 K.
    np.testing.assert_allclose(
        rare_earth_magnet("Nd", [300, 450]).stiffness, [7.7, 4.89], rtol=0.06
    )


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (([-300], [1.6], [4.0], [7.7]), "temperatures"),
        (([300], [np.nan], [4.0], [7.7]), "saturation"),
        (([300], [1.6], [4.0], [0.0]), "stiffness"),
        (([300], [1.6], [[1, 2, 3, 4]], [7.7]), "three constants"),
        (([300, 400], [1.6], [4.0], [7.7]), "each temperature"),
    ],
)
def test_wrong_constants(values, message):
    with pytest.raises(ValueError, match=message):
        HardMagnet(*values)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"size": 0}, "size"),
        ({"seconds": -1}, "seconds"),
        ({"seconds": 1e-12}, "too short"),
        ({"skin": -1}, "skin"),
        ({"neighbors": -1}, "neighbors"),
        ({"angle": 50}, "angle"),
        ({"size": 10, "skin": 5}, "do not fit"),
        ({"skin": 100}, "too thick"),
        ({"shell": (HardMagnet([300], [1.61], [4.3], [7.7]), 0)}, "thickness"),
        ({"shell": (HardMagnet([400], [1.61], [4.3], [7.7]), 2)}, "same temperatures"),
    ],
)
def test_wrong_input(options, message):
    with pytest.raises(ValueError, match=message):
        coercive_field(HardMagnet([300], [1.61], [4.3], [7.7]), **options)


def test_the_easy_direction_has_to_be_the_axis():
    with pytest.raises(ValueError, match="easy direction"):
        coercive_field(rare_earth_magnet("Er", 100))


def test_same_energy_without_the_compiler(monkeypatch):
    corner = _Corner(500.0, 4, 1.0, [(1.0, _Phase(1.2, 8.0, np.zeros(3))), (0.0, NEODYMIUM)], 5)
    spins = random_spins(corner)
    applied = corner.direction * 1.0
    compiled = corner.energy(spins, applied)
    for name in ("grain_energy", "grain_waves"):
        monkeypatch.setattr(_kernels, name, getattr(_kernels, name).py_func)
    plain = corner.energy(spins, applied)
    assert plain[0] == pytest.approx(compiled[0])
    np.testing.assert_allclose(plain[1], compiled[1])


def test_far_cells_are_dipoles():
    table = np.fft.irfftn(_demagnetization(20)[2], (40, 40, 40), axes=(0, 1, 2))
    # The factor along z of two cells at some distance along z, with the next term of the series.
    for distance in (11, 12, 13, 16):
        assert table[0, 0, distance] == pytest.approx(-1 / (2 * np.pi * distance**3), rel=2e-4)
