"""Compiled loops of the Monte Carlo simulation.

The energy is in kelvin, and each spin is a unit vector. An Ising spin has only the component z.
"""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _local_field(spins, i, neighbours, planar, axial, field):
    """Field on a spin from its neighbours and from outside."""
    x = y = 0.0
    z = field
    for k in range(neighbours.shape[1]):
        j = neighbours[i, k]
        x += planar[k] * spins[j, 0]
        y += planar[k] * spins[j, 1]
        z += axial[k] * spins[j, 2]
    return x, y, z


@njit(cache=True)
def _random_direction(ising, uniaxial):
    """Direction of a reflection that does not change the energy of a uniaxial crystal."""
    if ising or (uniaxial and np.random.random() < 0.5):
        return 0.0, 0.0, 1.0
    angle = 2 * np.pi * np.random.random()
    z = 0.0 if uniaxial else 2 * np.random.random() - 1
    r = np.sqrt(1 - z * z)
    return r * np.cos(angle), r * np.sin(angle), z


@njit(cache=True)
def _heat_bath(spins, neighbours, planar, axial, anisotropy, field, beta, ising, change):
    """Give each spin a new direction with its probability at this temperature."""
    for i in range(len(spins)):
        x, y, z = _local_field(spins, i, neighbours, planar, axial, field)
        sx, sy, sz = spins[i]
        if ising:
            new = 1.0 if np.random.random() * (1 + np.exp(-2 * beta * z)) < 1 else -1.0
            change[0] -= z * (new - sz)
            change[3] += new - sz
            spins[i, 2] = new
            continue
        size = np.sqrt(x * x + y * y + z * z)
        a = beta * size
        u = np.random.random()
        if a > 1e-8:
            c = 1 + np.log(u + (1 - u) * np.exp(-2 * a)) / a
            c = min(1.0, max(-1.0, c))
            ex, ey, ez = x / size, y / size, z / size
        else:
            c = 2 * u - 1
            ex, ey, ez = 0.0, 0.0, 1.0
        r = np.sqrt(1 - c * c)
        angle = 2 * np.pi * np.random.random()
        p, q = r * np.cos(angle), r * np.sin(angle)
        # Two directions that are perpendicular to the field.
        side = np.sqrt(ex * ex + ey * ey)
        if side > 1e-8:
            ux, uy = -ey / side, ex / side
        else:
            ux, uy = 1.0, 0.0
        vx, vy, vz = -ez * uy, ez * ux, ex * uy - ey * ux
        nx, ny, nz = c * ex + p * ux + q * vx, c * ey + p * uy + q * vy, c * ez + q * vz
        crystal = -anisotropy * (nz * nz - sz * sz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change[0] += crystal - x * (nx - sx) - y * (ny - sy) - z * (nz - sz)
        change[1] += nx - sx
        change[2] += ny - sy
        change[3] += nz - sz
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz


@njit(cache=True)
def _metropolis(spins, neighbours, planar, axial, anisotropy, field, beta, ising, change):
    """Propose a new direction for each spin, and accept it with the rule of Metropolis."""
    for i in range(len(spins)):
        x, y, z = _local_field(spins, i, neighbours, planar, axial, field)
        sx, sy, sz = spins[i]
        if ising:
            nx, ny, nz = 0.0, 0.0, -sz
        else:
            nx, ny, nz = _random_direction(False, False)
        cost = -anisotropy * (nz * nz - sz * sz)
        cost -= x * (nx - sx) + y * (ny - sy) + z * (nz - sz)
        if cost > 0 and np.random.random() >= np.exp(-beta * cost):
            continue
        change[0] += cost
        change[1] += nx - sx
        change[2] += ny - sy
        change[3] += nz - sz
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz


@njit(cache=True)
def _reflect(spins, neighbours, planar, axial, anisotropy, field, beta, change):
    """Turn each spin half a circle around its field, which costs no exchange energy."""
    for i in range(len(spins)):
        x, y, z = _local_field(spins, i, neighbours, planar, axial, field)
        size = x * x + y * y + z * z
        if size < 1e-12:
            continue
        sx, sy, sz = spins[i]
        c = 2 * (x * sx + y * sy + z * sz) / size
        nx, ny, nz = c * x - sx, c * y - sy, c * z - sz
        crystal = -anisotropy * (nz * nz - sz * sz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change[0] += crystal
        change[1] += nx - sx
        change[2] += ny - sy
        change[3] += nz - sz
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz


@njit(cache=True)
def _cluster(
    spins, neighbours, planar, axial, beta, ising, uniaxial, stack, turn, now, change
):  # fmt: skip
    """Reflect one cluster of Wolff. It is only valid without a field.

    ``turn`` has the number of the last cluster of each spin, and ``now`` is the one of this.
    """
    rx, ry, rz = _random_direction(ising, uniaxial)
    stack[0] = np.random.randint(len(spins))
    turn[stack[0]] = now
    waiting, size = 1, 0
    while waiting:
        waiting -= 1
        size += 1
        i = stack[waiting]
        a = rx * spins[i, 0] + ry * spins[i, 1] + rz * spins[i, 2]
        total = 0.0
        for k in range(neighbours.shape[1]):
            j = neighbours[i, k]
            b = planar[k] * (rx * spins[j, 0] + ry * spins[j, 1]) + axial[k] * rz * spins[j, 2]
            total += b
            if a * b <= 0 or turn[j] == now:
                continue
            # The probability is less than its exponent, so most times there is no exponential.
            u, x = np.random.random(), 2 * beta * a * b
            if u < x and u < 1 - np.exp(-x):
                turn[j] = now
                stack[waiting] = j
                waiting += 1
        # The spins turn one by one, so the sum of these changes is the energy of the cluster.
        change[0] += 2 * a * total
        spins[i, 0] -= 2 * a * rx
        spins[i, 1] -= 2 * a * ry
        spins[i, 2] -= 2 * a * rz
        change[1] -= 2 * a * rx
        change[2] -= 2 * a * ry
        change[3] -= 2 * a * rz
    return size


@njit(cache=True)
def totals(spins, neighbours, planar, axial, anisotropy, field):
    """Energy and moment of all the spins."""
    out = np.zeros(4)
    for i in range(len(spins)):
        x, y, z = _local_field(spins, i, neighbours, planar, axial, 0.0)
        sx, sy, sz = spins[i]
        out[0] -= 0.5 * (x * sx + y * sy + z * sz) + field * sz + anisotropy * sz * sz
        out[1] += sx
        out[2] += sy
        out[3] += sz
    return out


@njit(cache=True, parallel=True)
def run(
    spins, neighbours, planar, axial, anisotropy, fields, temperatures, ising, rule, turns,
    clusters, warm, steps, seeds, series,
):  # fmt: skip
    """Simulate each copy at its temperature and field, and save its energy and moment."""
    uniaxial = anisotropy != 0 or np.any(planar != axial)
    for r in prange(len(temperatures)):
        np.random.seed(seeds[r])
        own = spins[r]
        beta, field = 1 / temperatures[r], fields[r]
        stack = np.empty(len(own), dtype=np.int64)
        turn = np.zeros(len(own), dtype=np.int64)
        now = totals(own, neighbours, planar, axial, anisotropy, field)
        args = (neighbours, planar, axial, anisotropy, field, beta)
        # The number of clusters in a step comes from the first half of the warming, and then it
        # is constant. To stop at a number of spins instead would favour the large clusters.
        count, turned, seen = 1, 0, 0
        for step in range(warm + steps):
            if rule == 0:
                _heat_bath(own, *args, ising, now)
            else:
                _metropolis(own, *args, ising, now)
            if not ising:
                for _ in range(turns):
                    _reflect(own, *args, now)
            if field == 0 and clusters:
                for _ in range(count):
                    seen += 1
                    turned += _cluster(
                        own, neighbours, planar, axial, beta, ising, uniaxial, stack, turn, seen,
                        now,
                    )  # fmt: skip
                if step < warm // 2:
                    count = max(1, int(clusters * len(own) * seen / turned))
            if step >= warm:
                series[r, step - warm] = now
