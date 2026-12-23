"""Compiled loops of the Monte Carlo simulation.

The energy is in kelvin, and each spin is a unit vector. An Ising spin has only the component z.
The atoms of a cell are together, so the atom ``i`` of the block is the atom ``i % cell`` of its
cell. The exchange, the anisotropy and the field have one row for each atom of the cell.
"""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _local_field(spins, i, c, neighbours, planar, axial, field):
    """Field on a spin, the atom ``c`` of its cell, from its neighbours and from outside."""
    x = y = 0.0
    z = field[c]
    for k in range(neighbours.shape[1]):
        j = neighbours[i, k]
        x += planar[c, k] * spins[j, 0]
        y += planar[c, k] * spins[j, 1]
        z += axial[c, k] * spins[j, 2]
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
def _heat_bath(spins, neighbours, planar, axial, anisotropy, field, beta, ising):
    """Give each spin a new direction with its probability at this temperature."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, i, c, neighbours, planar, axial, field)
        sx, sy, sz = spins[i]
        if ising:
            new = 1.0 if np.random.random() * (1 + np.exp(-2 * beta * z)) < 1 else -1.0
            change -= z * (new - sz)
            spins[i, 2] = new
            continue
        size = np.sqrt(x * x + y * y + z * z)
        a = beta * size
        u = np.random.random()
        if a > 1e-8:
            w = 1 + np.log(u + (1 - u) * np.exp(-2 * a)) / a
            w = min(1.0, max(-1.0, w))
            ex, ey, ez = x / size, y / size, z / size
        else:
            w = 2 * u - 1
            ex, ey, ez = 0.0, 0.0, 1.0
        r = np.sqrt(1 - w * w)
        angle = 2 * np.pi * np.random.random()
        p, q = r * np.cos(angle), r * np.sin(angle)
        # Two directions that are perpendicular to the field.
        side = np.sqrt(ex * ex + ey * ey)
        if side > 1e-8:
            ux, uy = -ey / side, ex / side
        else:
            ux, uy = 1.0, 0.0
        vx, vy, vz = -ez * uy, ez * ux, ex * uy - ey * ux
        nx, ny, nz = w * ex + p * ux + q * vx, w * ey + p * uy + q * vy, w * ez + q * vz
        crystal = -anisotropy[c] * (nz * nz - sz * sz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change += crystal - x * (nx - sx) - y * (ny - sy) - z * (nz - sz)
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz
    return change


@njit(cache=True)
def _metropolis(spins, neighbours, planar, axial, anisotropy, field, beta, ising):
    """Propose a new direction for each spin, and accept it with the rule of Metropolis."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, i, c, neighbours, planar, axial, field)
        sx, sy, sz = spins[i]
        if ising:
            nx, ny, nz = 0.0, 0.0, -sz
        else:
            nx, ny, nz = _random_direction(False, False)
        cost = -anisotropy[c] * (nz * nz - sz * sz)
        cost -= x * (nx - sx) + y * (ny - sy) + z * (nz - sz)
        if cost > 0 and np.random.random() >= np.exp(-beta * cost):
            continue
        change += cost
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz
    return change


@njit(cache=True)
def _reflect(spins, neighbours, planar, axial, anisotropy, field, beta):
    """Turn each spin half a circle around its field, which costs no exchange energy."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, i, c, neighbours, planar, axial, field)
        size = x * x + y * y + z * z
        if size < 1e-12:
            continue
        sx, sy, sz = spins[i]
        w = 2 * (x * sx + y * sy + z * sz) / size
        nx, ny, nz = w * x - sx, w * y - sy, w * z - sz
        crystal = -anisotropy[c] * (nz * nz - sz * sz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change += crystal
        spins[i, 0], spins[i, 1], spins[i, 2] = nx, ny, nz
    return change


@njit(cache=True)
def _cluster(spins, neighbours, planar, axial, beta, ising, uniaxial, stack, turn, now):
    """Reflect one cluster of Wolff. It is only valid without a field.

    It gives the change of the energy and the number of spins. ``turn`` has the number of the last
    cluster of each spin, and ``now`` is the one of this.
    """
    rx, ry, rz = _random_direction(ising, uniaxial)
    stack[0] = np.random.randint(len(spins))
    turn[stack[0]] = now
    waiting, size, change = 1, 0, 0.0
    while waiting:
        waiting -= 1
        size += 1
        i = stack[waiting]
        c = i % len(planar)
        a = rx * spins[i, 0] + ry * spins[i, 1] + rz * spins[i, 2]
        total = 0.0
        for k in range(neighbours.shape[1]):
            j = neighbours[i, k]
            b = planar[c, k] * (rx * spins[j, 0] + ry * spins[j, 1])
            b += axial[c, k] * rz * spins[j, 2]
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
        change += 2 * a * total
        spins[i, 0] -= 2 * a * rx
        spins[i, 1] -= 2 * a * ry
        spins[i, 2] -= 2 * a * rz
    return change, size


@njit(cache=True)
def energy(spins, neighbours, planar, axial, anisotropy, field):
    """Energy of all the spins."""
    out = 0.0
    outside = np.zeros(len(field))
    for i in range(len(spins)):
        c = i % len(planar)
        x, y, z = _local_field(spins, i, c, neighbours, planar, axial, outside)
        sx, sy, sz = spins[i]
        out -= 0.5 * (x * sx + y * sy + z * sz) + field[c] * sz + anisotropy[c] * sz * sz
    return out


@njit(cache=True, fastmath=True)
def measure(spins, weights, out):
    """Sum the spins with each group of weights."""
    for p in range(len(weights)):
        x = y = z = 0.0
        for i in range(len(spins)):
            x += weights[p, i] * spins[i, 0]
            y += weights[p, i] * spins[i, 1]
            z += weights[p, i] * spins[i, 2]
        out[3 * p], out[3 * p + 1], out[3 * p + 2] = x, y, z


@njit(cache=True, parallel=True)
def run(
    spins, neighbours, planar, axial, anisotropy, moments, fields, temperatures, ising, rule,
    turns, clusters, warm, steps, seeds, weights, series,
):  # fmt: skip
    """Simulate each copy at its temperature and field, and save its energy and sums."""
    uniaxial = np.any(anisotropy != 0) or np.any(planar != axial)
    for r in prange(len(temperatures)):
        np.random.seed(seeds[r])
        own = spins[r]
        beta, field = 1 / temperatures[r], fields[r] * moments
        stack = np.empty(len(own), dtype=np.int64)
        turn = np.zeros(len(own), dtype=np.int64)
        now = energy(own, neighbours, planar, axial, anisotropy, field)
        args = (neighbours, planar, axial, anisotropy, field, beta)
        # The number of clusters in a step comes from the first half of the warming, and then it
        # is constant. To stop at a number of spins instead would favour the large clusters.
        count, turned, seen = 1, 0, 0
        for step in range(warm + steps):
            if rule == 0:
                now += _heat_bath(own, *args, ising)
            else:
                now += _metropolis(own, *args, ising)
            if not ising:
                for _ in range(turns):
                    now += _reflect(own, *args)
            if fields[r] == 0 and clusters:
                for _ in range(count):
                    seen += 1
                    change, size = _cluster(
                        own, neighbours, planar, axial, beta, ising, uniaxial, stack, turn, seen
                    )
                    now += change
                    turned += size
                if step < warm // 2:
                    count = max(1, int(clusters * len(own) * seen / turned))
            if step >= warm:
                series[r, step - warm, 0] = now
                measure(own, weights, series[r, step - warm, 1:])
