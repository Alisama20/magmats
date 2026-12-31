"""Compiled loops of the Monte Carlo simulation.

The energy is in kelvin, and each spin is a unit vector. An Ising spin has only the component z.
The atoms of a cell are together, so the atom ``i`` of the block is the atom ``i % cell`` of its
cell. The exchange, the anisotropy and the field have one row for each atom of the cell. ``twist``
has the Dzyaloshinskii-Moriya vectors, or no columns if there are none.

``single`` has the energy of each spin on its own, as the components xx, yy, zz, xy, xz and yz of a
tensor: the anisotropy, and the force between a dipole and its copies. Its last two numbers multiply
the fourth and sixth powers of the component z. ``dipoles`` has the six components of a tensor for
each pair of atoms. Its axes are the first atom, the cells between both in the first two directions,
the component, and the cells in the last direction with their atoms. It is empty without the force
between dipoles.
"""

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field):
    """Field on a spin, the atom ``c`` of its cell, from its neighbours and from outside."""
    x = y = 0.0
    z = field[c]
    for k in range(neighbours.shape[1]):
        j = neighbours[i, k]
        x += planar[c, k] * spins[j, 0]
        y += planar[c, k] * spins[j, 1]
        z += axial[c, k] * spins[j, 2]
    for k in range(twist.shape[1]):
        j = neighbours[i, k]
        dx, dy, dz = twist[c, k]
        x += spins[j, 1] * dz - spins[j, 2] * dy
        y += spins[j, 2] * dx - spins[j, 0] * dz
        z += spins[j, 0] * dy - spins[j, 1] * dx
    if dipoles.shape[1]:
        dx, dy, dz = _dipole_field(rows, i, c, dipoles)
        x, y, z = x + dx, y + dy, z + dz
    return x, y, z


@njit(cache=True, fastmath=True)
def _dipole_field(rows, i, c, dipoles):
    """Field on a spin from the dipoles of all the block."""
    high, wide, long = dipoles.shape[1] // 2, dipoles.shape[2] // 2, dipoles.shape[4] // 2
    deep = long // len(dipoles)
    home = i // len(dipoles)
    row, column, place = home // deep // wide, home // deep % wide, home % deep
    start = (deep - place) * len(dipoles)
    end = start + long
    x = y = z = 0.0
    for a in range(high):
        for b in range(wide):
            part = dipoles[c, a - row + high, b - column + wide]
            xx, yy, zz = part[0, start:end], part[1, start:end], part[2, start:end]
            xy, xz, yz = part[3, start:end], part[4, start:end], part[5, start:end]
            first = (a * wide + b) * long
            sx, sy = rows[0, first : first + long], rows[1, first : first + long]
            sz = rows[2, first : first + long]
            for k in range(long):
                x += xx[k] * sx[k] + xy[k] * sy[k] + xz[k] * sz[k]
                y += xy[k] * sx[k] + yy[k] * sy[k] + yz[k] * sz[k]
                z += xz[k] * sx[k] + yz[k] * sy[k] + zz[k] * sz[k]
    return x, y, z


@njit(cache=True)
def _rows(spins, dipoles):
    """Copy of the spins with one row for each component, which is faster for the dipoles."""
    return spins.T.copy() if dipoles.shape[1] else np.empty((3, 0))


@njit(cache=True)
def _turn(spins, rows, i, x, y, z):
    """Give a new direction to a spin, also in the copy."""
    spins[i, 0], spins[i, 1], spins[i, 2] = x, y, z
    if rows.shape[1]:
        rows[0, i], rows[1, i], rows[2, i] = x, y, z


@njit(cache=True)
def _own(single, c, x, y, z):
    """Part of the energy of a spin that is only its own, with the opposite sign."""
    xx, yy, zz, xy, xz, yz, four, six = single[c]
    w = z * z
    return (
        xx * x * x + yy * y * y + (zz + (four + six * w) * w) * w
        + 2 * (xy * x * y + xz * x * z + yz * y * z)
    )  # fmt: skip


@njit(cache=True)
def _slope(single, c, x, y, z):
    """Field on a spin from its own energy."""
    xx, yy, zz, xy, xz, yz, four, six = single[c]
    w = z * z
    return (
        2 * (xx * x + xy * y + xz * z),
        2 * (xy * x + yy * y + yz * z),
        2 * (xz * x + yz * y + (zz + (2 * four + 3 * six * w) * w) * z),
    )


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
def _heat_bath(spins, rows, neighbours, planar, axial, twist, dipoles, single, field, beta, ising):
    """Give each spin a new direction with its probability at this temperature."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field)
        sx, sy, sz = spins[i]
        if ising:
            new = 1.0 if np.random.random() * (1 + np.exp(-2 * beta * z)) < 1 else -1.0
            change -= z * (new - sz)
            _turn(spins, rows, i, 0.0, 0.0, new)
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
        crystal = _own(single, c, sx, sy, sz) - _own(single, c, nx, ny, nz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change += crystal - x * (nx - sx) - y * (ny - sy) - z * (nz - sz)
        _turn(spins, rows, i, nx, ny, nz)
    return change


@njit(cache=True)
def _metropolis(spins, rows, neighbours, planar, axial, twist, dipoles, single, field, beta, ising):
    """Propose a new direction for each spin, and accept it with the rule of Metropolis."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field)
        sx, sy, sz = spins[i]
        if ising:
            nx, ny, nz = 0.0, 0.0, -sz
        else:
            nx, ny, nz = _random_direction(False, False)
        cost = _own(single, c, sx, sy, sz) - _own(single, c, nx, ny, nz)
        cost -= x * (nx - sx) + y * (ny - sy) + z * (nz - sz)
        if cost > 0 and np.random.random() >= np.exp(-beta * cost):
            continue
        change += cost
        _turn(spins, rows, i, nx, ny, nz)
    return change


@njit(cache=True)
def _reflect(spins, rows, neighbours, planar, axial, twist, dipoles, single, field, beta):
    """Turn each spin half a circle around its field, which costs no exchange energy."""
    change = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field)
        size = x * x + y * y + z * z
        if size < 1e-12:
            continue
        sx, sy, sz = spins[i]
        w = 2 * (x * sx + y * sy + z * sz) / size
        nx, ny, nz = w * x - sx, w * y - sy, w * z - sz
        crystal = _own(single, c, sx, sy, sz) - _own(single, c, nx, ny, nz)
        if crystal > 0 and np.random.random() >= np.exp(-beta * crystal):
            continue
        change += crystal
        _turn(spins, rows, i, nx, ny, nz)
    return change


@njit(cache=True)
def _cluster(spins, neighbours, planar, axial, beta, ising, uniaxial, stack, turn, now):
    """Reflect one cluster of Wolff, without a field or Dzyaloshinskii-Moriya exchange.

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
def energy(spins, neighbours, planar, axial, twist, dipoles, single, field):
    """Energy of all the spins."""
    out = 0.0
    outside = np.zeros(len(field))
    rows = _rows(spins, dipoles)
    for i in range(len(spins)):
        c = i % len(planar)
        x, y, z = _local_field(
            spins, rows, i, c, neighbours, planar, axial, twist, dipoles, outside
        )
        sx, sy, sz = spins[i]
        out -= 0.5 * (x * sx + y * sy + z * sz) + field[c] * sz + _own(single, c, sx, sy, sz)
    return out


@njit(cache=True)
def _align(spins, rows, neighbours, planar, axial, twist, dipoles, single, low, field, ising):
    """Turn each spin to its field, and a bit more. It gives the largest change of a spin."""
    most = 0.0
    c = -1
    for i in range(len(spins)):
        c = c + 1 if c + 1 < len(planar) else 0
        x, y, z = _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field)
        sx, sy, sz = spins[i]
        if ising:
            new = np.sign(z) if z else sz
            most = max(most, abs(new - sz))
            _turn(spins, rows, i, 0.0, 0.0, new)
            continue
        # The part of the spin on its own. Without its lowest curvature, a step never raises the
        # energy.
        dx, dy, dz = _slope(single, c, sx, sy, sz)
        x, y, z = x + dx - 2 * low[c] * sx, y + dy - 2 * low[c] * sy, z + dz - 2 * low[c] * sz
        size = np.sqrt(x * x + y * y + z * z)
        if size < 1e-12:
            continue
        x, y, z = 1.8 * x / size - 0.8 * sx, 1.8 * y / size - 0.8 * sy, 1.8 * z / size - 0.8 * sz
        size = np.sqrt(x * x + y * y + z * z)
        x, y, z = x / size, y / size, z / size
        most = max(most, abs(x - sx), abs(y - sy), abs(z - sz))
        _turn(spins, rows, i, x, y, z)
    return most


@njit(cache=True, parallel=True)
def cool(
    spins, neighbours, planar, axial, twist, dipoles, single, low, field, hot, cold, ising, steps,
    seeds, energies,
):  # fmt: skip
    """Cool each copy from one temperature to another, and then let its spins relax."""
    for r in prange(len(spins)):
        np.random.seed(seeds[r])
        own = spins[r]
        rows = _rows(own, dipoles)
        for step in range(steps):
            beta = 1 / (hot * (cold / hot) ** (step / steps))
            args = (neighbours, planar, axial, twist, dipoles, single, field, beta)
            _heat_bath(own, rows, *args, ising)
            if not ising:
                _reflect(own, rows, *args)
        for _ in range(20000):
            change = _align(
                own, rows, neighbours, planar, axial, twist, dipoles, single, low, field, ising
            )
            if change < 1e-8:
                break
        energies[r] = energy(own, neighbours, planar, axial, twist, dipoles, single, field)


@njit(cache=True)
def _pairs(spins, rows, args, axis, moments, total, beta, reach):
    """Move the spins in pairs that keep the direction of the whole moment.

    The rule is the one of Asselin et al., for atoms with different moments. It gives the size of
    the whole moment and the number of moves.
    """
    neighbours, planar, axial, twist, dipoles, single, field = args
    ax, ay, az = axis
    cell, moved = len(planar), 0
    for i in range(len(spins)):
        j = np.random.randint(len(spins) - 1)
        j += j >= i
        c, d = i % cell, j % cell
        ix, iy, iz = spins[i]
        jx, jy, jz = spins[j]
        # Small and large moves, and each one has the same probability as the opposite one.
        size = reach * np.random.random()
        nx = ix + size * np.random.standard_normal()
        ny = iy + size * np.random.standard_normal()
        nz = iz + size * np.random.standard_normal()
        size = 1 / np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * size, ny * size, nz * size
        # The other spin takes the part of the change that is across the direction.
        ratio = moments[c] / moments[d]
        dx, dy, dz = ratio * (ix - nx), ratio * (iy - ny), ratio * (iz - nz)
        along = dx * ax + dy * ay + dz * az
        old = jx * ax + jy * ay + jz * az
        px, py, pz = (
            jx - old * ax + dx - along * ax,
            jy - old * ay + dy - along * ay,
            jz - old * az + dz - along * az,
        )
        new = 1 - px * px - py * py - pz * pz
        if new <= 0:
            continue
        new = np.sqrt(new) if old > 0 else -np.sqrt(new)
        px, py, pz = px + new * ax, py + new * ay, pz + new * az
        change = moments[c] * ((nx - ix) * ax + (ny - iy) * ay + (nz - iz) * az)
        after = total + change + moments[d] * (new - old)
        if after <= 0:
            continue
        x, y, z = _local_field(spins, rows, i, c, neighbours, planar, axial, twist, dipoles, field)
        cost = _own(single, c, ix, iy, iz) - _own(single, c, nx, ny, nz)
        cost -= x * (nx - ix) + y * (ny - iy) + z * (nz - iz)
        _turn(spins, rows, i, nx, ny, nz)
        x, y, z = _local_field(spins, rows, j, d, neighbours, planar, axial, twist, dipoles, field)
        cost += _own(single, d, jx, jy, jz) - _own(single, d, px, py, pz)
        cost -= x * (px - jx) + y * (py - jy) + z * (pz - jz)
        chance = (after / total) ** 2 * abs(old / new) * np.exp(-beta * cost)
        if np.random.random() < chance:
            _turn(spins, rows, j, px, py, pz)
            total = after
            moved += 1
        else:
            _turn(spins, rows, i, ix, iy, iz)
    return total, moved


@njit(cache=True, parallel=True)
def hold(
    spins, neighbours, planar, axial, twist, dipoles, single, moments, axes, temperatures, warm,
    steps, seeds, series,
):  # fmt: skip
    """Simulate copies whose whole moment has a fixed direction.

    It saves the size of the moment, and the change of the energy if all the spins turn from the
    axis z to the axis x.
    """
    field = np.zeros(len(planar))
    for r in prange(len(temperatures)):
        np.random.seed(seeds[r])
        own = spins[r]
        rows = _rows(own, dipoles)
        args = (neighbours, planar, axial, twist, dipoles, single, field)
        axis = (axes[r, 0], axes[r, 1], axes[r, 2])
        reach = 1.0
        for step in range(warm + steps):
            total = 0.0
            for i in range(len(own)):
                c = i % len(planar)
                along = own[i, 0] * axis[0] + own[i, 1] * axis[1] + own[i, 2] * axis[2]
                total += moments[c] * along
            total, moved = _pairs(own, rows, args, axis, moments, total, 1 / temperatures[r], reach)
            if step < warm:
                # The best reach accepts about a third of the moves.
                reach = min(3.0, max(0.01, reach * (0.7 + moved / len(own))))
                continue
            slope = 0.0
            for i in range(len(own)):
                c = i % len(planar)
                sx, sy, sz = own[i]
                x, _, z = _local_field(
                    own, rows, i, c, neighbours, planar, axial, twist, dipoles, field
                )
                dx, _, dz = _slope(single, c, sx, sy, sz)
                slope += (z + dz) * sx - (x + dx) * sz
            series[r, step - warm, 0] = total
            series[r, step - warm, 1] = slope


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


@njit(cache=True)
def quantum_weight(spins, neighbours, planar, axial, twist, easy, roots, beta):
    """First quantum change of the logarithm of the probability of a state.

    ``easy`` is the anisotropy and ``roots`` is the inverse of the length of each quantum spin.
    The three sums are the ones of the expansion of Wigner and Kirkwood. The first has the second
    derivatives of the energy, the second also the first derivatives, and the last one only them.
    """
    second = third = slopes = 0.0
    turns = np.empty_like(spins)
    outside = np.zeros(len(planar))
    nothing = np.zeros((len(planar), 0, 0, 6, 0))
    rows = np.empty((3, 0))
    for i in range(len(spins)):
        c = i % len(planar)
        fx, fy, fz = _local_field(
            spins, rows, i, c, neighbours, planar, axial, twist, nothing, outside
        )
        x, y, z = spins[i]
        fz += 2 * easy[c] * z
        along = fx * x + fy * y + fz * z
        tx, ty, tz = y * fz - z * fy, z * fx - x * fz, x * fy - y * fx
        size = tx * tx + ty * ty + tz * tz
        own = roots[c] * roots[c]
        second += 2 * own * along * (along - 2 * easy[c] * (1 - z * z))
        third += own * (along * size - 2 * easy[c] * tz * tz)
        slopes += own * size
        turns[i, 0], turns[i, 1], turns[i, 2] = tx, ty, tz
    cell = len(planar)
    for i in range(len(spins)):
        c = i % cell
        x, y, z = spins[i]
        tx, ty, tz = turns[i]
        for k in range(neighbours.shape[1]):
            j = neighbours[i, k]
            both = roots[c] * roots[j % cell]
            a, b = planar[c, k], axial[c, k]
            p = q = r = 0.0
            if twist.shape[1]:
                p, q, r = twist[c, k]
            u, v, w = spins[j]
            # The tensor of the bond, and the one of its cofactors.
            fx = (a * b + p * p) * u + (r * b + p * q) * v + (r * p - a * q) * w
            fy = (p * q - r * b) * u + (a * b + q * q) * v + (a * p + q * r) * w
            fz = (r * p + a * q) * u + (q * r - a * p) * v + (a * a + r * r) * w
            second += 2 * both * (x * fx + y * fy + z * fz)
            u, v, w = turns[j]
            fx = a * u + r * v - q * w
            fy = a * v - r * u + p * w
            fz = b * w + q * u - p * v
            third -= both * (tx * fx + ty * fy + tz * fz)
    return beta * beta * ((slopes - second) / 16 + beta * third / 24)


@njit(cache=True, parallel=True)
def run(
    spins, neighbours, planar, axial, twist, dipoles, single, moments, fields, temperatures, ising,
    rule, turns, clusters, warm, steps, seeds, weights, roots, easy, series,
):  # fmt: skip
    """Simulate each copy at its temperature and field, and save its energy and sums.

    If there are ``roots``, the last column is the quantum change of the weight of the state.
    """
    uniaxial = np.any(single != 0) or np.any(planar != axial)
    for r in prange(len(temperatures)):
        np.random.seed(seeds[r])
        own = spins[r]
        rows = _rows(own, dipoles)
        beta, field = 1 / temperatures[r], fields[r] * moments
        stack = np.empty(len(own), dtype=np.int64)
        turn = np.zeros(len(own), dtype=np.int64)
        now = energy(own, neighbours, planar, axial, twist, dipoles, single, field)
        args = (neighbours, planar, axial, twist, dipoles, single, field, beta)
        # The number of clusters in a step comes from the first half of the warming, and then it
        # is constant. To stop at a number of spins instead would favour the large clusters.
        count, turned, seen = 1, 0, 0
        for step in range(warm + steps):
            if rule == 0:
                now += _heat_bath(own, rows, *args, ising)
            else:
                now += _metropolis(own, rows, *args, ising)
            if not ising:
                for _ in range(turns):
                    now += _reflect(own, rows, *args)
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
                if len(roots):
                    series[r, step - warm, -1] = quantum_weight(
                        own, neighbours, planar, axial, twist, easy, roots, beta
                    )


@njit(cache=True, fastmath=True, nogil=True)
def grain_energy(spins, stiffness, anisotropy, side, slope):
    """Exchange and anisotropy of cubic cells: their sum in MJ/m³ and the slope of each cell."""
    nx, ny, nz = stiffness.shape
    total = 0.0
    near = 2 / side**2
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x, y, z = spins[i, j, k]
                own = stiffness[i, j, k]
                gx = gy = gz = 0.0
                if own > 0:
                    for p, q, r in (
                        (i - 1, j, k), (i + 1, j, k), (i, j - 1, k),
                        (i, j + 1, k), (i, j, k - 1), (i, j, k + 1),
                    ):  # fmt: skip
                        if 0 <= p < nx and 0 <= q < ny and 0 <= r < nz:
                            other = stiffness[p, q, r]
                            c = near * 2 * own * other / (own + other)
                            dx = x - spins[p, q, r, 0]
                            dy = y - spins[p, q, r, 1]
                            dz = z - spins[p, q, r, 2]
                            gx += c * dx
                            gy += c * dy
                            gz += c * dz
                            total += c * (dx * dx + dy * dy + dz * dz) / 4
                first, second, third = anisotropy[i, j, k]
                across = x * x + y * y
                total += across * (first + across * (second + across * third))
                gz -= 2 * z * (first + across * (2 * second + across * 3 * third))
                slope[i, j, k, 0] = gx
                slope[i, j, k, 1] = gy
                slope[i, j, k, 2] = gz
    return total


@njit(cache=True, fastmath=True, nogil=True)
def grain_waves(factors, waves):
    """Multiply the transform of the moments by the symmetric factors, in place."""
    _, nx, ny, nz = waves.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x, y, z = waves[0, i, j, k], waves[1, i, j, k], waves[2, i, j, k]
                xx, yy, zz = factors[0, i, j, k], factors[1, i, j, k], factors[2, i, j, k]
                xy, xz, yz = factors[3, i, j, k], factors[4, i, j, k], factors[5, i, j, k]
                waves[0, i, j, k] = xx * x + xy * y + xz * z
                waves[1, i, j, k] = xy * x + yy * y + yz * z
                waves[2, i, j, k] = xz * x + yz * y + zz * z
