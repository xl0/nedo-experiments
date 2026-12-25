import warp as wp

from ..collision.body import PairPlanes, rim_planes, triangle_closest_point
from ..collision.separators import separation_eps
from .contact import contact_potential, contact_stiffness, friction_work

wp.set_module_options({"enable_backward": False})


@wp.struct
class RigidHold:
    """For the rigid-motion step (`solver/rigid_step.py`); all empty = not in use. The gradient kernels leave,
    per vertex: in `anchor` the 3 x 3 stiffness of what holds it from outside (its attachment `spring` and its
    collider contacts); in `colliders` the (lowest, highest) index of the collider components it is in contact
    with, (1e9, -1) if none; in `pairs` the load of its contacts with other parts of the mesh (`part`: per
    vertex; empty on a mesh of one part)."""
    part: wp.array[wp.int32]
    spring: wp.array[float]
    anchor: wp.array[wp.mat33]
    colliders: wp.array[wp.vec2]
    pairs: wp.array[float]

# Term indices matching physical.TERM_NAMES.
_INERTIA = wp.constant(0)
_STRETCHING = wp.constant(1)
_BENDING = wp.constant(2)
_GRAVITY = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)


@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    # Clamp J = sqrt(det) at 1e-10 and extend linearly in det below 1e-20 for C^1 continuity.
    ratio = wp.sqrt(wp.max(determinant, 1e-20))
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < 1e-20:
            density += slope * (determinant - 1e-20)
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < 1e-20:
            derivative = slope
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def stretching_damping(a: wp.vec3, b: wp.vec3, a0: wp.vec3, b0: wp.vec3,
                       dm00: float, dm10: float, dm01: float, dm11: float, area: float, mu: float, lam: float):
    """Gradient, with respect to the edge vectors a and b, of the Kelvin-Voigt dissipation potential
    area (mu |dE|^2 + lam/2 tr(dE)^2), dE = Green strain at (a, b) minus Green strain at the start of the step
    (a0, b0). With mu = c tri_ke and lam = c tri_ka it is c times the elastic stiffness at small strain; it does
    not see rigid motion."""
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    p0, p1 = a0 * dm00 + b0 * dm10, a0 * dm01 + b0 * dm11
    e00 = 0.5 * (wp.dot(f0, f0) - wp.dot(p0, p0))
    e11 = 0.5 * (wp.dot(f1, f1) - wp.dot(p1, p1))
    e01 = 0.5 * (wp.dot(f0, f1) - wp.dot(p0, p1))
    trace = lam * (e00 + e11)
    s00, s11, s01 = 2.0 * mu * e00 + trace, 2.0 * mu * e11 + trace, 2.0 * mu * e01
    q0, q1 = area * (f0 * s00 + f1 * s01), area * (f0 * s01 + f1 * s11)
    return q0 * dm00 + q1 * dm01, q0 * dm10 + q1 * dm11


@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def hinge_state(states: wp.array[wp.vec3], h: int):
    """Per-hinge bending state (rest angle, yield half-width, hardening); an empty array means flat and elastic."""
    if states.shape[0] == 0:
        return wp.vec3(0.0, 1.0e30, 0.0)
    return states[h]


@wp.func
def plastic_return(angle: float, state: wp.vec3):
    """Return map of the incremental elastoplastic hinge potential
    min_dp 1/2 (angle - rest - dp)^2 + H/2 (alpha + |dp|)^2 + yield0 |dp|, with state[1] = yield0 + H alpha.
    Returns the elastic angle and the plastic increment dp."""
    e = angle - state[0]
    if e > wp.pi:
        e -= 2.0 * wp.pi
    elif e < -wp.pi:
        e += 2.0 * wp.pi
    dp = wp.sign(e) * wp.max(wp.abs(e) - state[1], 0.0) / (1.0 + state[2])
    return e - dp, dp


@wp.func
def dihedral_angle(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    """Signed dihedral angle of a hinge, same convention and degeneracy test as `bending`."""
    first, second, edge = wp.cross(x2 - x0, x3 - x0), wp.cross(x3 - x1, x2 - x1), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    if al < 1e-6 or bl < 1e-6 or el < 1e-6:
        return False, 0.0
    n1, n2 = first / al, second / bl
    return True, wp.atan2(wp.dot(edge / el, wp.cross(n1, n2)), wp.dot(n1, n2))


@wp.func
def plastic_flow(h: int, x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], states: wp.array[wp.vec3]):
    """Commit the plastic increment of hinge `h` at the converged positions `x` (end of a time step)."""
    ok, angle = dihedral_angle(x[hinges[h, 0]], x[hinges[h, 1]], x[hinges[h, 2]], x[hinges[h, 3]])
    if ok:
        state = states[h]
        _, dp = plastic_return(angle, state)
        states[h] = wp.vec3(state[0] + dp, state[1] + state[2] * wp.abs(dp), state[2])


@wp.kernel
def hinge_angles(x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], out: wp.array[float]):
    h = wp.tid()
    _, angle = dihedral_angle(x[hinges[h, 0]], x[hinges[h, 1]], x[hinges[h, 2]], x[hinges[h, 3]])
    out[h] = angle


@wp.kernel
def plastic_update(x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], states: wp.array[wp.vec3]):
    plastic_flow(wp.tid(), x, hinges, states)


@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float, state: wp.vec3,
            compute_values: bool, compute_gradients: bool):
    return damped_bending(x0, x1, x2, x3, weight, state, 0.0, 0.0, compute_values, compute_gradients)


@wp.func
def damped_bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float, state: wp.vec3,
                   damping: float, start_angle: float, compute_values: bool, compute_gradients: bool):
    """Hinge bending energy and gradient. `damping` > 0 adds to the gradient that of the Kelvin-Voigt dissipation
    potential weight damping/2 (angle - start_angle)^2, `start_angle` being the dihedral at the start of the step."""
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = 0.0
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        dihedral = wp.atan2(sine, cosine)
        angle, dp = plastic_return(dihedral, state)
        if compute_values:
            flow = wp.abs(dp)
            value = weight * (0.5 * angle * angle + flow * (state[1] + 0.5 * state[2] * flow))
        if compute_gradients:
            if damping > 0.0:
                rate = dihedral - start_angle
                if rate > wp.pi:
                    rate -= 2.0 * wp.pi
                elif rate < -wp.pi:
                    rate += 2.0 * wp.pi
                angle += damping * rate
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl


@wp.kernel
def weighted_gradients(gradients: wp.array2d[wp.vec3], weights: wp.array2d[float],
                       node_ids: wp.array[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    row = int(0)
    if node_ids.shape[0] > 0:
        row = int(node_ids[i])
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += weights[row, term] * gradients[term, i]
    out[i] = value


@wp.func
def _body_contact_terms(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    slip: wp.array2d[wp.vec3],
):
    """`slip` (empty = none): the stored slip of vertex i against each collider component, see `stick_update`."""
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x_i - points[i, shape], normal)
        value, load = contact_potential(gap, body_radius, body_stiffness)
        if load > 0.0:
            energy += value
            contact_gradient -= load * normal
            relative = x_i - current_i - body_displacement[i, shape]
            if slip.shape[0] > 0:
                relative += slip[i, shape]
            f_val, f_grad = friction_work(relative, normal, friction * load, epsilon)
            work += f_val
            slip_gradient += f_grad
    return energy, work, contact_gradient, slip_gradient


@wp.func
def _body_contact_stiffness(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    slip: wp.array2d[wp.vec3], barrier_load: wp.array2d[float],
):
    """`contact_stiffness` of vertex i's collider contacts (the terms of `_body_contact_terms` and
    `_barrier_friction`), and which collider components they are with: (lowest, highest) index, (1e9, -1) if
    none."""
    held = wp.mat33(0.0)
    among = wp.vec2(1.0e9, -1.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        depth = body_radius - wp.dot(x_i - points[i, shape], normal)
        if depth > 0.0:
            _, load = contact_potential(body_radius - depth, body_radius, body_stiffness)
            if barrier_load.shape[0] > 0:
                load += barrier_load[i, shape]
            relative = x_i - current_i - body_displacement[i, shape]
            if slip.shape[0] > 0:
                relative += slip[i, shape]
            held += contact_stiffness(relative, normal, depth, body_radius, body_stiffness, friction * load, epsilon)
            among = wp.vec2(wp.min(among[0], float(shape)), wp.max(among[1], float(shape)))
    return held, among


@wp.func
def _barrier_friction(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    friction: float, epsilon: float, slip: wp.array2d[wp.vec3], barrier_load: wp.array2d[float],
):
    """Friction gradient of the loads the collider barrier carries (`release_held` in collision/body.py), which
    are no part of the penalty's load in `_body_contact_terms`: the same law on the same slip. The loads are those
    of the previous iteration."""
    gradient = wp.vec3(0.0)
    for shape in range(barrier_load.shape[1]):
        if barrier_load[i, shape] > 0.0:
            relative = x_i - current_i - body_displacement[i, shape]
            if slip.shape[0] > 0:
                relative += slip[i, shape]
            _, f_grad = friction_work(relative, normals[i, shape], friction * barrier_load[i, shape], epsilon)
            gradient += f_grad
    return gradient


@wp.func
def _pair_friction(i: int, x_i: wp.vec3, current_i: wp.vec3, friction: float, epsilon: float, pairs: PairPlanes):
    """Friction gradient of the loads the collider barrier's edge and corner planes carry (`pairs.load`, of the
    previous iteration; `edge_planes` in collision/body.py), on the step's displacement against the collider's:
    these planes are new every step, so there is no stored slip to add."""
    gradient = wp.vec3(0.0)
    if pairs.count.shape[0] > 0:
        for slot in range(pairs.count[i]):
            if pairs.load[i, slot] > 0.0:
                relative = x_i - current_i - pairs.displacement[i, slot]
                _, f_grad = friction_work(relative, pairs.normals[i, slot], friction * pairs.load[i, slot], epsilon)
                gradient += f_grad
    return gradient


@wp.func
def _leash(offset: wp.vec3, length: float):
    distance = wp.length(offset)
    if distance > length:
        return offset * (length / distance)
    return offset


@wp.func
def body_slip_update(
    i: int, x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, slip: wp.array2d[wp.vec3], length: float,
):
    """Commit the static-friction state of vertex i against the colliders at the converged positions `x` (end of a
    time step).

    Friction acts on the tangential displacement of a contact since it last stuck, not on this step's alone, so a
    loaded contact can hold still. That displacement is kept within `length`, the friction smoothing length
    (beyond it friction is saturated anyway): a sliding contact drags its reference along.
    `slip[i, shape]` is the vertex's displacement relative to collider component `shape`, tangential, and is
    dropped when the contact opens. It is added to this step's relative displacement.
    (Cloth-cloth contact keeps a stick point per pair instead: `StickTable`.)"""
    for shape in range(slip.shape[1]):
        normal = normals[i, shape]
        stored = wp.vec3(0.0)
        if wp.dot(x[i] - points[i, shape], normal) < body_radius:
            stored = slip[i, shape] + x[i] - current[i] - body_displacement[i, shape]
            stored = _leash(stored - wp.dot(stored, normal) * normal, length)
        slip[i, shape] = stored


@wp.kernel
def body_slip_commit(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, slip: wp.array2d[wp.vec3], length: float, gate: wp.array[int],
):
    """`gate` (empty = always): run only if gate[0] != 0 (the captured graph's "this step is finishing")."""
    if gate.shape[0] > 0 and gate[0] == 0:
        return
    body_slip_update(wp.tid(), x, current, points, body_displacement, normals, body_radius, slip, length)


@wp.kernel
def body_wrench_kernel(
    x: wp.array[wp.vec3], velocity: wp.array[wp.vec3], dt: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    slip: wp.array2d[wp.vec3], barrier_load: wp.array2d[float], pairs: PairPlanes, wrench: wp.array2d[wp.vec3],
):
    """Reaction of vertex i's body contact on each collider component: wrench[shape] = (force, torque about origin).
    The same terms as `_body_contact_terms`: the reaction on the body is the gradient with respect to the vertex.
    `slip` (empty = none) is the stick state already committed for the step, which then is the whole relative
    displacement that friction saw (clamped where it saturates, which leaves the force as it was).
    `barrier_load` (empty = none): what the collider barrier carries of each contact beyond the penalty
    (`release_held` in collision/body.py); `pairs`: what its edge and corner planes carry."""
    i = wp.tid()
    if pairs.count.shape[0] > 0:
        for slot in range(pairs.count[i]):
            load = pairs.load[i, slot]
            if load > 0.0:
                normal = pairs.normals[i, slot]
                relative = velocity[i] * dt - pairs.displacement[i, slot]
                _, slip_force = friction_work(relative, normal, friction * load, epsilon)
                force = slip_force - load * normal
                wp.atomic_add(wrench, pairs.component[i, slot], 0, force)
                wp.atomic_add(wrench, pairs.component[i, slot], 1, wp.cross(x[i], force))
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        _, load = contact_potential(wp.dot(x[i] - points[i, shape], normal), body_radius, body_stiffness)
        if load > 0.0:
            if barrier_load.shape[0] > 0:
                load += barrier_load[i, shape]
            relative = velocity[i] * dt - body_displacement[i, shape]
            if slip.shape[0] > 0:
                relative = slip[i, shape]
            _, slip_force = friction_work(relative, normal, friction * load, epsilon)
            force = slip_force - load * normal
            wp.atomic_add(wrench, shape, 0, force)
            wp.atomic_add(wrench, shape, 1, wp.cross(x[i], force))


@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float, slip: wp.array2d[wp.vec3],
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    displacement = x[i] - inertial[i]
    values[_INERTIA, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
    values[_GRAVITY, i] = gravity * mass[i] * x[i][1]
    if compute_gradients:
        gradients[_INERTIA, i] = mass[i] * displacement / (dt * dt)
        gradients[_GRAVITY, i] = wp.vec3(0.0, gravity * mass[i], 0.0)
    if points.shape[0] > 0:
        energy, work, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon, slip)
        values[_BODY_CONTACT, i] = energy
        values[_BODY_FRICTION, i] = work
        if compute_gradients:
            gradients[_BODY_CONTACT, i] = contact_grad
            gradients[_BODY_FRICTION, i] = slip_grad


@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, slope: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, slope,
        True, compute_gradients)
    values[_STRETCHING, f] = value
    if compute_gradients:
        wp.atomic_add(gradients, _STRETCHING, i, -g1 - g2)
        wp.atomic_add(gradients, _STRETCHING, j, g1)
        wp.atomic_add(gradients, _STRETCHING, k, g2)


@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float], states: wp.array[wp.vec3],
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h], hinge_state(states, h), True, compute_gradients)
    values[_BENDING, h] = value
    if compute_gradients:
        wp.atomic_add(gradients, _BENDING, i, gi)
        wp.atomic_add(gradients, _BENDING, j, gj)
        wp.atomic_add(gradients, _BENDING, k, gk)
        wp.atomic_add(gradients, _BENDING, l, gl)


@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab, ac = b - a, c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    closest, bary = triangle_closest_point(a, b, c, point)
    return True, point - closest, bary


@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    lower1, upper1 = wp.min(a, b), wp.max(a, b)
    lower2, upper2 = wp.min(c, d), wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab, cd = b - a, d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                        wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s, t = parameters[0], parameters[1]
    separation = (a + s * ab) - (c + t * cd)
    return True, separation, wp.vec2(s, t)


@wp.struct
class StickTable:
    """Static friction state of cloth-cloth contact: one stick point per loaded contact pair, in material
    coordinates, so that it is carried along by any rigid motion and pairs do not share a frame.

    The slip of a pair since it stuck is u = reference point - stick point. The reference point is the pair's
    vertex (vertex-triangle) or the point at parameter s on its lower-numbered edge (edge-edge). The stick point is
    where the reference point was when the contact stuck, carried by the frame of a triangle (a, b, c) of the other
    side: a + b1 (b - a) + b2 (c - a) + h n, n the triangle's unit normal. The triangle is the pair's face, or the
    pair's higher-numbered edge with the vertex opposite to it in one of its faces (`edge_frame`).
    Height included, the three numbers give u in full, whatever the contact normal (closest points clamped to the
    border of a face, parallel edges); friction takes the tangential part as before.

    Storage: an open-addressing hash table over the pairs (linear probing, at most `STICK_PROBES`), in two
    buffers. Commit number c (`state[0]`, one per time step) writes buffer c & 1 and stamps its slots with c;
    a slot with another stamp is empty, so nothing is ever cleared. Gradients read the buffer of the last commit;
    the commit at the end of a step (`stick_pair_update`) fills the other one from the step's contact pairs. So
    the table holds exactly the pairs that were in contact at the end of the last step: an opened contact loses
    its entry, and a pair without entry (new, or the table was full: `state[1]` counts those of the last commit)
    gets the friction of upstream, on the displacement over the step. Empty arrays = no static friction."""
    keys: wp.array2d[wp.vec2i]  # [2, capacity]: (vertex, face) | (-2 - lower edge, higher edge)
    coords: wp.array2d[wp.vec4]  # [2, capacity]: (b1, b2, h, s)
    stamp: wp.array2d[wp.int32]  # [2, capacity]: the commit that wrote the slot (-1 = never)
    state: wp.array[wp.int32]  # (commits, pairs the last commit had no slot for, the same of the one under way)
    edge_frame: wp.array[wp.int32]  # per edge: the vertex opposite to it in one adjacent face, -1 = none


STICK_PROBES = wp.constant(64)


@wp.func
def _stick_slot(key: wp.vec2i, capacity: int):
    h = wp.uint32(key[0]) * wp.uint32(2654435761) + wp.uint32(key[1]) * wp.uint32(2246822519)
    h = (h ^ (h >> wp.uint32(15))) * wp.uint32(739982445)
    h = h ^ (h >> wp.uint32(13))
    return int(h & wp.uint32(capacity - 1))


@wp.func
def _stick_find(table: StickTable, key: wp.vec2i):
    """Whether the pair has a stick point, and its coordinates."""
    commit = table.state[0]
    buffer = commit & 1
    capacity = table.keys.shape[1]
    slot = _stick_slot(key, capacity)
    for _ in range(STICK_PROBES):
        if table.stamp[buffer, slot] != commit:
            return False, wp.vec4(0.0)
        stored = table.keys[buffer, slot]
        if stored[0] == key[0] and stored[1] == key[1]:
            return True, table.coords[buffer, slot]
        slot = (slot + 1) & (capacity - 1)
    return False, wp.vec4(0.0)


@wp.func
def _edge_pair_key(first: int, second: int):
    """Key of an edge-edge pair, and whether the pair lists it higher edge first (lists are unordered)."""
    return wp.vec2i(-2 - wp.min(first, second), wp.max(first, second)), first > second


@wp.func
def _stick_frame(table: StickTable, key: wp.vec2i, flip: bool, parameter: float, ids: wp.vec4i,
                 x: wp.array[wp.vec3]):
    """Reference point of a pair (an edge pair's at `parameter` on its lower edge) and its frame triangle, as
    corner and two edge vectors. An edge pair must have `edge_frame` >= 0."""
    p0, p1, p2, p3 = x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]
    if key[0] >= 0:
        return p0, p1, p2 - p1, p3 - p1
    opposite = x[table.edge_frame[key[1]]]
    if flip:
        return p2 + parameter * (p3 - p2), p0, p1 - p0, opposite - p0
    return p0 + parameter * (p1 - p0), p2, p3 - p2, opposite - p2


@wp.func
def _stick_slip(table: StickTable, key: wp.vec2i, flip: bool, coords: wp.vec4, ids: wp.vec4i, x: wp.array[wp.vec3]):
    """Slip since the pair stuck, of its first side against its second (as `_step_slip`), see `StickTable`."""
    reference, a, e1, e2 = _stick_frame(table, key, flip, coords[3], ids, x)
    slip = (reference - a) - coords[0] * e1 - coords[1] * e2
    normal = wp.cross(e1, e2)
    area = wp.length(normal)
    if area > 0.0:
        slip -= (coords[2] / area) * normal
    if flip:
        return -slip
    return slip


@wp.func
def _step_slip(ids: wp.vec4i, weights: wp.vec4, x: wp.array[wp.vec3], current: wp.array[wp.vec3]):
    """Displacement over the step of the pair's first side against its second, at the closest points."""
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    return relative


@wp.func
def _pair_slip(ids: wp.vec4i, weights: wp.vec4, x: wp.array[wp.vec3], current: wp.array[wp.vec3],
               table: StickTable, key: wp.vec2i, flip: bool):
    if table.state.shape[0] > 0:
        found, coords = _stick_find(table, key)
        if found:
            return _stick_slip(table, key, flip, coords, ids, x)
    return _step_slip(ids, weights, x, current)


@wp.func
def _contact_load(separation: wp.vec3, radius: float, stiffness: float):
    """active, value (the non-finite distance if inactive for that reason), load, normal"""
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    return True, value, load, normal


@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
):
    """Contact with upstream's friction, on the displacement over the step (co-simulated bodies)."""
    active, value, load, normal = _contact_load(separation, radius, stiffness)
    if not active:
        return False, value, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    work, slip_gradient = friction_work(_step_slip(ids, weights, x, current), normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _cloth_stick_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    table: StickTable, key: wp.vec2i, flip: bool,
):
    """As `_cloth_contact_terms`, with friction on the slip since the pair stuck where `table` has it."""
    active, value, load, normal = _contact_load(separation, radius, stiffness)
    if not active:
        return False, value, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    slip = _pair_slip(ids, weights, x, current, table, key, flip)
    work, slip_gradient = friction_work(slip, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _resolve_cloth_pair(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float,
):
    if pair < vertex_count:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        return hit, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    row = pair - vertex_count
    first, second = first_edges[row], second_edges[row]
    ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return hit, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


@wp.func
def _pair_key(
    pair: int, vertex_count: int, vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
):
    """`StickTable` key of a pair of the lists (indexed as in `_resolve_cloth_pair`), and whether it is flipped."""
    if pair < vertex_count:
        return wp.vec2i(vertices[pair], face_ids[pair]), False
    row = pair - vertex_count
    key, flip = _edge_pair_key(first_edges[row], second_edges[row])
    return key, flip


@wp.func
def _stick_encode(d: wp.vec3, e1: wp.vec3, e2: wp.vec3):
    """Coordinates (b1, b2, h) of a point, `d` from the corner of a frame triangle with edge vectors `e1`, `e2`;
    False if the triangle is degenerate."""
    normal = wp.cross(e1, e2)
    square = wp.dot(normal, normal)
    if not square > 1.0e-10 * wp.dot(e1, e1) * wp.dot(e2, e2):
        return False, wp.vec3(0.0)
    return True, wp.vec3(wp.dot(wp.cross(d, e2), normal) / square, wp.dot(wp.cross(e1, d), normal) / square,
                         wp.dot(d, normal) / wp.sqrt(square))


@wp.func
def stick_pair_update(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float, length: float, table: StickTable,
):
    """Commit the stick point of a cloth-cloth pair at the converged positions `x` (end of a time step) into the
    table's other buffer. Only pairs in contact get an entry. The slip (since the pair stuck, or over this step if
    it had no entry) is kept within `length`, the friction smoothing length: a sliding contact drags its stick
    point along, a new one starts with this step's slip. The stick point is also kept at the reference point's
    level along the contact normal: an offset along the normal (the gap closed or opened since) would read as
    slip once the normal turns against the frame (edge pairs, clamped closest points).
    An entry within `length`, and within a quarter of it along the normal, is copied bit for bit, so a contact
    at rest keeps its stick point exactly."""
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    distance = wp.length(separation)
    if not (distance > 0.0 and distance < radius):
        return
    normal = separation / distance
    key, flip = _pair_key(pair, vertex_count, vertices, face_ids, first_edges, second_edges)
    if key[0] < 0:
        if table.edge_frame[key[1]] < 0:
            return
    found, coords = _stick_find(table, key)
    slip = wp.vec3(0.0)
    if found:
        slip = _stick_slip(table, key, flip, coords, ids, x)
    else:
        slip = _step_slip(ids, weights, x, current)
    across = wp.dot(slip, normal)
    slip -= across * normal
    size = wp.length(slip)
    if not wp.isfinite(size):
        return
    if not found or size > length or wp.abs(across) > 0.25 * length:
        if size > length:
            slip *= length / size
        parameter = float(0.0)
        if key[0] < 0:
            parameter = weights[1]
            if flip:  # the lower edge is the pair's second: the reference is on it, and the slip is its
                parameter = -weights[3]
                slip = -slip
        reference, a, e1, e2 = _stick_frame(table, key, flip, parameter, ids, x)
        ok, frame = _stick_encode(reference - slip - a, e1, e2)
        if not ok:
            return
        coords = wp.vec4(frame[0], frame[1], frame[2], parameter)
    commit = table.state[0] + 1
    buffer = commit & 1
    capacity = table.keys.shape[1]
    slot = _stick_slot(key, capacity)
    for _ in range(STICK_PROBES):
        if wp.atomic_max(table.stamp, buffer, slot, commit) < commit:  # the slot was free, now it is this pair's
            table.keys[buffer, slot] = key
            table.coords[buffer, slot] = coords
            return
        slot = (slot + 1) & (capacity - 1)
    wp.atomic_add(table.state, 2, 1)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def stick_fill(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float, length: float, pair_counts: wp.array[int],
    stride: int, table: StickTable, gate: wp.array[int],
):
    """The cloth-cloth commit: `stick_pair_update` for every pair of the lists (their first `pair_counts`, if
    given), then `stick_swap`. `gate` as in `body_slip_commit`."""
    if gate.shape[0] > 0 and gate[0] == 0:
        return
    vertex_count, edge_count = vertices.shape[0], first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count, edge_count = int(pair_counts[0]), int(pair_counts[1])
    pair = wp.tid()
    while pair < vertex_count + edge_count:
        stick_pair_update(pair, vertex_count, x, current, faces, edges, vertices, face_ids,
                          first_edges, second_edges, radius, edge_epsilon, length, table)
        pair += stride


@wp.kernel
def stick_swap(table: StickTable, gate: wp.array[int]):
    """The buffer filled by `stick_fill` goes live."""
    if gate.shape[0] > 0 and gate[0] == 0:
        return
    table.state[0] += 1
    table.state[1] = table.state[2]
    table.state[2] = 0


@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float, table: StickTable,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    key, flip = _pair_key(pair, vertex_count, vertices, face_ids, first_edges, second_edges)
    active, value, work, contact_force, slip_gradient = _cloth_stick_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon, table, key, flip)
    if not active:
        if not wp.isfinite(value):
            wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
        return
    wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
    wp.atomic_add(values, _CLOTH_FRICTION, pair % values.shape[1], work)
    if compute_gradients:
        for corner in range(4):
            wp.atomic_add(gradients, _CLOTH_CONTACT, ids[corner], weights[corner] * contact_force)
            wp.atomic_add(gradients, _CLOTH_FRICTION, ids[corner], weights[corner] * slip_gradient)


_ORD_POS_INF = wp.constant(0x7F800000)
_ORD_NEG_INF = wp.constant(-0x7F800001)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float, slip: wp.array2d[wp.vec3],
    barrier_load: wp.array2d[float], pairs: PairPlanes, gradient: wp.array[wp.vec3],
    drift_stats: wp.array[wp.int32], hold: RigidHold,
):
    """`barrier_load` (empty = none), `pairs`: the loads the collider barrier carries, for their friction. A vertex
    at a collider edge gets its plane laid for x here (`rim_planes`), for all that read the planes after.
    `hold`: see `RigidHold`; its anchor is written here, its pairs zeroed (the cloth contact kernels add to them)."""
    i = wp.tid()
    if i == 0 and drift_stats.shape[0] >= 11:
        drift_stats[0] = 0
        drift_stats[1] = 0
        drift_stats[2] = _ORD_POS_INF
        drift_stats[3] = _ORD_POS_INF
        drift_stats[4] = _ORD_POS_INF
        drift_stats[5] = _ORD_NEG_INF
        drift_stats[6] = _ORD_NEG_INF
        drift_stats[7] = _ORD_NEG_INF
        drift_stats[8] = 0
        drift_stats[9] = 0
        drift_stats[10] = 0
    total = mass[i] * (x[i] - inertial[i]) / (dt * dt)
    total[1] += gravity * mass[i]
    if points.shape[0] > 0:
        rim_planes(i, x[i], pairs, points, body_displacement, normals)
        _, _, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon, slip)
        total += contact_grad + slip_grad
        if barrier_load.shape[0] > 0:
            total += _barrier_friction(i, x[i], current[i], body_displacement, normals,
                                       friction, epsilon, slip, barrier_load)
            total += _pair_friction(i, x[i], current[i], friction, epsilon, pairs)
    gradient[i] = total
    if hold.anchor.shape[0] > 0:
        held = wp.mat33(0.0)
        if hold.spring.shape[0] > 0:
            held = hold.spring[i] * wp.identity(3, float)
        among = wp.vec2(1.0e9, -1.0)
        if points.shape[0] > 0:
            contact, among = _body_contact_stiffness(i, x[i], current[i], points, body_displacement, normals,
                                                     body_radius, body_stiffness, friction, epsilon, slip,
                                                     barrier_load)
            held += contact
        hold.anchor[i] = held
        hold.colliders[i] = among
        if hold.pairs.shape[0] > 0:
            hold.pairs[i] = 0.0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def elasticity_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    hinges: wp.array2d[wp.int32], bending_weight: wp.array[float], bending_state: wp.array[wp.vec3],
    mu: float, bulk: float, slope: float, damping: float, bending_damping: float,
    gradient: wp.array[wp.vec3],
):
    """`damping`, `bending_damping`: Kelvin-Voigt relaxation times over dt (0 = none; then `current`, the positions
    at the start of the step, is not read)."""
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
            dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
            area[idx], mu, bulk, slope, False, True)
        if damping > 0.0:
            d1, d2 = stretching_damping(x[j] - x[i], x[k] - x[i], current[j] - current[i], current[k] - current[i],
                dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
                area[idx], damping * mu, damping * (bulk - mu))
            g1 += d1
            g2 += d2
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        rate = float(0.0)
        start_angle = float(0.0)
        if bending_damping > 0.0:
            ok, start_angle = dihedral_angle(current[h0], current[h1], current[h2], current[h3])
            if ok:
                rate = bending_damping
        _, gi, gj, gk, gl = damped_bending(x[h0], x[h1], x[h2], x[h3], bending_weight[idx],
                                           hinge_state(bending_state, idx), rate, start_angle, False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t lx, hx;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(lo[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-hi[0]));
    return (int32_t)((uint32_t)lx | ((uint32_t)hx << 16u));
#else
    return 0;
#endif
""")
def _pack_contact_hx(lo: wp.vec3, hi: wp.vec3) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t ly, hy, lz, hz;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(lo[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-hi[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(lo[2]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-hi[2]));
    uint32_t py = (uint32_t)ly | ((uint32_t)hy << 16u);
    uint32_t pz = (uint32_t)lz | ((uint32_t)hz << 16u);
    return wp::vec2i((int32_t)py, (int32_t)pz);
#else
    return wp::vec2i(0, 0);
#endif
""")
def _pack_contact_hyz(lo: wp.vec3, hi: wp.vec3) -> wp.vec2i: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint32_t a0 = (uint32_t)hx0;
    uint32_t c0 = __byte_perm((uint32_t)hx1, 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r0;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
    return (r0 != 0u) ? 1 : 0;
#else
    return 0;
#endif
""")
def _hx_separated(hx0: wp.int32, hx1: wp.int32) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint32_t a1 = (uint32_t)hyz0[0];
    uint32_t c1 = __byte_perm((uint32_t)hyz1[0], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a2 = (uint32_t)hyz0[1];
    uint32_t c2 = __byte_perm((uint32_t)hyz1[1], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r1, r2;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
    return ((r1 | r2) != 0u) ? 1 : 0;
#else
    return 0;
#endif
""")
def _hyz_separated(hyz0: wp.vec2i, hyz1: wp.vec2i) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (idx < vert_hx.shape[0]) {
        wp::vec3 p = x.data[idx];
        uint16_t lx, hx, ly, hy, lz, hz;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(p[2]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-p[2]));
        vert_hx.data[idx] = (int32_t)((uint32_t)lx | ((uint32_t)hx << 16u));
        vert_hyz.data[idx] = wp::vec2i(
            (int32_t)((uint32_t)ly | ((uint32_t)hy << 16u)),
            (int32_t)((uint32_t)lz | ((uint32_t)hz << 16u)));
    }
    if (reference.shape[0] == 0) return;
    auto f_to_ord = [](float f) {
        int bits = __float_as_int(f);
        return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    };
    float d2 = 0.0f, sc = 1.0f;
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    if (idx < reference.shape[0]) {
        wp::vec3 p = x.data[idx];
        wp::vec3 ref = reference.data[idx];
        float rx = p[0] - ref[0], ry = p[1] - ref[1], rz = p[2] - ref[2];
        d2 = rx * rx + ry * ry + rz * rz;
        lx = hx = rx; ly = hy = ry; lz = hz = rz;
        sc = fmaxf(1.0f, fmaxf(fabsf(p[0]), fmaxf(fabsf(p[1]), fabsf(p[2]))));
        if (!isfinite(d2)) { d2 = INFINITY; lx = ly = lz = -INFINITY; hx = hy = hz = INFINITY; }
        if (!isfinite(sc)) sc = INFINITY;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, offset));
        sc = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFu, sc, offset));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, offset));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, offset));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, offset));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, offset));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, offset));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (d2 > 0.0f) atomicMax(drift_stats.data + 0, __float_as_int(d2));
        atomicMax(drift_stats.data + 1, __float_as_int(sc));
        if (isfinite(lx)) {
            atomicMin(drift_stats.data + 2, f_to_ord(lx));
            atomicMin(drift_stats.data + 3, f_to_ord(ly));
            atomicMin(drift_stats.data + 4, f_to_ord(lz));
            atomicMax(drift_stats.data + 5, f_to_ord(hx));
            atomicMax(drift_stats.data + 6, f_to_ord(hy));
            atomicMax(drift_stats.data + 7, f_to_ord(hz));
        }
    }
#endif
""")
def _update_drift_and_vert_boxes(idx: wp.int32, x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
                                 vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
                                 drift_stats: wp.array[wp.int32]): ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (bucket_ends.shape[0] < 32 || bucket_radius <= 0.0f) return total;
    float d2 = __int_as_float(drift_stats.data[0]);
    float sc = __int_as_float(drift_stats.data[1]);
    if (!isfinite(d2) || !isfinite(sc)) return total;
    auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
    float wx = ord_to_f(drift_stats.data[5]) - ord_to_f(drift_stats.data[2]);
    float wy = ord_to_f(drift_stats.data[6]) - ord_to_f(drift_stats.data[3]);
    float wz = ord_to_f(drift_stats.data[7]) - ord_to_f(drift_stats.data[4]);
    float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
    float d_bound = 2.0f * sqrtf(d2);
    if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
    float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
    float cutoff = (contact_radius + d_bound) * 1.001f + 48.0f * eps + 1.0e-5f * sc;
    static const float fracs[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int k = 0;
    if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
    if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
    if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
    if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
    int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
    return (lim < total) ? lim : total;
#else
    return total;
#endif
""")
def _contact_bucket_limit(drift_stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32],
                          bucket_radius: wp.float32, contact_radius: wp.float32,
                          is_ee: wp.int32, total: wp.int32) -> wp.int32: ...


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def build_primitive_boxes(
    x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    radius: float, drift_stats: wp.array[wp.int32],
):
    idx = wp.tid()
    _update_drift_and_vert_boxes(idx, x, reference, vert_hx, vert_hyz, drift_stats)
    if idx < face_hx.shape[0]:
        a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = radius + 48.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        blo, bhi = lo - p, hi + p
        face_hx[idx] = _pack_contact_hx(blo, bhi)
        face_hyz[idx] = _pack_contact_hyz(blo, bhi)
    if idx < edge_hx.shape[0]:
        ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
        lo = wp.min(ea, eb)
        hi = wp.max(ea, eb)
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = 0.5 * radius + 24.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        blo, bhi = lo - p, hi + p
        edge_hx[idx] = _pack_contact_hx(blo, bhi)
        edge_hyz[idx] = _pack_contact_hyz(blo, bhi)


@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.func
def _scatter_stick_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    table: StickTable, key: wp.vec2i, flip: bool,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_stick_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon, table, key, flip)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.func
def _scatter_held_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    table: StickTable, key: wp.vec2i, flip: bool,
    gradient: wp.array[wp.vec3], hold: RigidHold,
):
    """`_scatter_stick_gradient` (the same terms), and for a pair whose two sides are different parts of the mesh
    its load to `hold.pairs`, at the first vertex of each side (only a part's sum is read, `RigidStep`)."""
    active, _, load, normal = _contact_load(separation, radius, stiffness)
    if not active:
        return
    slip = _pair_slip(ids, weights, x, current, table, key, flip)
    _, slip_gradient = friction_work(slip, normal, friction * load, epsilon)
    force = slip_gradient - load * normal
    for corner in range(4):
        wp.atomic_add(gradient, ids[corner], weights[corner] * force)
    if hold.pairs.shape[0] > 0 and load > 0.0:
        if hold.part[ids[0]] != hold.part[ids[2]]:
            wp.atomic_add(hold.pairs, ids[0], load)
            wp.atomic_add(hold.pairs, ids[2], load)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, table: StickTable, gradient: wp.array[wp.vec3], hold: RigidHold,
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    vertex_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 0, vertex_count)
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        if _hx_separated(vert_hx[v_id], face_hx[face]) == 0:
            if _hyz_separated(vert_hyz[v_id], face_hyz[face]) == 0:
                ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
                hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
                if hit:
                    weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                    _scatter_held_gradient(
                        separation, ids, weights, x, current,
                        radius, stiffness, friction, epsilon, table, wp.vec2i(v_id, face), False, gradient, hold)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, table: StickTable, gradient: wp.array[wp.vec3], hold: RigidHold,
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    edge_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 1, edge_count)
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        if _hx_separated(edge_hx[first], edge_hx[second]) == 0:
            if _hyz_separated(edge_hyz[first], edge_hyz[second]) == 0:
                ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
                hit, separation, st = _ee_cull_and_closest(
                    x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
                if hit:
                    weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                    key, flip = _edge_pair_key(first, second)
                    _scatter_held_gradient(
                        separation, ids, weights, x, current,
                        radius, stiffness, friction, epsilon, table, key, flip, gradient, hold)
        row += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def combined_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    nv: int, nf: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    vertex_count = _contact_bucket_limit(
        drift_stats, bucket_ends, bucket_radius, wp.max(cloth_radius, body_radius), 0, vertex_count,
    )
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        if _hx_separated(vert_hx[v_id], face_hx[face]) == 0:
            if _hyz_separated(vert_hyz[v_id], face_hyz[face]) == 0:
                is_cc = (v_id < nv) and (face < nf)
                stiffness = cloth_stiffness if is_cc else body_stiffness
                if stiffness != 0.0:
                    radius = cloth_radius if is_cc else body_radius
                    friction = cloth_friction if is_cc else body_friction
                    ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
                    hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
                    if hit:
                        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                        _scatter_contact_gradient(
                            separation, ids, weights, x, current,
                            radius, stiffness, friction, epsilon, gradient)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def combined_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    ne: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, edge_epsilon: float, pair_counts: wp.array[int],
    drift_stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    edge_count = _contact_bucket_limit(
        drift_stats, bucket_ends, bucket_radius, wp.max(cloth_radius, body_radius), 1, edge_count,
    )
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        if _hx_separated(edge_hx[first], edge_hx[second]) == 0:
            if _hyz_separated(edge_hyz[first], edge_hyz[second]) == 0:
                is_cc = (first < ne) and (second < ne)
                stiffness = cloth_stiffness if is_cc else body_stiffness
                if stiffness != 0.0:
                    radius = cloth_radius if is_cc else body_radius
                    friction = cloth_friction if is_cc else body_friction
                    ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
                    hit, separation, st = _ee_cull_and_closest(
                        x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
                    if hit:
                        weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                        _scatter_contact_gradient(
                            separation, ids, weights, x, current,
                            radius, stiffness, friction, epsilon, gradient)
        row += stride


@wp.struct
class EnergyTrajectory:
    count: int
    gravity: float
    body_radius: float
    cloth_radius: float
    edge_epsilon: float
    dt: float
    epsilon: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    stick: StickTable  # static friction state of cloth-cloth contact (empty = none)
    body_slip: wp.array2d[wp.vec3]  # stick state of body contact (empty = none)
    mass: wp.array[float]
    faces: wp.array2d[wp.int32]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int32]
    bending_weight: wp.array[float]
    bending_state: wp.array[wp.vec3]
    edges: wp.array2d[wp.int32]
    vertices: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    first_edges: wp.array[wp.int32]
    second_edges: wp.array[wp.int32]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    slope: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    # Training only (`trajectory_gradient`, `trajectory_total_energy`; `trajectory_energy`, i.e. `Energy.evaluate`,
    # ignores them, as inference's energy values do): the collider barrier's loads, for their friction (empty =
    # none), and the Kelvin-Voigt relaxation times over dt of membrane and bending (0 = none), as `Energy.gradient`.
    barrier_load: wp.array2d[float]
    pair_planes: PairPlanes
    damping: float
    bending_damping: float
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]
    summed_gradient: wp.array[wp.vec3]


@wp.func
def trajectory_energy(index: int, t: EnergyTrajectory, gradients: bool):
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, t.gravity,
                      t.points, t.body_displacement, t.normals, t.body_radius, t.body_k,
                      t.body_friction, t.epsilon, t.body_slip, t.values, t.gradients, gradients)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.faces, t.dm, t.area, t.mu, t.bulk,
                          t.slope, t.values, t.gradients, gradients)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.hinges, t.bending_weight, t.bending_state, t.values, t.gradients, gradients)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.cloth_k,
                     t.cloth_friction, t.epsilon, t.edge_epsilon, t.stick, t.values, t.gradients, gradients)


@wp.func
def _trajectory_damping(index: int, t: EnergyTrajectory, i: int, j: int, k: int):
    """Membrane Kelvin-Voigt gradient of face `index` (i, j, k) with respect to its edge vectors, as in
    `elasticity_gradient`."""
    return stretching_damping(t.x[j] - t.x[i], t.x[k] - t.x[i], t.current[j] - t.current[i],
                              t.current[k] - t.current[i],
                              t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
                              t.area[index], t.damping * t.mu, t.damping * (t.bulk - t.mu))


@wp.func
def _trajectory_bending(index: int, t: EnergyTrajectory, values: bool):
    """Hinge `index`: bending value and gradient, with the Kelvin-Voigt term in the gradient as in
    `elasticity_gradient`."""
    h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
    rate = float(0.0)
    start_angle = float(0.0)
    if t.bending_damping > 0.0:
        ok, start_angle = dihedral_angle(t.current[h0], t.current[h1], t.current[h2], t.current[h3])
        if ok:
            rate = t.bending_damping
    return damped_bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index],
                          hinge_state(t.bending_state, index), rate, start_angle, values, True)


@wp.func
def trajectory_gradient(index: int, t: EnergyTrajectory):
    if index < t.x.shape[0]:
        total = t.mass[index] * (t.x[index] - t.inertial[index]) / (t.dt * t.dt)
        total[1] += t.gravity * t.mass[index]
        if t.points.shape[0] > 0:
            rim_planes(index, t.x[index], t.pair_planes, t.points, t.body_displacement, t.normals)
            _, _, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon, t.body_slip)
            total += contact_grad + slip_grad
            if t.barrier_load.shape[0] > 0:
                total += _barrier_friction(index, t.x[index], t.current[index], t.body_displacement, t.normals,
                                           t.body_friction, t.epsilon, t.body_slip, t.barrier_load)
                total += _pair_friction(index, t.x[index], t.current[index], t.body_friction, t.epsilon,
                                        t.pair_planes)
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        _, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, False, True)
        if t.damping > 0.0:
            d1, d2 = _trajectory_damping(index, t, i, j, k)
            g1 += d1
            g2 += d2
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        _, gi, gj, gk, gl = _trajectory_bending(index, t, False)
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            key, flip = _pair_key(index, t.vertices.shape[0], t.vertices, t.face_ids, t.first_edges, t.second_edges)
            _scatter_stick_gradient(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon, t.stick, key, flip, t.summed_gradient)


@wp.func
def trajectory_total_energy(index: int, t: EnergyTrajectory):
    e_sum = float(0.0)
    if index < t.x.shape[0]:
        displacement = t.x[index] - t.inertial[index]
        inv_dt2 = 1.0 / (t.dt * t.dt)
        m = t.mass[index]
        e_sum += 0.5 * m * wp.dot(displacement, displacement) * inv_dt2
        e_sum += t.gravity * m * t.x[index][1]
        total = m * displacement * inv_dt2
        total[1] += t.gravity * m
        if t.points.shape[0] > 0:
            rim_planes(index, t.x[index], t.pair_planes, t.points, t.body_displacement, t.normals)
            energy, work, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon, t.body_slip)
            e_sum += energy + work
            total += contact_grad + slip_grad
            if t.barrier_load.shape[0] > 0:  # its friction work stays out of the value, as in `Energy.evaluate`
                total += _barrier_friction(index, t.x[index], t.current[index], t.body_displacement, t.normals,
                                           t.body_friction, t.epsilon, t.body_slip, t.barrier_load)
                total += _pair_friction(index, t.x[index], t.current[index], t.body_friction, t.epsilon,
                                        t.pair_planes)
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        value, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, True, True)
        if t.damping > 0.0:  # gradient only: a dissipation potential, not in the value (`Energy.evaluate`)
            d1, d2 = _trajectory_damping(index, t, i, j, k)
            g1 += d1
            g2 += d2
        e_sum += value
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        value, gi, gj, gk, gl = _trajectory_bending(index, t, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            key, flip = _pair_key(index, t.vertices.shape[0], t.vertices, t.face_ids, t.first_edges, t.second_edges)
            active, value, work, contact_force, slip_gradient = _cloth_stick_terms(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon, t.stick, key, flip)
            if active:
                e_sum += value + work
                force = contact_force + slip_gradient
                for corner in range(4):
                    wp.atomic_add(t.summed_gradient, ids[corner], weights[corner] * force)
            elif not wp.isfinite(value):
                e_sum += value
    if e_sum != 0.0 or not wp.isfinite(e_sum):
        wp.atomic_add(t.values, 0, index % t.values.shape[1], e_sum)


@wp.kernel(grid_stride=True)
def physical_values(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, False)


@wp.kernel(grid_stride=True)
def physical_energy(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, True)
