"""Rigid-motion step of the solver's iterations (`solver.rigid_step`).

The network moves information one vertex per iteration and sizes its move with one step scale per optimizer group,
so a body's softest modes, moving or turning as a whole, are the last to be solved. Those modes have a closed
form: elastic energy does not change under a rigid motion, so within them the step's Hessian is the inertia M / h^2
plus what holds the body from outside (contact, friction, attachments), and the Newton step is a 6 x 6 solve per
body from sums over its vertices.

A body is a connected part of the mesh (stitches connect). Its rigid motions are those its pins leave: all six,
the turns about one pinned point, the turn about a line of pins, or none (then it is no body here).

Per iteration, from the gradient g at x (`RigidStep.__call__`):
    A q = -J^T g,   A = sum_i J_i^T W_i J_i,   W_i = m_i / h^2 + K_i,   J_i q = t + w x (x_i - o)
K_i = `RigidHold.anchor`, which the gradient kernels leave: attachment springs, and per contact with a collider
or with another part of the mesh the penalty's curvature along the normal and friction's stiffness across it
(`contact_stiffness`; a contact pair's goes to its vertices by their weights: bodies in mutual contact are solved
one by one, each against the others where they are). The vertices move by q's translation and rotation, and the
network is given the gradient predicted there, g + W J q, so it solves what is left: one gradient evaluation per
iteration, one DAT truncation of both moves together. The network's history holds its own share of the move.

The network's updates carry rigid motion of their own (20-80 % of an update, mass-weighted): the next iteration's
step takes it back, and `project` takes it out of a time step's last update, so that a step ends with every
body's net force and torque balanced.

Per time step (`start`): the start guess extrapolates every vertex along its own velocity, which turns a body by
stretching it (angle^2 / 2 per step: forces far above a stiff body's loads). The turn in the guess is made a
proper rotation.
"""
import numpy as np
import torch
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..energy import StitchEnergy
from ..energy.kernels import RigidHold
from ..warp_utils import KernelLauncher, from_torch, warp_stream

STRIPES = 16  # accumulators per body, so that a body's vertices do not all add to one address
_SUMS = 27  # upper triangle of A's blocks (tt 6, tw 9, ww 6) and the right-hand side (6)
FREE, POINT, AXIS = 0, 1, 2  # what a body's pins leave: all six motions, turns about a point, turns about a line

mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
vec6d = wp.types.vector(length=6, dtype=wp.float64)
vec27d = wp.types.vector(length=27, dtype=wp.float64)


@wp.kernel(enable_backward=False)
def _rigid_sums(
    x: wp.array[wp.vec3], gradient: wp.array[wp.vec3], mass: wp.array[float], inertia: float,
    body: wp.array[wp.int32], origin: wp.array[wp.int32], anchor: wp.array[wp.mat33],
    sums: wp.array2d[wp.float64],
):
    """Per body (and stripe): A = sum J^T W J and -J^T g over its free vertices, W = m inertia + anchor,
    J q = t + w x r, r from the body's origin vertex."""
    i = wp.tid()
    b = body[i]
    if b < 0:
        return
    r = x[i] - x[origin[b]]
    w = (mass[i] * inertia) * wp.identity(3, float)
    if anchor.shape[0] > 0:
        w += anchor[i]
    turn = wp.skew(r)  # w x r = -turn w
    tw = -w * turn
    ww = wp.transpose(turn) * w * turn
    g = gradient[i]
    torque = -wp.cross(r, g)
    row = b * STRIPES + (i & (STRIPES - 1))
    k = int(0)
    for a in range(3):
        for c in range(a, 3):
            wp.atomic_add(sums, row, k, wp.float64(w[a, c]))
            k += 1
    for a in range(3):
        for c in range(3):
            wp.atomic_add(sums, row, k, wp.float64(tw[a, c]))
            k += 1
    for a in range(3):
        for c in range(a, 3):
            wp.atomic_add(sums, row, k, wp.float64(ww[a, c]))
            k += 1
    for a in range(3):
        wp.atomic_add(sums, row, 21 + a, wp.float64(-g[a]))
        wp.atomic_add(sums, row, 24 + a, wp.float64(torque[a]))


@wp.kernel(enable_backward=False)
def _rigid_solve(
    x: wp.array[wp.vec3], kind: wp.array[wp.int32], origin: wp.array[wp.int32], second: wp.array[wp.int32],
    reach: wp.array[float], limit: float, sums: wp.array2d[wp.float64], motion: wp.array2d[wp.vec3],
):
    """motion[b] = (t, w): the Newton step of body b's rigid motion from its sums (which are zeroed), within what
    its pins leave, shortened so that no vertex moves farther than `limit`."""
    b = wp.tid()
    total = vec27d()
    for stripe in range(STRIPES):
        for k in range(27):
            total[k] += sums[b * STRIPES + stripe, k]
            sums[b * STRIPES + stripe, k] = wp.float64(0.0)
    A = mat66d()
    k = int(0)
    for a in range(3):
        for c in range(a, 3):
            A[a, c] = total[k]
            A[c, a] = total[k]
            k += 1
    for a in range(3):
        for c in range(3):
            A[a, 3 + c] = total[k]
            A[3 + c, a] = total[k]
            k += 1
    for a in range(3):
        for c in range(a, 3):
            A[3 + a, 3 + c] = total[k]
            A[3 + c, 3 + a] = total[k]
            k += 1
    rhs = vec6d()
    for a in range(6):
        rhs[a] = total[21 + a]
    q = vec6d()
    if kind[b] == AXIS:  # one unknown: the turn about the line through two pins
        line = wp.normalize(x[second[b]] - x[origin[b]])
        along = float(0.0)
        over = float(0.0)
        for a in range(3):
            along += line[a] * float(rhs[3 + a])
            for c in range(3):
                over += line[a] * float(A[3 + a, 3 + c]) * line[c]
        if over > 0.0:
            for a in range(3):
                q[3 + a] = wp.float64(line[a] * along / over)
    else:
        first = int(0)
        if kind[b] == POINT:  # turns about the pin only
            first = 3
        # LDL^T of the block from `first`; a pivot that is not positive drops its unknown
        L = mat66d()
        pivot = vec6d()
        D = vec6d()  # 1 / pivot
        for j in range(first, 6):
            d = A[j, j]
            for m in range(first, j):
                d -= L[j, m] * L[j, m] * pivot[m]
            if d > wp.float64(1.0e-12) * A[j, j]:
                pivot[j] = d
                D[j] = wp.float64(1.0) / d
            for n in range(j + 1, 6):
                s = A[n, j]
                for m in range(first, j):
                    s -= L[n, m] * L[j, m] * pivot[m]
                L[n, j] = s * D[j]
        for j in range(first, 6):
            s = rhs[j]
            for m in range(first, j):
                s -= L[j, m] * q[m]
            q[j] = s
        for j in range(first, 6):
            q[j] = q[j] * D[j]
        for jj in range(first, 6):
            j = 5 + first - jj
            s = q[j]
            for m in range(j + 1, 6):
                s -= L[m, j] * q[m]
            q[j] = s
    t = wp.vec3(float(q[0]), float(q[1]), float(q[2]))
    w = wp.vec3(float(q[3]), float(q[4]), float(q[5]))
    farthest = wp.length(t) + wp.length(w) * reach[b]
    if not wp.isfinite(farthest):
        t = wp.vec3(0.0)
        w = wp.vec3(0.0)
    elif farthest > limit:
        t *= limit / farthest
        w *= limit / farthest
    motion[b, 0] = t
    motion[b, 1] = w


@wp.func
def _turn(w: wp.vec3, r: wp.vec3, straight: float):
    """Displacement of the point at r under the rotation by the vector w about the origin, less `straight` times
    its linear part w x r."""
    square = wp.dot(w, w)
    sine = 1.0 - square / 6.0  # sin(a) / a and (1 - cos(a)) / a^2
    cosine = 0.5 - square / 24.0
    if square > 1.0e-4:
        angle = wp.sqrt(square)
        sine = wp.sin(angle) / angle
        cosine = (1.0 - wp.cos(angle)) / square
    turned = wp.cross(w, r)
    return (sine - straight) * turned + cosine * wp.cross(w, turned)


@wp.kernel(enable_backward=False)
def _rigid_apply(
    x: wp.array[wp.vec3], mass: wp.array[float], inertia: float,
    body: wp.array[wp.int32], origin: wp.array[wp.int32], anchor: wp.array[wp.mat33],
    motion: wp.array2d[wp.vec3], gradient: wp.array[wp.vec3], moved: wp.array[wp.vec3],
):
    """moved = x after each body's rigid motion (a proper rotation about its origin vertex); `gradient` becomes
    the one predicted there."""
    i = wp.tid()
    b = body[i]
    p = x[i]
    if b >= 0:
        d = motion[b, 0] + _turn(motion[b, 1], p - x[origin[b]], 0.0)
        change = mass[i] * inertia * d
        if anchor.shape[0] > 0:
            change += anchor[i] * d
        gradient[i] += change
        p += d
    moved[i] = p


@wp.kernel(enable_backward=False)
def _rigid_start(
    x: wp.array[wp.vec3], target: wp.array[wp.vec3], body: wp.array[wp.int32], origin: wp.array[wp.int32],
    motion: wp.array2d[wp.vec3], start: wp.array[wp.vec3],
):
    """start = `target` (a start guess for the step from x) with each body's turn in it made a proper rotation:
    plus what the rotation by motion[b, 1] moves a vertex beyond the straight displacement w x r."""
    i = wp.tid()
    b = body[i]
    p = target[i]
    if b >= 0:
        p += _turn(motion[b, 1], x[i] - x[origin[b]], 1.0)
    start[i] = p


class RigidStep:
    """The bodies of a solver's mesh and the rigid-motion step of each (module docstring). Built once the solver's
    energy is final (stitches join parts, attachments hold vertices); it sets the energy's `rigid_hold`."""

    def __init__(self, solver):
        model = solver.model
        device = model.rest.device
        n = len(model.rest)
        self.model = model
        self.energy = solver.base_energy
        self.launcher = KernelLauncher()

        edges = (model.edges if model.graph_edges is None else model.graph_edges).cpu().numpy()
        spring = model.rest.new_empty(0)
        if isinstance(solver.energy, StitchEnergy):
            stitch = solver.energy
            if len(stitch.indices):
                rows = stitch.indices.cpu().numpy()
                edges = np.concatenate((edges, rows[:, [0, 1]], rows[:, [0, 2]]))
            if len(stitch.attachment_ids):
                spring = model.rest.new_zeros(n).index_add_(0, stitch.attachment_ids, torch.full(
                    (len(stitch.attachment_ids),), float(stitch.attachment_stiffness), device=device))
        _, part = connected_components(
            coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)

        rest = model.rest.double().cpu().numpy()
        pinned = model.pinned.cpu().numpy()
        body = np.full(n, -1, dtype=np.int32)
        kinds, origins, seconds, reaches = [], [], [], []
        for label in range(part.max() + 1):
            members = np.flatnonzero(part == label)
            free, pins = members[~pinned[members]], members[pinned[members]]
            if len(free) < 3:
                continue
            extent = np.ptp(rest[members], axis=0).max()
            kind, origin, second = FREE, free[0], free[0]
            if len(pins):
                # the pins' spread: at one point, along a line, or wider (then no rigid motion is left)
                offsets = rest[pins] - rest[pins].mean(0)
                spread = np.linalg.svd(offsets, compute_uv=False)
                along = offsets @ np.linalg.svd(offsets)[2][0]
                origin, second = pins[along.argmin()], pins[along.argmax()]
                if spread[0] <= 1e-6 * extent:
                    kind = POINT
                elif len(spread) < 2 or spread[1] <= 1e-6 * spread[0]:
                    kind = AXIS
                else:
                    continue
            body[free] = len(kinds)
            kinds.append(kind)
            origins.append(origin)
            seconds.append(second)
            reaches.append(1.5 * np.linalg.norm(rest[members] - rest[origin], axis=1).max())
        self.count = len(kinds)

        def tensor(values, dtype):
            return torch.tensor(np.asarray(values), dtype=dtype, device=device)

        self.part = tensor(part, torch.int32)
        self.body = tensor(body, torch.int32)  # per vertex: its body, -1 if pinned or in none
        self.kind = tensor(kinds, torch.int32)
        self.origin = tensor(origins, torch.int32)  # per body: the vertex its motion is about (a pin, if it has one)
        self.second = tensor(seconds, torch.int32)  # AXIS: a second pin on the line
        self.reach = tensor(reaches, torch.float32)  # per body: bound of a vertex's distance from the origin vertex
        self.sums = torch.zeros((max(self.count, 1) * STRIPES, _SUMS), dtype=torch.float64, device=device)
        self.motion = model.rest.new_zeros((max(self.count, 1), 2, 3))
        self.anchor = model.rest.new_zeros((n, 3, 3))
        self._no_anchor = model.rest.new_zeros((0, 3, 3))
        self.limit = float(solver.dat.radius) if solver.dat is not None else 1.0e30
        hold = RigidHold()  # a new one: launch descriptors cache structs by identity
        hold.part = from_torch(self.part)
        hold.spring = from_torch(spring)
        hold.anchor = from_torch(self.anchor, dtype=wp.mat33)
        self._spring = spring
        self.energy.rigid_hold = hold

    def _motion(self, positions, gradient, anchor, limit):
        """self.motion = each body's rigid step from `gradient` at `positions`."""
        self.launcher.launch(_rigid_sums, len(positions), [
            (positions, wp.vec3), (gradient, wp.vec3), self.energy.static[0], 1.0 / self.energy.inertia_dt ** 2,
            self.body, self.origin, (anchor, wp.mat33), self.sums])
        self.launcher.launch(_rigid_solve, self.count, [
            (positions, wp.vec3), self.kind, self.origin, self.second, self.reach, limit, self.sums,
            (self.motion, wp.vec3)])

    @torch.no_grad()
    def __call__(self, positions, gradient):
        """The rigid-motion step from `gradient` (N, 3) at `positions`, which the energy's `gradient` call made
        (it left `anchor`): returns the positions after it and turns `gradient` (in place) into the one
        predicted there."""
        if not self.count:
            return positions
        moved = torch.empty_like(positions)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._motion(positions, gradient, self.anchor, self.limit)
            self.launcher.launch(_rigid_apply, len(positions), [
                (positions, wp.vec3), self.energy.static[0], 1.0 / self.energy.inertia_dt ** 2, self.body,
                self.origin, (self.anchor, wp.mat33), (self.motion, wp.vec3), (gradient, wp.vec3),
                (moved, wp.vec3)])
        return moved

    @torch.no_grad()
    def project(self, positions, update):
        """What takes the rigid motion out of `update` (N, 3) at `positions`, in the metric of the last
        `__call__`'s matrix: the rigid step from the gradient the update makes, W u."""
        made = self.model.vertex_mass[:, None] * update / self.energy.inertia_dt ** 2
        made = made + (self.anchor @ update[:, :, None])[:, :, 0]
        return self(positions, made) - positions

    @torch.no_grad()
    def start(self, positions, target):
        """A start guess `target` for the step from `positions`, with each body's turn made a proper rotation (as
        a new tensor). The turn: the rigid motion nearest (mass-weighted) to the guess's displacement."""
        if not self.count:
            return target
        pull = self.model.vertex_mass[:, None] * (positions - target) / self.energy.inertia_dt ** 2
        start = torch.empty_like(target)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._motion(positions, pull, self._no_anchor, 1.0e30)
            self.launcher.launch(_rigid_start, len(positions), [
                (positions, wp.vec3), (target, wp.vec3), self.body, self.origin, (self.motion, wp.vec3),
                (start, wp.vec3)])
        return start
