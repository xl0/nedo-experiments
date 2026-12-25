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
K_i is what the gradient kernels leave in `RigidHold.anchor`: attachment springs and, per contact with a collider,
the penalty's curvature along the normal and friction's stiffness across it (`contact_stiffness`). The vertices
move by q's translation and rotation, and the network is given the gradient predicted there, g + (M / h^2 + K) J q,
so it solves what is left: one gradient evaluation per iteration, one DAT truncation of both moves together. The
network's history holds its own share of the move.

A body that touches another part of the mesh (`RigidHold.pairs`) takes no step in that iteration: its rigid
motion is coupled to the other body's, and solving each against the others where they are (with the contact's
stiffness in the matrix, once or twice) overshoots: stacks of sheets solved 1.2-4.5 x worse, a light sheet between
two heavy balls thrown up at 4 m/s (jelly, 7 of 26 runs at K = 30-120).

Nor does a body in contact with more than one collider (`RigidHold.colliders`): what holds it between them is
stiff where they touch it, and the cloth gives there, not the body. A vertex a wall presses on (its penalty
0.7-7 N, the sheet's weight 0.18 N) is a net force on the body, the step moves all of it, the network moves it
back, and the two go on for as many iterations as there are (600 did not solve a step that 100 solve without)
while the vertex stays: `crumple`'s edges at 2-6 rest lengths in 12 of 32 runs.

The network's updates carry rigid motion of their own (a tenth to most of an update, mass-weighted). The next
iteration's step takes it back; `project` takes it out of a time step's last update for the bodies nothing holds,
so that their steps end with net force and torque balanced (momentum to float precision).

Per time step (`start`): the start guess extrapolates every vertex along its own velocity, which turns a body by
stretching it (angle^2 / 2 per step: forces far above a stiff body's loads). The turn in the guess is made a
proper rotation.

Launches per call: the sums (`_reduce`, a Triton program per tile of a body's vertices), the solve (a thread per
body), the move (a thread per vertex).
"""
import numpy as np
import torch
import triton
import triton.language as tl
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..energy import StitchEnergy
from ..energy.kernels import RigidHold
from ..warp_utils import KernelLauncher, from_torch, warp_stream

FREE, POINT, AXIS = 0, 1, 2  # what a body's pins leave: all six motions, turns about a point, turns about a line
_SUMS = 30  # A's blocks tt (6, upper triangle), tw (9), ww (6), the right-hand side (6); the load of other parts;
# the lowest and the highest index of the colliders in contact
vec27d = wp.types.vector(length=27, dtype=wp.float64)


@triton.jit
def _reduce(X, G, MASS, ANCHOR, COLLIDERS, PAIRS, ORDER, TILES, PART, inertia, ROWS: tl.constexpr,
            HELD: tl.constexpr):
    """One program per tile of TILES = (first, end, origin vertex): the vertices ORDER[first:end] of one body.
    PART[tile] = their sums of A = J^T W J and of -J^T g, with J q = t + w x r, r from the body's origin
    vertex, and W = m inertia, + ANCHOR if HELD >= 1; their sum of PAIRS if HELD == 2 (else 0); the lowest and
    the highest of their COLLIDERS (`RigidHold`) if HELD >= 1 (else 1e9, -1)."""
    pid = tl.program_id(0)
    first = tl.load(TILES + 3 * pid)
    end = tl.load(TILES + 3 * pid + 1)
    origin = tl.load(TILES + 3 * pid + 2)
    slots = first + tl.arange(0, ROWS)
    valid = slots < end
    rows = tl.load(ORDER + slots, valid, 0)
    # (float32: in float64 these sums cost 13-34 % of a step; `_resolved` drops what they cannot resolve)
    rx = tl.load(X + rows * 3, valid, 0.0) - tl.load(X + origin * 3)
    ry = tl.load(X + rows * 3 + 1, valid, 0.0) - tl.load(X + origin * 3 + 1)
    rz = tl.load(X + rows * 3 + 2, valid, 0.0) - tl.load(X + origin * 3 + 2)
    gx = tl.load(G + rows * 3, valid, 0.0)
    gy = tl.load(G + rows * 3 + 1, valid, 0.0)
    gz = tl.load(G + rows * 3 + 2, valid, 0.0)
    m = tl.load(MASS + rows, valid, 0.0) * inertia
    # W (symmetric), zero outside the tile
    w00, w11, w22 = m, m, m
    w01, w02, w12 = m * 0.0, m * 0.0, m * 0.0
    if HELD >= 1:
        w00 += tl.load(ANCHOR + rows * 9, valid, 0.0)
        w01 += tl.load(ANCHOR + rows * 9 + 1, valid, 0.0)
        w02 += tl.load(ANCHOR + rows * 9 + 2, valid, 0.0)
        w11 += tl.load(ANCHOR + rows * 9 + 4, valid, 0.0)
        w12 += tl.load(ANCHOR + rows * 9 + 5, valid, 0.0)
        w22 += tl.load(ANCHOR + rows * 9 + 8, valid, 0.0)
    # W S, with S = skew(r): w x r = -S w
    s00, s01, s02 = w01 * rz - w02 * ry, w02 * rx - w00 * rz, w00 * ry - w01 * rx
    s10, s11, s12 = w11 * rz - w12 * ry, w12 * rx - w01 * rz, w01 * ry - w11 * rx
    s20, s21, s22 = w12 * rz - w22 * ry, w22 * rx - w02 * rz, w02 * ry - w12 * rx
    out = PART + 30 * pid
    touch = m * 0.0
    if HELD == 2:
        touch = tl.load(PAIRS + rows, valid, 0.0)
    tl.store(out + 27, tl.sum(touch, 0))
    lowest, highest = m * 0.0 + 1.0e9, m * 0.0 - 1.0
    if HELD >= 1:
        lowest = tl.load(COLLIDERS + rows * 2, valid, 1.0e9)
        highest = tl.load(COLLIDERS + rows * 2 + 1, valid, -1.0)
    tl.store(out + 28, tl.min(lowest, 0))
    tl.store(out + 29, tl.max(highest, 0))
    tl.store(out + 0, tl.sum(w00, 0))
    tl.store(out + 1, tl.sum(w01, 0))
    tl.store(out + 2, tl.sum(w02, 0))
    tl.store(out + 3, tl.sum(w11, 0))
    tl.store(out + 4, tl.sum(w12, 0))
    tl.store(out + 5, tl.sum(w22, 0))
    # the tw block, -W S
    tl.store(out + 6, tl.sum((-s00), 0))
    tl.store(out + 7, tl.sum((-s01), 0))
    tl.store(out + 8, tl.sum((-s02), 0))
    tl.store(out + 9, tl.sum((-s10), 0))
    tl.store(out + 10, tl.sum((-s11), 0))
    tl.store(out + 11, tl.sum((-s12), 0))
    tl.store(out + 12, tl.sum((-s20), 0))
    tl.store(out + 13, tl.sum((-s21), 0))
    tl.store(out + 14, tl.sum((-s22), 0))
    # the ww block, S^T W S
    tl.store(out + 15, tl.sum((rz * s10 - ry * s20), 0))
    tl.store(out + 16, tl.sum((rz * s11 - ry * s21), 0))
    tl.store(out + 17, tl.sum((rz * s12 - ry * s22), 0))
    tl.store(out + 18, tl.sum((rx * s21 - rz * s01), 0))
    tl.store(out + 19, tl.sum((rx * s22 - rz * s02), 0))
    tl.store(out + 20, tl.sum((ry * s02 - rx * s12), 0))
    # -J^T g: the force, and its torque about the origin vertex
    tl.store(out + 21, tl.sum((-gx), 0))
    tl.store(out + 22, tl.sum((-gy), 0))
    tl.store(out + 23, tl.sum((-gz), 0))
    tl.store(out + 24, tl.sum((rz * gy - ry * gz), 0))
    tl.store(out + 25, tl.sum((rx * gz - rz * gx), 0))
    tl.store(out + 26, tl.sum((ry * gx - rx * gy), 0))


@wp.func
def _resolved(a: wp.mat33d, scale: wp.vec3d, b: wp.vec3d):
    """x of a x = b for a symmetric a, by LDL^T, with an unknown left at zero if its pivot is below 1e-4 of its
    `scale`. For the turn of a body: a = what resists the turn once the body may also shift (the ww block less
    the shift's part), scale = the ww block's diagonal. Both come from float32 sums (`_reduce`), so a pivot that
    small is not resolved: a body held at one spot by a contact far stiffer than its inertia turns about it
    against its inertia alone; that turn is left to the network."""
    tiny = wp.float64(1.0e-4)
    zero = wp.float64(0.0)
    d0 = a[0, 0]
    k0 = zero
    if d0 > tiny * scale[0]:
        k0 = wp.float64(1.0) / d0
    l10 = a[1, 0] * k0
    l20 = a[2, 0] * k0
    d1 = a[1, 1] - l10 * a[1, 0]
    k1 = zero
    if d1 > tiny * scale[1]:
        k1 = wp.float64(1.0) / d1
    l21 = (a[2, 1] - l20 * a[1, 0]) * k1
    d2 = a[2, 2] - l20 * a[2, 0] - l21 * (a[2, 1] - l20 * a[1, 0])
    k2 = zero
    if d2 > tiny * scale[2]:
        k2 = wp.float64(1.0) / d2
    y1 = b[1] - l10 * b[0]
    y2 = b[2] - l20 * b[0] - l21 * y1
    x2 = y2 * k2
    x1 = y1 * k1 - l21 * x2
    x0 = b[0] * k0 - l10 * x1 - l20 * x2
    return wp.vec3d(x0, x1, x2)


@wp.kernel(enable_backward=False)
def _rigid_solve(
    x: wp.array[wp.vec3], kind: wp.array[wp.int32], origin: wp.array[wp.int32], second: wp.array[wp.int32],
    reach: wp.array[float], limit: float, tiles: wp.array[wp.vec2i], part: wp.array2d[float],
    motion: wp.array2d[wp.vec3], unheld: wp.array[float],
):
    """motion[b] = (t, w): the Newton step of body b's rigid motion from the sums of its tiles (`_reduce`;
    tiles[b] = first tile, count), within what its pins leave, shortened so that no vertex moves farther than
    `limit`. A turn that the sums do not resolve is not taken (`_resolved`). A body under load from another part
    of the mesh does not move, nor one in contact with more than one collider (module docstring).
    `unheld` (empty = all others move): per body, the trace of its matrix's tt block if nothing holds it (3 x its
    mass x inertia); a body with more, i.e. held by a contact or an attachment, does not move."""
    b = wp.tid()
    s = vec27d()
    touch = float(0.0)
    lowest = float(1.0e9)
    highest = float(-1.0)
    for tile in range(tiles[b][0], tiles[b][0] + tiles[b][1]):
        for k in range(27):
            s[k] += wp.float64(part[tile, k])
        touch += part[tile, 27]
        lowest = wp.min(lowest, part[tile, 28])
        highest = wp.max(highest, part[tile, 29])
    if (touch > 0.0 or highest > lowest
            or (unheld.shape[0] > 0 and s[0] + s[3] + s[5] > wp.float64(1.0001 * unheld[b]))):
        motion[b, 0] = wp.vec3(0.0)
        motion[b, 1] = wp.vec3(0.0)
        return
    att = wp.mat33d(s[0], s[1], s[2], s[1], s[3], s[4], s[2], s[4], s[5])
    atw = wp.mat33d(s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14])
    aww = wp.mat33d(s[15], s[16], s[17], s[16], s[18], s[19], s[17], s[19], s[20])
    force = wp.vec3d(s[21], s[22], s[23])
    torque = wp.vec3d(s[24], s[25], s[26])
    shift = wp.vec3d()
    turn = wp.vec3d()
    scale = wp.vec3d(aww[0, 0], aww[1, 1], aww[2, 2])
    if kind[b] == AXIS:  # one unknown: the turn about the line through two pins
        line = wp.vec3d(wp.normalize(x[second[b]] - x[origin[b]]))
        over = wp.dot(line, aww * line)
        if over > wp.float64(0.0):
            turn = line * (wp.dot(line, torque) / over)
    elif kind[b] == POINT:  # turns about the pin only
        turn = _resolved(aww, scale, torque)
    elif wp.determinant(att) > wp.float64(0.0):
        inverse = wp.inverse(att)
        turn = _resolved(aww - wp.transpose(atw) * inverse * atw, scale, torque - wp.transpose(atw) * (inverse * force))
        shift = inverse * (force - atw * turn)
    t = wp.vec3(shift)
    w = wp.vec3(turn)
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
        gradient[i] += mass[i] * inertia * d + anchor[i] * d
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
        kinds, origins, seconds, reaches, sizes = [], [], [], [], []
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
            sizes.append(len(free))
        self.count = len(kinds)

        def tensor(values, dtype):
            return torch.tensor(np.asarray(values), dtype=dtype, device=device)

        self.part = tensor(part, torch.int32)
        self.body = tensor(body, torch.int32)  # per vertex: its body, -1 if pinned or in none
        self.kind = tensor(kinds, torch.int32)
        self.origin = tensor(origins, torch.int32)  # per body: the vertex its motion is about (a pin, if it has one)
        self.second = tensor(seconds, torch.int32)  # AXIS: a second pin on the line
        self.reach = tensor(reaches, torch.float32)  # per body: bound of a vertex's distance from the origin vertex
        mass = model.vertex_mass.double().cpu().numpy()
        self.weight = tensor([mass[body == b].sum() for b in range(self.count)], torch.float32)  # per body: its mass
        # The sums: the bodies' vertices back to back in `order`, cut into tiles of `rows` (at most 4 tiles for
        # the largest body, so that a body's solve reads few; one Triton program per tile).
        self.rows = min(max(64, triton.next_power_of_2(triton.cdiv(max(sizes, default=1), 4))), 4096)
        self.order = tensor(np.argsort(body, kind="stable")[np.count_nonzero(body < 0):], torch.int32)
        tiles, spans, first = [], [], 0
        for size, origin in zip(sizes, origins):
            spans.append((len(tiles), triton.cdiv(size, self.rows)))
            tiles += [(at, min(at + self.rows, first + size), origin) for at in range(first, first + size, self.rows)]
            first += size
        self.tiles = tensor(tiles, torch.int32).reshape(-1, 3)  # (first, end, the body's origin vertex) in `order`
        self.spans = tensor(spans, torch.int32).reshape(-1, 2)  # per body: (first tile, tiles)
        self.sums = torch.zeros((max(len(tiles), 1), _SUMS), device=device)
        self.motion = model.rest.new_zeros((max(self.count, 1), 2, 3))
        self.anchor = model.rest.new_zeros((n, 3, 3))
        self.colliders = model.rest.new_zeros((n, 2))
        self.pairs = model.rest.new_zeros(n if part.max() > 0 else 0)  # (a mesh of one part has none)
        self.held = 2 if len(self.pairs) else 1  # `_reduce`'s HELD in the iterations
        self.limit = float(solver.dat.radius) if solver.dat is not None else 1.0e30
        # ... and of the motion taken out of a time step's last update, which DAT does not see: only bodies that
        # nothing holds get it, so what they could run into is a contact radius away or more
        self.settle = 0.5 * min(model.config.body_contact_radius, model.config.cloth_contact_radius)
        hold = RigidHold()  # a new one: launch descriptors cache structs by identity
        hold.part = from_torch(self.part)
        hold.spring = from_torch(spring)
        hold.anchor = from_torch(self.anchor, dtype=wp.mat33)
        hold.colliders = from_torch(self.colliders, dtype=wp.vec2)
        hold.pairs = from_torch(self.pairs)
        self._spring = spring
        self.energy.rigid_hold = hold

    def _motion(self, positions, gradient, held, limit, free_only=False):
        """self.motion = each body's rigid step from `gradient` at `positions`; `held`: with the hold (`anchor`)
        in the matrix and none for a body that touches another; `free_only`: none for a body that a contact or
        an attachment holds either."""
        inertia = 1.0 / self.energy.inertia_dt ** 2
        _reduce[(len(self.tiles),)](
            positions, gradient, self.model.vertex_mass, self.anchor, self.colliders, self.pairs, self.order,
            self.tiles, self.sums, inertia, self.rows, self.held if held else 0, num_warps=4)
        self.launcher.launch(_rigid_solve, self.count, [
            (positions, wp.vec3), self.kind, self.origin, self.second, self.reach, limit, (self.spans, wp.vec2i),
            self.sums, (self.motion, wp.vec3), 3.0 * inertia * self.weight if free_only else self.weight[:0]])

    @torch.no_grad()
    def __call__(self, positions, gradient, limit=None, free_only=False):
        """The rigid-motion step from `gradient` (N, 3) at `positions`, which the energy's `gradient` call made
        (it left the hold): returns the positions after it and turns `gradient` (in place) into the one
        predicted there. `limit` (default: the DAT ball), `free_only`: see `_rigid_solve`, `_motion`."""
        limit = self.limit if limit is None else limit
        if not self.count:
            return positions
        moved = torch.empty_like(positions)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._motion(positions, gradient, True, limit, free_only)
            self.launcher.launch(_rigid_apply, len(positions), [
                (positions, wp.vec3), self.energy.static[0], 1.0 / self.energy.inertia_dt ** 2, self.body,
                self.origin, (self.anchor, wp.mat33), (self.motion, wp.vec3), (gradient, wp.vec3),
                (moved, wp.vec3)])
        return moved

    @torch.no_grad()
    def project(self, positions, update):
        """What to add to `positions`, a time step's end, to take the rigid motion out of the network's last
        `update` (N, 3): for the bodies nothing holds (there the rigid steps are exact, so that motion is an
        error; mass-weighted: the rigid step from the gradient the update makes, M u / h^2). DAT does not see
        this move: at most `settle` per vertex."""
        made = self.model.vertex_mass[:, None] * update / self.energy.inertia_dt ** 2
        return self(positions, made, self.settle, True) - positions

    @torch.no_grad()
    def start(self, positions, target):
        """A start guess `target` for the step from `positions`, with each body's turn made a proper rotation (as
        a new tensor). The turn: the rigid motion nearest (mass-weighted) to the guess's displacement."""
        if not self.count:
            return target
        pull = self.model.vertex_mass[:, None] * (positions - target) / self.energy.inertia_dt ** 2
        start = torch.empty_like(target)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._motion(positions, pull, False, 1.0e30)
            self.launcher.launch(_rigid_start, len(positions), [
                (positions, wp.vec3), (target, wp.vec3), self.body, self.origin, (self.motion, wp.vec3),
                (start, wp.vec3)])
        return start
