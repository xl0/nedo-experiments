import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..collision.body import allocate_pair_planes
from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    EnergyTrajectory,
    RigidHold,
    StickTable,
    body_slip_commit,
    body_wrench_kernel,
    build_primitive_boxes,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elasticity_gradient,
    hinge_angles,
    physical_energy,
    physical_values,
    plastic_update,
    stick_fill,
    stick_swap,
    vertex_gradient,
    weighted_gradients,
)


TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 12 * 256
        if sm_count == 0:  # the CPU reports 0 SMs, which made the contact gradient launch empty
            self.contact_launch_size = 1 << 30
        # Cloth triangles have rest area > 0 and lead `model.faces`; a tet model's boundary triangles follow with 0.
        self.cloth_faces = int((model.face_area > 0).sum())

        dev = model.rest.device
        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=dev))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=dev), dtype=wp.vec2i)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32, device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        self._vert_hx = torch.empty(len(model.rest), dtype=torch.int32, device=dev)
        self._vert_hyz = torch.empty((len(model.rest), 2), dtype=torch.int32, device=dev)
        self._face_hx = torch.empty(len(model.faces), dtype=torch.int32, device=dev)
        self._face_hyz = torch.empty((len(model.faces), 2), dtype=torch.int32, device=dev)
        self._edge_hx = torch.empty(len(model.edges), dtype=torch.int32, device=dev)
        self._edge_hyz = torch.empty((len(model.edges), 2), dtype=torch.int32, device=dev)
        self._vert_hx_wp = from_torch(self._vert_hx)
        self._vert_hyz_wp = from_torch(self._vert_hyz, dtype=wp.vec2i)
        self._face_hx_wp = from_torch(self._face_hx)
        self._face_hyz_wp = from_torch(self._face_hyz, dtype=wp.vec2i)
        self._edge_hx_wp = from_torch(self._edge_hx)
        self._edge_hyz_wp = from_torch(self._edge_hyz, dtype=wp.vec2i)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

        # Elastoplastic bending. `bending_state[h]` = (rest angle, yield half-width, hardening); it is the only
        # material state that evolves: `plastic_flow` commits the plastic increment at the end of each step.
        # It lives here, not in State, so one Energy serves one trajectory. None = flat rest, elastic.
        material = model.material
        self.bending_state = None
        self.bending_state_wp = self._empty_grad_1d
        self.plastic = model.bend_yield is not None
        if self.cloth_faces and (self.plastic or material.bend_rest_shape):
            state = model.rest.new_zeros((len(model.bending_indices), 3))
            if material.bend_rest_shape:
                angles = model.rest.new_zeros(len(state))
                wp.launch(hinge_angles, len(state), inputs=[
                    from_torch(model.rest.contiguous(), dtype=wp.vec3), self.static[4], from_torch(angles)])
                state[:, 0] = angles
            state[:, 1] = model.bend_yield if self.plastic else 1.0e30
            state[:, 2] = material.bend_hardening
            self.bending_state = state.contiguous()
            self.bending_state_wp = from_torch(self.bending_state, dtype=wp.vec3)

        # Static friction state; None/empty = upstream's friction on the displacement of one step.
        # Colliders: `body_slip` (N, collider components, 3), the stored slip against each component
        # (`body_slip_update` in kernels.py). Cloth on cloth: a stick point per contact pair, `stick` (`StickTable`
        # in kernels.py) over the tensors `stick_keys`, `stick_coords`, `stick_stamp`, `stick_state`.
        # All are only ever written in place: a captured step graph holds their pointers.
        self.body_slip = None
        self.body_slip_wp = self._empty_planes
        # Collider barrier (`Solver.release_held`): (N, collider components) [N], what the barrier carries of each
        # contact beyond the penalty, as of the last iteration. Friction and `body_wrench` count it. None = none.
        self.barrier_load = None
        self._no_loads = from_torch(model.rest.new_empty((0, 0)))
        # Its planes against collider edges and corners, with their loads (the solver's; `PairPlanes`). Empty = none.
        self.pair_planes = allocate_pair_planes(0, model.rest.device)[0]
        # Training: Kelvin-Voigt damping in the trajectory gradient (`build_trajectory`), as `gradient` always has it.
        self.trajectory_damping = False
        self._no_stick = self._stick_table(0)
        self.stick = self._no_stick
        # What `gradient` leaves for the rigid-motion step (`solver/rigid_step.py` sets it); empty = nothing.
        self.rigid_hold = RigidHold()
        self.rigid_hold.part = self._empty_indices
        self.rigid_hold.spring = from_torch(model.rest.new_empty(0))
        self.rigid_hold.anchor = from_torch(model.rest.new_empty((0, 3, 3)), dtype=wp.mat33)
        self.rigid_hold.colliders = from_torch(model.rest.new_empty((0, 2)), dtype=wp.vec2)
        self.rigid_hold.pairs = self.rigid_hold.spring

        # The inertia term is |x - inertial|^2_M / (2 inertia_dt^2): dt for implicit Euler, sqrt(4/9) dt for a BDF2
        # step. Set by the solver per step (`Solver.prepare`); a captured graph keeps the value it was captured with.
        self.inertia_dt = model.config.dt

    def _stick_table(self, capacity: int) -> StickTable:
        """A `StickTable` with `capacity` slots (a power of two; 0 = none) over new tensors."""
        device = self.model.rest.device
        self.stick_keys = torch.zeros((2, capacity, 2), dtype=torch.int32, device=device)
        self.stick_coords = torch.zeros((2, capacity, 4), device=device)
        self.stick_stamp = torch.full((2, capacity), -1, dtype=torch.int32, device=device)
        self.stick_state = torch.zeros(3 if capacity else 0, dtype=torch.int32, device=device)
        table = StickTable()
        table.keys = from_torch(self.stick_keys, dtype=wp.vec2i)
        table.coords = from_torch(self.stick_coords, dtype=wp.vec4)
        table.stamp = from_torch(self.stick_stamp)
        table.state = from_torch(self.stick_state)
        if capacity:
            # Per edge, the third vertex of one of its faces: with the edge, the frame its stick points live in.
            model = self.model
            count = len(model.rest)
            faces = model.faces.long()
            corners = torch.cat((faces, faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]))  # edge (0, 1), opposite 2
            face_keys = corners[:, :2].amin(1) * count + corners[:, :2].amax(1)
            order = face_keys.argsort()
            edge_keys = model.edges.amin(1) * count + model.edges.amax(1)
            at = torch.searchsorted(face_keys[order], edge_keys).clamp_max(len(order) - 1)
            found = face_keys[order[at]] == edge_keys
            self._edge_frame = torch.where(found, corners[order[at], 2], -1).int().contiguous()
        else:
            self._edge_frame = torch.empty(0, dtype=torch.int32, device=device)
        table.edge_frame = from_torch(self._edge_frame)
        return table

    def enable_stick(self, components: int):
        """Turn on static friction. The owner must then call `stick_commit` at the end of every step."""
        rest = self.model.rest
        self.body_slip = rest.new_zeros((len(rest) if components else 0, components, 3))
        self.body_slip_wp = from_torch(self.body_slip, dtype=wp.vec3)
        # 16-32 slots per face. Loaded pairs per face, measured: < 1 in the example scenes, ~4 in a dense flat
        # stack, up to 20 if its grids lie exactly vertex on vertex (then some pairs may find no slot).
        # The size only costs memory (56 bytes a slot): nothing walks the table.
        self.stick = self._stick_table(max(4096, 1 << (16 * len(self.model.faces) - 1).bit_length()))

    def disable_stick(self):
        self.body_slip = None
        self.body_slip_wp = self._empty_planes
        self.stick = self._no_stick = self._stick_table(0)

    def clear_stick_points(self):
        """Forget the cloth-cloth stick points (in place): every contact pair starts as a new one."""
        self.stick_stamp.fill_(-1)
        self.stick_state.zero_()

    def stick_points(self) -> tuple[int, int]:
        """(cloth-cloth pairs with a stick point, pairs the last commit had no slot for); syncs with the GPU."""
        if not self.stick_state.numel():
            return 0, 0
        commit, dropped, _ = self.stick_state.tolist()
        return int((self.stick_stamp[commit & 1] == commit).sum()), dropped

    @torch.no_grad()
    def stick_commit(self, positions, current, body_contact, pairs, *, pair_counts=None, gate=None):
        """Commit the static-friction state at the converged end-of-step `positions`. `current` is the start of the
        step, `body_contact` the planes and `pairs` the cloth contact pairs the step used (the first `pair_counts`
        of each list, if given). `gate` (an int tensor, for the captured graph): do it only if gate[0] != 0."""
        if self.body_slip is None:
            return
        config = self.model.config
        length = float(config.friction_eps * config.dt)
        gate = self._empty_counts if gate is None else gate
        x, start = (positions, wp.vec3), (current, wp.vec3)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            if self.body_slip.shape[1]:
                self.launcher.launch(body_slip_commit, len(positions), inputs=[
                    x, start, *self._body_arrays(body_contact), float(config.body_contact_radius),
                    self.body_slip_wp, length, gate])
            size = 0 if pairs is None else len(pairs.vertex_ids) + len(pairs.edge_a)
            if size and config.cloth_contact_stiffness != 0.0:
                stride = min(size, self.contact_launch_size)
                self.launcher.launch(stick_fill, stride, inputs=[
                    x, start, self.static[1], self.static[6], *self._pair_arrays(pairs),
                    float(config.cloth_contact_radius), float(self.solver_config.edge_eps), length,
                    self._empty_counts if pair_counts is None else pair_counts, stride, self.stick, gate])
            self.launcher.launch(stick_swap, 1, inputs=[self.stick, gate], device=str(positions.device))

    @torch.no_grad()
    def plastic_flow(self, positions):
        """Commit the plastic bending increment at the converged end-of-step `positions`."""
        if self.plastic:
            with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(plastic_update, len(self.bending_state),
                                     inputs=[(positions, wp.vec3), self.static[4], self.bending_state_wp])

    @torch.no_grad()
    def body_wrench(self, positions, velocity, planes, body_stiffness=None):
        """Contact + friction reaction on each collider component for the step that ended at `positions` with
        `velocity`, given the body-contact `planes` that step used. Returns (components, 2, 3): force [N] and
        torque about the world origin [N m]. Includes `barrier_load`, which is the step's last iteration's."""
        config, material = self.model.config, self.model.material
        wrench = positions.new_zeros((planes.collision_points.shape[1], 2, 3))
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(body_wrench_kernel, len(positions), inputs=[
                (positions, wp.vec3), (velocity, wp.vec3), config.dt,
                (planes.collision_points, wp.vec3), (planes.collision_displacement, wp.vec3),
                (planes.collision_normals, wp.vec3), config.body_contact_radius,
                config.body_contact_stiffness if body_stiffness is None else body_stiffness,
                material.friction, config.friction_eps * config.dt, self.body_slip_wp,
                self._no_loads if self.barrier_load is None else self.barrier_load, self.pair_planes,
                (wrench, wp.vec3)])
        return wrench

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.bending_state = self.bending_state_wp
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.body_slip = self.body_slip_wp
        traj.stick = self.stick
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = self.inertia_dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        traj.barrier_load = (self._no_loads if self.barrier_load is None or contact is None
                             else from_torch(self.barrier_load))
        traj.pair_planes = self.pair_planes
        traj.damping = material.damping / config.dt if self.trajectory_damping else 0.0
        traj.bending_damping = material.bend_damping / config.dt if self.trajectory_damping else 0.0
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        return values.sum(1), gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, reference=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    x, inertia, previous, mass, self.inertia_dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, epsilon,
                    self.body_slip_wp if body_contact is not None else self._empty_planes,
                    self._no_loads if self.barrier_load is None or body_contact is None else self.barrier_load,
                    self.pair_planes, grad_arg, self._drift_stats_wp, self.rigid_hold,
                ],
            )
            elastic_count = max(self.cloth_faces, len(model.bending_indices)) if self.cloth_faces else 0
            if elastic_count:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[x, previous, faces, dm, area, hinges, bending_weight, self.bending_state_wp,
                            material.tri_ke, bulk, slope,
                            material.damping / config.dt, material.bend_damping / config.dt, grad_arg],
                )
            if cloth_pairs is not None and cloth_k != 0.0:
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                use_buckets = (
                    cloth_pairs.bucket_ends is not None
                    and cloth_pairs.bucket_radius > 0.0
                    and reference is not None
                    and len(reference) == len(candidate)
                )
                ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
                if vt_cap or ee_cap:
                    vhx_wp = self._vert_hx_wp if vt_cap else self._empty_hx
                    vhyz_wp = self._vert_hyz_wp if vt_cap else self._empty_hyz
                    fhx_wp = self._face_hx_wp if vt_cap else self._empty_hx
                    fhyz_wp = self._face_hyz_wp if vt_cap else self._empty_hyz
                    ehx_wp = self._edge_hx_wp if ee_cap else self._empty_hx
                    ehyz_wp = self._edge_hyz_wp if ee_cap else self._empty_hyz
                    prim_raw = max(
                        len(candidate) if (use_buckets or vt_cap) else 0,
                        len(model.faces) if vt_cap else 0,
                        len(model.edges) if ee_cap else 0,
                    )
                    prim_dim = ((prim_raw + 255) // 256) * 256
                    self.launcher.launch(
                        build_primitive_boxes,
                        prim_dim,
                        inputs=[
                            x, ref_arg, faces, edges,
                            vhx_wp, vhyz_wp, fhx_wp, fhyz_wp, ehx_wp, ehyz_wp,
                            config.cloth_contact_radius, self._drift_stats_wp,
                        ],
                    )
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            x, previous, faces, vhx_wp, vhyz_wp, fhx_wp, fhyz_wp,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            counts, self._drift_stats_wp, b_ends, b_rad, stride, self.stick, grad_arg,
                            self.rigid_hold,
                        ],
                    )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            x, previous, edges, ehx_wp, ehyz_wp,
                            cloth_pairs.edge_a, cloth_pairs.edge_b,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self.solver_config.edge_eps, counts, self._drift_stats_wp, b_ends, b_rad,
                            stride, self.stick, grad_arg, self.rigid_hold,
                        ],
                    )
        return gradient
