from dataclasses import dataclass
from functools import partial
import math

import torch
import warp as wp

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..collision.body import (BARRIER_GAP, BARRIER_YIELD, PAIR_MARGIN, PAIR_POINTED, PAIR_REACH, PAIR_SHARP,
                              allocate_pair_planes, collider_frames, edge_planes, hold_outside_planes, mark_let_go,
                              release_held, surface_rings)
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher, warp_stream

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2, "extrapolated": 3}
BDF2_BETA = 4.0 / 9.0  # BDF2 step: x - x_hat = BDF2_BETA dt^2 M^-1 f(x)
# initialization=extrapolated takes the extrapolated start if it lowers the step's energy by more than this times
# |switch|^2_M / (2 h^2); an extrapolation that lands exactly on the solution lowers it by at least 1 times that.
EXTRAPOLATION_MARGIN = 0.5


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    previous_positions: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    bdf2: int,
    damping: float,
    beta: float,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    """Inertial prediction x_hat and the start of the iterations (`target`). Implicit Euler: x_hat = x + dt v.
    BDF2: x_hat = 4/3 x - 1/3 x_prev + damping dt (8/9 v - 2/9 v_prev), `damping` = `Solver.bdf2_drag`.
    A force f moves the solution by beta dt^2 M^-1 f from x_hat (`Solver.step_beta`); `gravity_step` = beta g dt^2."""
    i = wp.tid()
    v = velocity[i]
    if bdf2 != 0:
        x = positions[i]
        inert = x + (x - previous_positions[i]) / 3.0 + damping * dt * (8.0 / 9.0 * v - 2.0 / 9.0 * previous_velocity[i])
    else:
        inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt * beta, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@wp.kernel(enable_backward=False)
def _extrapolation(inertial: wp.array[wp.vec3], velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                   last_acceleration: wp.array[wp.vec3], scale: float, groups: wp.array[wp.int32],
                   target: wp.array[wp.vec3], extrapolated: wp.array[wp.vec3]):
    """x_hat + beta dt w (v - v_prev): the last step's acceleration carried on, in all three axes, weighted by how
    well it agrees with the one before, w = clamp(a_n . a_n-1 / max(|a_n|^2, |a_n-1|^2), 0, 1); then stores a_n."""
    i = wp.tid()
    a = velocity[i] - previous_velocity[i]
    p = last_acceleration[i]
    w = wp.clamp(wp.dot(a, p) / wp.max(wp.max(wp.dot(a, a), wp.dot(p, p)), 1.0e-30), 0.0, 1.0)
    last_acceleration[i] = a
    extrapolated[i] = target[i]
    if groups[i] >= 0:
        extrapolated[i] = inertial[i] + scale * w * a


@wp.kernel(enable_backward=False)
def _extrapolation_midpoint(target: wp.array[wp.vec3], extrapolated: wp.array[wp.vec3],
                            midpoint: wp.array[wp.vec3]):
    i = wp.tid()
    midpoint[i] = 0.5 * (target[i] + extrapolated[i])


@wp.kernel(enable_backward=False)
def _extrapolation_slope(groups: wp.array[wp.int32], target: wp.array[wp.vec3], extrapolated: wp.array[wp.vec3],
                         gradient: wp.array[wp.vec3], mass: wp.array[float], margin: float, slope: wp.array[float]):
    """Per vertex: the gradient's component along the switch from the adaptive to the extrapolated start, plus
    `margin` m |switch|^2 (the switch must lower the energy by that much)."""
    i = wp.tid()
    slope[i] = 0.0
    if groups[i] >= 0:
        delta = extrapolated[i] - target[i]
        slope[i] = wp.dot(gradient[i], delta) + margin * mass[i] * wp.dot(delta, delta)


@wp.kernel(enable_backward=False)
def _extrapolation_choose(groups: wp.array[wp.int32], group_slope: wp.array[float], extrapolated: wp.array[wp.vec3],
                          target: wp.array[wp.vec3]):
    i = wp.tid()
    if groups[i] >= 0 and group_slope[groups[i]] < 0.0:
        target[i] = extrapolated[i]


@dataclass(frozen=True)
class StepResult:
    positions: torch.Tensor
    history: History
    energy: torch.Tensor | None
    terms: dict[str, torch.Tensor] | None = None


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None,
                 barrier=None, stick=None, damping=False):
        """`barrier`, `stick`: the collider barrier and static friction (with `physics.friction_stick`); None = on
        for inference, off for a training network (`train.barrier`, `train.stick` turn them on there; the training
        batch runs the barrier's per-iteration kernels itself, `batch._Barrier`). `damping`: Kelvin-Voigt damping
        in the training trajectory's gradient (`Energy.trajectory_damping`; the inference gradient always has it)."""
        self.model = model
        self.network = network
        self.pin_indices = model.pinned.nonzero().flatten() if pin_indices is None else pin_indices
        self.has_pins = self.pin_indices.numel() > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        self.bdf2 = model.config.integrator == "bdf2"
        if self.bdf2 and network.training:
            raise NotImplementedError("physics.integrator=bdf2 is inference only (training uses implicit Euler)")
        self._fused_cache = None
        self._rigid = None
        self.iteration_graph = None
        self.last_body_contact = None  # body-contact planes of the last finished step, for `body_wrench`
        self._launcher = KernelLauncher()
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.base_energy = base_energy  # owns the plastic bending state, whatever wraps it in `self.energy`
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        base_energy.trajectory_damping = damping
        if detector is not None:
            detector.model = model
            detector.config = self.config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, self.config) if volumetric else Detector(model, self.config)
        if body_query is not None:
            self.body_query = body_query
        else:
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        if model.config.friction_stick and (not network.training if stick is None else stick):
            base_energy.enable_stick(len(self.body_query.components) if self.body_query is not None else 0)
        # Colliders are a barrier (`hold_outside`, `release_held`): not while training (unless asked), and not under
        # JointBody / DeformableBody, whose colliders take part in DAT.
        self.barrier = self.body_query is not None and (not network.training if barrier is None else barrier)
        self._pinned_u8 = model.pinned.view(torch.uint8)  # the barrier leaves pins alone
        self._exempt = self._pinned_u8.clone()  # vertices the barrier leaves alone this step (`mark_exempt`)
        self._cloth_u8 = torch.zeros_like(self._pinned_u8)
        self._cloth_u8[model.faces[:base_energy.cloth_faces].flatten()] = 1
        # `solver.barrier_pairs`: the barrier's planes against collider edges and corners (`edge_planes`), their
        # loads included; the energy reads them for friction and the wrench. Empty without.
        self.barrier_pairs = self.barrier and self.config.barrier_pairs
        self.pair_planes, self.pair_plane_tensors = allocate_pair_planes(
            len(model.rest) if self.barrier_pairs else 0, model.rest.device)
        base_energy.pair_planes = self.pair_planes
        self._no_pair_planes = allocate_pair_planes(0, model.rest.device)[0]
        if self.barrier:
            base_energy.barrier_load = model.rest.new_zeros((len(model.rest), len(self.body_query.components)))
        if self.barrier_pairs:
            self._rings = surface_rings(model.faces, len(model.rest))
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        # Optimizer groups: contiguous vertex ranges, each normalised and step-scaled on its own (FusedOptimizer).
        self.group_bounds = [(0, len(model.rest))]
        self.group_graphs = None
        if graph is not None:
            self.graph = graph
        else:
            loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
            graph_edges = model.edges if model.graph_edges is None else model.graph_edges
            edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
            self.graph = MeshGraph.build(edges, len(model.rest), network.coarse)
            if model.groups is not None:
                ids, counts = torch.unique_consecutive(model.groups, return_counts=True)
                if len(ids.unique()) != len(ids):
                    raise ValueError("vertices of an optimizer group must be contiguous")
                if (model.groups[edges[0]] != model.groups[edges[1]]).any():
                    raise ValueError("optimizer groups must not share an edge")
                ends = counts.cumsum(0).tolist()
                self.group_bounds = list(zip([0] + ends[:-1], ends))
                self.group_graphs = []
                for start, end in self.group_bounds:
                    inside = (edges[0] >= start) & (edges[0] < end)
                    self.group_graphs.append(MeshGraph.build(edges[:, inside] - start, end - start, network.coarse))
        # Per vertex: its optimizer group, -1 if pinned (the extrapolated start guess is chosen per group).
        self.start_groups = torch.empty(len(model.rest), dtype=torch.int32, device=model.rest.device)
        for index, (start, end) in enumerate(self.group_bounds):
            self.start_groups[start:end] = index
        self.start_groups[self.pin_indices] = -1
        # v - v_prev of the last predicted step (one solver = one trajectory, like the state kept in `Energy`)
        self.last_acceleration = torch.zeros_like(model.rest)

        if not network.training:
            self.inference_network()
        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.training,
        )
        return ContactSnapshot(reference, contacts)

    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    def mark_exempt(self, positions, planes):
        """Collider barrier: the vertices it leaves alone during the step that starts at `positions` with the
        body-contact `planes`: pins, and the ends of cloth edges stretched beyond `BARRIER_YIELD` or, without
        `solver.barrier_pairs`, that a collider has got through (`mark_let_go`)."""
        if not self.barrier:
            return
        self._exempt.copy_(self._pinned_u8)
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(mark_let_go, len(self.model.edges), [
                (positions, wp.vec3), self.model.edges, self.model.rest_edge_length, self._cloth_u8,
                BARRIER_YIELD, (planes.collision_points, wp.vec3), (planes.collision_normals, wp.vec3),
                int(not self.barrier_pairs), self._exempt])

    def hold_start(self, positions, target, planes, control):
        """Collider barrier, at the start of a step from `positions`: marks the vertices it leaves alone during the
        step (`mark_exempt`), with `solver.barrier_pairs` lists the step's pairs of edges with collider edges and
        of faces with collider corners (`edge_planes`, into `self.pair_planes`), and returns the start guess
        `target` held outside the collider (`hold_outside`).
        After the body query of the step (`planes`; the collider's mesh is at `control.body_next`)."""
        if not self.barrier:
            return target
        self.mark_exempt(positions, planes)
        if not self.barrier_pairs:
            return self.hold_outside(target, planes)
        radius = self.model.config.body_contact_radius
        features, count, mesh = self.body_query.features(control.body_next)
        if mesh is None:  # a collider without sharp edges or corners
            return self.hold_outside(target, planes)
        guess = self.hold_outside(target, planes, pairs=self._no_pair_planes)  # as the planes per component leave it
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(collider_frames, count, [
                (control.body_next, wp.vec3), features, PAIR_SHARP, PAIR_POINTED])
            self._launcher.launch(edge_planes, len(positions), [
                (positions, wp.vec3), (guess, wp.vec3), self._exempt,
                (control.body_current, wp.vec3), (control.body_next, wp.vec3), wp.uint64(mesh.id),
                features, self._rings[0],
                (planes.collision_points, wp.vec3), (planes.collision_displacement, wp.vec3),
                (planes.collision_normals, wp.vec3),
                float(BARRIER_GAP * radius), float(PAIR_MARGIN * radius), float(PAIR_REACH * radius),
                self.pair_planes])
        return self.hold_outside(target, planes)

    def hold_outside(self, positions, planes, *, pairs=None):
        """Collider barrier: `positions` (a start guess or a proposal of the network) held in front of the step's
        body-contact `planes` and with the pairs of `edge_planes` held apart, as a new tensor (`positions` itself
        without the barrier). Before DAT, which then only shortens the move."""
        if not self.barrier:
            return positions
        held = torch.empty_like(positions)
        radius = self.model.config.body_contact_radius
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(hold_outside_planes, len(positions), [
                (positions, wp.vec3), self._exempt,
                (planes.collision_points, wp.vec3), (planes.collision_normals, wp.vec3),
                float(BARRIER_GAP * radius), float(PAIR_MARGIN * radius),
                self.pair_planes if pairs is None else pairs, (held, wp.vec3)])
        return held

    def release_held(self, gradient, positions, planes):
        """Collider barrier, in place: `gradient` (at `positions`) without the load the barrier carries, which goes
        to `Energy.barrier_load`. "Held" = within 1 % of the barrier's gap, for rounding."""
        if not self.barrier:
            return
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(release_held, len(positions), [
                (positions, wp.vec3), self._exempt,
                (planes.collision_points, wp.vec3), (planes.collision_normals, wp.vec3),
                float(1.01 * BARRIER_GAP * self.model.config.body_contact_radius),
                (gradient, wp.vec3), self.base_energy.barrier_load, self.pair_planes])

    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
        return projected

    def inference_network(self):
        if not FusedOptimizer.supports(self.network):
            if self.group_graphs is not None:
                raise NotImplementedError("optimizer groups need the fused network (width 96, depth 1)")
            return partial(self.network, scale_raise=self.config.scale_raise)
        version = (id(self.network), tuple(p._version for p in self.network.parameters()))
        if self._fused_cache is None or self._fused_cache[0] != version:
            graphs = [self.graph] if self.group_graphs is None else self.group_graphs
            self._fused_cache = (version, FusedOptimizer(self.network, graphs, self.group_bounds,
                                                         self.config.scale_raise))
            self.iteration_graph = None
        return self._fused_cache[1]

    def is_bdf2_step(self, state: State) -> bool:
        """BDF2 needs the previous step; the first step (no `previous_positions`) is implicit Euler."""
        return self.bdf2 and state.previous_positions is not None

    def bdf2_drag(self) -> float:
        """BDF2 takes the global drag `damping_rate` c implicitly, as a force -c M v_new: that scales the velocity part
        of x_hat and beta by 1 / (1 + 2/3 c dt). (Euler scales v by exp(-c dt) in x_hat instead.)"""
        return 1.0 / (1.0 + 2.0 / 3.0 * self.model.config.damping_rate * self.model.config.dt)

    def step_beta(self, state: State) -> float:
        """A force f moves this step's solution by beta dt^2 M^-1 f from x_hat (Euler 1, BDF2 4/9 x drag)."""
        return BDF2_BETA * self.bdf2_drag() if self.is_bdf2_step(state) else 1.0

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None, gradient=None):
        """Inertial position x_hat (`inertial_out`) and the start of the iterations (`target_out`).
        `initialization`: inertial = x_hat; gravity = x_hat + beta g dt^2; adaptive = x_hat plus the last step's
        vertical acceleration, clamped to [0, gravity]; extrapolated = per optimizer group,
        x_hat + beta dt w (v - v_prev) (all axes; w per vertex: how well the last two accelerations agree,
        `_extrapolation`, so a velocity jump or a contact bounce is not carried on) instead of the adaptive start if
        that lowers the step's incremental potential by more than `EXTRAPOLATION_MARGIN`. The change of the potential
        is the slope at the midpoint of the two (exact for a quadratic): `gradient(x, inertial)` is the energy
        gradient of the step at x, one evaluation. A velocity jump (an impact, a kick) makes the extrapolated start
        worse than the adaptive one, and its energy higher."""
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        bdf2 = self.is_bdf2_step(state)
        beta = self.step_beta(state)
        gravity_step = self.model.config.gravity * (dt * dt) if not bdf2 else self.model.config.gravity * beta * dt * dt
        if mode == 3 and gradient is None:
            raise NotImplementedError("initialization=extrapolated needs the step's gradient (plain Solver only)")
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            aliased = mode == 0 or (mode != 3 and gravity_step == 0.0)
            target_out = inertial_out if aliased else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    (state.positions if state.previous_positions is None else state.previous_positions, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    int(bdf2),
                    float(self.bdf2_drag()),
                    float(beta),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        if mode == 3:
            n, scale = len(state.positions), float(beta * dt)
            extrapolated, midpoint = torch.empty_like(target_out), torch.empty_like(target_out)
            slope = torch.empty(n, dtype=torch.float32, device=target_out.device)
            group_slope = torch.empty(len(self.group_bounds), dtype=torch.float32, device=target_out.device)
            stream = warp_stream(state.positions.device)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                self._launcher.launch(_extrapolation, n, [
                    (inertial_out, wp.vec3), (state.velocity, wp.vec3), (prev_vel, wp.vec3),
                    (self.last_acceleration, wp.vec3), scale, self.start_groups, (target_out, wp.vec3),
                    (extrapolated, wp.vec3)])
                self._launcher.launch(_extrapolation_midpoint, n, [(target_out, wp.vec3), (extrapolated, wp.vec3),
                                                                   (midpoint, wp.vec3)])
            g = gradient(midpoint, inertial_out)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                margin = 0.5 * EXTRAPOLATION_MARGIN / self.base_energy.inertia_dt ** 2
                self._launcher.launch(_extrapolation_slope, n, [
                    self.start_groups, (target_out, wp.vec3), (extrapolated, wp.vec3), (g, wp.vec3),
                    self.model.vertex_mass, margin, slope])
            for index, (start, end) in enumerate(self.group_bounds):
                torch.sum(slope[start:end], dim=0, keepdim=True, out=group_slope[index:index + 1])
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                self._launcher.launch(_extrapolation_choose, n, [self.start_groups, group_slope,
                                                                 (extrapolated, wp.vec3), (target_out, wp.vec3)])
        return inertial_out, target_out

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
            self.energy.targets = control.attachment_targets
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, control)
        if self.body_query is not None:
            state.body_contact = self.body_query.query(
                state.positions, control.body_next, control.body_current, swept=self.barrier)
        else:
            state.body_contact = None
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        dt = self.model.config.dt
        self.base_energy.inertia_dt = dt * math.sqrt(self.step_beta(state)) if self.is_bdf2_step(state) else dt
        if self.dat is not None and (not self.config.reuse_contacts or state.collision_snapshot is None):
            state.collision_snapshot = self.detect(state.positions)
        # Without DAT the cloth contacts are detected at the start guess, so its choice does not see them.
        snapshot = state.collision_snapshot if self.dat is not None else None

        def gradient(x, inertial):
            return self.energy.gradient(x, inertial, state.positions, state.body_contact,
                                        cloth_pairs=None if snapshot is None else snapshot.contacts,
                                        reference=None if snapshot is None else snapshot.reference)

        state.inertial, target = self.predict(state, control, gradient=gradient)
        if self.rigid() is not None:
            target = self.rigid().start(state.positions, target)
        target = self.hold_start(state.positions, target, state.body_contact, control)
        if self.dat is None:
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
            else:
                state.collision_snapshot = self.detect(target)
            state.candidate = target.detach()
        else:
            # Walk to the start guess through DAT, re-detecting on the way: one projection stops at the DAT ball
            # around the snapshot's reference, short of the guess (also when the guess is the inertial position).
            # Each detection is made ahead, towards the guess (`DAT.walk_reference`).
            state.candidate = state.positions.detach()
            for _ in range(8):
                projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                state.candidate = projection.positions.detach()
                if not projection.needs_refresh[0]:
                    break
                state.collision_snapshot = self.detect(self.dat.walk_reference(state.candidate, target))
        state.iteration = 0
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])
            state.history.log_scale = state.history.log_scale.repeat(1, len(self.group_bounds), 1)

    def network_inputs(self, state: State, candidate, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
            reference=state.collision_snapshot.reference,
        )
        self.release_held(gradient, candidate, state.body_contact)
        return {
            "gradient": gradient[None],
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
        }

    def rigid(self):
        """`solver.rigid_step`: the mesh's bodies and their rigid-motion step (`RigidStep`), built on first use
        (the solver's energy is final by then); None if off. From then on the energy's `gradient` leaves what
        the step needs (`Energy.rigid_hold`)."""
        if not self.config.rigid_step:
            return None
        if self.network.training:
            raise NotImplementedError("solver.rigid_step is inference only")
        if self._rigid is None:
            from .rigid_step import RigidStep

            self._rigid = RigidStep(self)
        return self._rigid

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True, moved=None) -> StepResult:
        """`moved`: the candidate after the iteration's rigid-motion step (`RigidStep`), which the network's
        `update` is added to; the network's last update is then its own share of the move DAT let through."""
        current = state.candidate.detach()
        proposal = self.constrain((current if moved is None else moved) + update[0], control)
        proposal = self.hold_outside(proposal, state.body_contact)
        proposal = self._truncate(state, proposal)
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        last_update = proposal - current
        if moved is not None:
            asked = moved + update[0] - current
            share = (last_update * asked).sum(1) / (asked * asked).sum(1).clamp_min(1.0e-30)
            last_update = share.clamp(0.0, 1.0)[:, None] * update[0]
        next_history = History(
            history.last_gradient,
            last_update[None],
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        network = self.network if self.network.training else self.inference_network()
        return network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        inputs = self.network_inputs(
            state,
            state.candidate.detach(),
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        rigid, moved = self.rigid(), None
        if rigid is not None:  # the network solves what the bodies' rigid steps leave
            moved = rigid(state.candidate.detach(), inputs["gradient"][0])
        update, history = self.network_update(inputs)
        return self.evaluate_update(
            state,
            control,
            update,
            history,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            compute_energy=compute_energy,
            moved=moved,
        )

    @torch.no_grad()
    def accept(self, state: State, result: StepResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1
        if state.iteration == self.config.iterations and self.rigid() is not None:
            # the time step's last update leaves no rigid motion in the bodies nothing holds
            state.candidate = state.candidate + self.rigid().project(state.candidate, state.history.last_update[0])

    def end_velocity(self, end, start, previous):
        """Velocity at the end of a step from `start` to `end`; `previous` = start of the step before (None: none).
        Implicit Euler (end - start) / dt; BDF2 (3 end - 4 start + previous) / (2 dt)."""
        dt = self.model.config.dt
        if self.bdf2 and previous is not None:
            return (3.0 * end - 4.0 * start + previous) / (2.0 * dt)
        return (end - start) / dt

    @torch.no_grad()
    def finish(self, state: State, *, velocity: torch.Tensor | None = None, pairs=None):
        """`pairs`: the cloth contact pairs the step ended with, if not those of `state.collision_snapshot`."""
        if velocity is None:
            velocity = self.end_velocity(state.candidate, state.positions, state.previous_positions)
        self.last_body_contact = state.body_contact
        self.base_energy.plastic_flow(state.candidate)
        if pairs is None and state.collision_snapshot is not None:
            pairs = state.collision_snapshot.contacts
        self.base_energy.stick_commit(state.candidate, state.positions, state.body_contact, pairs)
        state.previous_positions = state.positions.detach()
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        # The first step of BDF2 is an implicit-Euler step, run eagerly so that the graph is only ever BDF2.
        first_bdf2 = self.bdf2 and state.previous_positions is None
        if self.config.cuda_graph and not self.network.training and not first_bdf2:
            from .graph import ITER_INDEX

            self.inference_network()
            graph = self.iteration_graph
            key = (body_stiffness, cloth_stiffness)
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, 1,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                # Capacity overflowed inside the resident graph: rebuild and finish on host.
                state.iteration = graph.last_status[ITER_INDEX]
                state.positions = graph.state.positions.clone()
                state.velocity = graph.state.velocity.clone()
                state.previous_velocity = graph.state.previous_velocity.clone()
                state.previous_positions = graph.state.previous_positions.clone()
                graph.store(state, materialize_snapshot=False)
                if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                    self.energy.targets = control.attachment_targets
                state.collision_snapshot = self.detect(state.candidate)
                return self._step_graph(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )
            self.prepare(state, control)
            return self._step_graph(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_energy,
            )

        self.prepare(state, control)
        for iteration in range(self.config.iterations):
            is_last = iteration == self.config.iterations - 1
            result = self.iterate(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=is_last and compute_energy,
            )
            self.accept(state, result)
        self.finish(state)
        return scalar_terms(result.terms) if compute_energy else {}

    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            g = graph.state
            self.base_energy.plastic_flow(g.candidate)
            self.base_energy.stick_commit(g.candidate, g.positions, graph.body, graph.active_pairs())
            g.previous_velocity.copy_(g.velocity)
            g.velocity.copy_(self.end_velocity(g.candidate, g.positions, g.previous_positions))
            g.previous_positions.copy_(g.positions)
            g.positions.copy_(g.candidate)
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.previous_positions = graph.state.previous_positions.clone()
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        graph.mark_resident(state)
        self.last_body_contact = graph.body
        return terms

    @torch.no_grad()
    def body_wrench(self, state: State, *, body_stiffness=None):
        """Reaction of the last step's body contact on each collider component (see `Energy.body_wrench`).
        It is f(x_end), the force of the step's equation; applied over dt it is the impulse the deformables took
        (BDF2: the change of M (3 v_n - v_n-1) / 2, which sums to the momentum change over many steps)."""
        velocity = state.velocity  # friction needs the step's displacement: Euler's velocity is that over dt
        if self.bdf2 and state.previous_positions is not None:
            velocity = (state.positions - state.previous_positions) / self.model.config.dt
        return self.base_energy.body_wrench(
            state.positions, velocity, self.last_body_contact, body_stiffness=body_stiffness)

    @torch.no_grad()
    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        if not controls:
            return {}
        if len(controls) > 1 and self.config.cuda_graph and not self.network.training:
            self.inference_network()
            key = (body_stiffness, cloth_stiffness)
            graph = self.iteration_graph
            if graph is None or not graph.is_resident(state, key):
                first, *controls = controls
                self.step(
                    state, first,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=False,
                )
                graph = self.iteration_graph
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, len(controls),
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_last_energy,
                    )
                # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                graph.resident = None
                graph.snapshot_source = None
                state.collision_snapshot = None

        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_last_energy and index == len(controls),
            )
        return terms

    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy):
        from .graph import IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        pairs = None  # the cloth contact pairs the step ends with, if not those of the host snapshot
        while state.iteration < self.config.iterations:
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                graph.load(state, control)
                loaded = True
            else:
                graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run()
            state.candidate = graph.state.candidate
            # The graph re-detects contacts without telling the host, unless it has to ask the host to do it.
            pairs = graph.active_pairs()
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)
                pairs = None

        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state, pairs=pairs)
        if can_reside:
            if not materialize:
                state.collision_snapshot = None
            graph.state.positions.copy_(state.positions)
            graph.state.velocity.copy_(state.velocity)
            graph.state.previous_velocity.copy_(state.previous_velocity)
            graph.state.previous_positions.copy_(state.previous_positions)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
