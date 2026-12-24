"""CUDA Graph capture for resident multi-step solver inference.

IterationGraph owns private GPU copies of State, Control, body contact planes, and fixed-capacity
contact pair buffers, and captures the full per-step lifecycle (body refit -> conditional prepare ->
while-loop of learned optimizer iterations with in-graph DAT refresh -> conditional finish).

When `reuse_contacts=True`, consecutive calls to `Solver.step` / `Solver.step_many` stay GPU-resident
without host synchronization until an energy query or contact buffer capacity overflow occurs.
"""
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision import GridQuery, pack
from ..energy import StitchEnergy
from ..energy.kernels import plastic_flow
from ..nn.fused import FusedOptimizer
from ..state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, State
from ..warp_utils import from_torch, no_gc, owned_stream, stream_from_torch

# Status buffer layout shared between Python and captured Warp kernels.
ITER_INDEX = wp.constant(0)
_REFRESH = wp.constant(1)
_LIMIT = wp.constant(2)
_UPDATED = wp.constant(3)
_VT_COUNT = wp.constant(4)
_EE_COUNT = wp.constant(5)
_OVERFLOW = wp.constant(6)
_CALM = wp.constant(7)  # this step may stop early (see `_accept`)
SPENT = wp.constant(8)  # iterations run since the graph was built
# In-graph contact detections since the graph was built: [DETECTED] on the walk to the start guess,
# [DETECTED + 1] in the iterations.
DETECTED = wp.constant(9)
_STATUS_SIZE = 11


@wp.kernel(enable_backward=False)
def _reset_step_status(status: wp.array[int], prepare_pending: wp.array[int], finish_flag: wp.array[int],
                       condition: wp.array[int], limit: int, do_finish: int, first_step: int):
    if first_step != 0:
        status[_OVERFLOW] = 0
    elif status[_REFRESH] != 0:
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[ITER_INDEX] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        finish_flag[0] = do_finish
    else:
        prepare_pending[0] = 0
        status[ITER_INDEX] = limit
        condition[0] = 0
        finish_flag[0] = 0


@wp.kernel(enable_backward=False)
def _maybe_finish(candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                  velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                  previous_positions: wp.array[wp.vec3],
                  status: wp.array[int], finish_flag: wp.array[int], dt: float, total_iters: int, bdf2: int):
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    if bdf2 != 0:  # `Solver.end_velocity`
        velocity[i] = (3.0 * candidate[i] - 4.0 * positions[i] + previous_positions[i]) / (2.0 * dt)
    else:
        velocity[i] = (candidate[i] - positions[i]) / dt
    previous_positions[i] = positions[i]
    positions[i] = candidate[i]


@wp.kernel(enable_backward=False)
def _maybe_plastic_flow(candidate: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], states: wp.array[wp.vec3],
                        status: wp.array[int], finish_flag: wp.array[int], total_iters: int):
    # Same gate as `_maybe_finish`; must run before it only by convention (it reads `candidate`, which finish keeps).
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0:
        return
    plastic_flow(wp.tid(), candidate, hinges, states)


@wp.kernel(enable_backward=False)
def _finish_gate(status: wp.array[int], finish_flag: wp.array[int], total_iters: int, gate: wp.array[int]):
    """gate[0] = the gate of `_maybe_finish`, for the kernels of `Energy.stick_commit`."""
    gate[0] = wp.int32(finish_flag[0] != 0 and status[ITER_INDEX] == total_iters and status[_REFRESH] == 0)


@wp.kernel
def _accept(previous: wp.array[wp.vec3], proposed: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
            scale: wp.array[wp.vec3], positions: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3],
            last_update: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
            moved: wp.array[wp.vec3], update: wp.array[wp.vec3],
            status: wp.array[int], condition: wp.array[int], refresh: wp.array[int],
            max_log_scale: float,
            tolerance: float, update_peak: wp.array[float], stat: wp.array[float], parts: int, parts_padded: int,
            calm_reference: wp.array[float], gradient_floor: float):
    """Accept an iteration's proposal and decide whether to go on. `moved` (empty = none): the positions after the
    iteration's rigid-motion step, which the network's `update` was added to; the last update is then the
    network's share of the move (`Solver.evaluate_update`).

    With `tolerance` > 0 [m] the step ends once the network's update is below it everywhere (`update_peak`), if the
    step is calm: at its first iteration, no part of the mesh had a gradient more than twice (RMS) the largest it
    had at the first iteration of recent steps (`stat`, `calm_reference`; see FusedOptimizer). That keeps a
    network whose step scale has shrunk at rest from sleeping through a new load: that step runs in full."""
    i = wp.tid()
    step = proposed[i] - previous[i]
    if moved.shape[0] > 0:
        asked = moved[i] + update[i] - previous[i]
        step = wp.clamp(wp.dot(step, asked) / wp.max(wp.dot(asked, asked), 1.0e-30), 0.0, 1.0) * update[i]
    last_update[i] = step
    last_gradient[i] = gradient[i]
    positions[i] = proposed[i]
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0:
        status[ITER_INDEX] += 1
        status[SPENT] += 1
        status[_REFRESH] = refresh[0]
        if tolerance > 0.0:
            if status[ITER_INDEX] == 1:
                calm = int(1)
                for part in range(parts):
                    square = stat[parts_padded + part] * stat[part] * stat[part]
                    if square > 4.0 * calm_reference[part] + gradient_floor:
                        calm = 0
                    # the recent maximum: a step that stopped early leaves the next one more to do than a full one
                    calm_reference[part] = wp.max(square, 0.9 * calm_reference[part])
                status[_CALM] = calm
            if status[_CALM] != 0 and refresh[0] == 0:
                peak = float(0.0)
                for chunk in range(update_peak.shape[0]):
                    peak = wp.max(peak, update_peak[chunk])
                if peak < tolerance:
                    status[ITER_INDEX] = status[_LIMIT]
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _done_gate(status: wp.array[int], total_iters: int, gate: wp.array[int]):
    """gate[0] = the time step's iterations are done (whoever then finishes the step, this graph or the host)."""
    gate[0] = wp.int32(status[ITER_INDEX] == total_iters and status[_REFRESH] == 0)


@wp.kernel
def _check_capacity(summary: wp.array[wp.int64], vertex_capacity: int, edge_capacity: int,
                    vertex_rows: int, edge_rows: int, vertex_unbounded: bool, edge_unbounded: bool,
                    safe: wp.array[int], status: wp.array[int], condition: wp.array[int]):
    vt_total = summary[0]
    vt_max_row = summary[1]
    ee_total = summary[2]
    ee_max_row = summary[3]
    fits = vt_total <= wp.int64(vertex_capacity) and ee_total <= wp.int64(edge_capacity)
    fits = fits and (not vertex_unbounded or vt_max_row <= wp.int64(vertex_rows))
    fits = fits and (not edge_unbounded or ee_max_row <= wp.int64(edge_rows))
    safe[0] = wp.int32(fits)
    status[_REFRESH] = wp.int32(not fits)
    if not fits:
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = wp.int32(vt_total)
    status[_EE_COUNT] = wp.int32(ee_total)
    status[DETECTED + wp.min(status[ITER_INDEX], 1)] += 1


@wp.kernel(enable_backward=False)
def _remap_surface_ids(ids: wp.array[wp.int32], surface_ids: wp.array[wp.int32], status: wp.array[int]):
    i = wp.tid()
    if i < status[_VT_COUNT]:
        ids[i] = surface_ids[ids[i]]


@wp.kernel(enable_backward=False)
def _predictor_init(refresh: wp.array[int], remaining: wp.array[int],
                    status: wp.array[int], cond: wp.array[int]):
    remaining[0] = 7
    cond[0] = wp.int32(refresh[0] != 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int],
                       status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


class IterationGraph:
    """Captured CUDA Graph executing solver iterations (and optional resident steps) on GPU."""

    def __init__(self, solver, state, control, *, body_stiffness, cloth_stiffness):
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.body_stiffness = body_stiffness
        self.cloth_stiffness = cloth_stiffness
        self.key = (body_stiffness, cloth_stiffness)
        self.network = solver.inference_network()
        self.resident = None
        self.last_status = [0] * _STATUS_SIZE

        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        if solver.bdf2 and state.previous_positions is None:
            raise RuntimeError("the captured graph runs BDF2 steps only; the first (Euler) step must run eagerly")
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        prev_pos = state.positions if state.previous_positions is None else state.previous_positions
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            previous_positions=prev_pos.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.planes().clone() if isinstance(contact, BodyContact) else contact.clone()

        if isinstance(solver.energy, StitchEnergy):
            base_stitch = solver.energy
            self.energy = StitchEnergy(
                base_stitch.base,
                base_stitch.indices,
                base_stitch.ratios,
                base_stitch.stiffness,
                base_stitch.attachment_ids,
                base_stitch.attachment_stiffness,
            )
            targets = control.attachment_targets
            if targets is None:
                targets = base_stitch.targets
            self.energy.targets = None if targets is None else targets.clone()
        else:
            self.energy = solver.energy

    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        raw = state.collision_snapshot.contacts
        vt_reserve, ee_reserve = solver.config.graph_pair_reserve or (0, 0)
        headroom = 8 if getattr(solver.detector, "surface_ids", None) is not None else 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(solver.config.query_radius),
        )
        self.snapshot = ContactSnapshot(state.collision_snapshot.reference.clone(), self.pairs)
        self.snapshot_source = None

        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=device)
        self.pair_counts = self.status[_VT_COUNT:_EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.no_refresh = torch.zeros_like(self.condition)
        self.safe = torch.ones_like(self.condition)
        self.prepare_pending = torch.zeros_like(self.condition)
        self.finish_flag = torch.zeros_like(self.condition)
        self.stick_gate = torch.zeros_like(self.condition)
        self.done = torch.zeros_like(self.condition)

        # Early exit (`_accept`): tolerance, then what the fused network leaves behind, then this graph's memory.
        tolerance = float(solver.config.tolerance)
        if tolerance > 0.0:
            if not isinstance(self.network, FusedOptimizer):
                raise NotImplementedError("solver.tolerance needs the fused network (width 96, depth 1)")
            net = self.network
            # a force that inertia alone would turn into a `tolerance` displacement of the lightest vertex
            mass = solver.model.vertex_mass
            floor = (tolerance * float(mass[mass > 0].min()) / solver.base_energy.inertia_dt ** 2) ** 2
            self.calm_reference = torch.zeros(len(net.parts), device=device)
            self.early_exit = [tolerance, wp.from_torch(net.update_peak), wp.from_torch(net.stat), len(net.parts),
                               int(net.parts_padded), wp.from_torch(self.calm_reference), floor]
        else:
            empty = wp.from_torch(torch.zeros(1, device=device))
            self.early_exit = [0.0, empty, empty, 0, 0, empty, 0.0]

        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.safe_wp = wp.from_torch(self.safe)
        self.prepare_pending_wp = wp.from_torch(self.prepare_pending)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)

        if solver.dat is not None:
            # The start-of-step guess is walked to through DAT with re-detection (`_predictor_step`): one projection
            # stops at the DAT ball around the contact snapshot's reference, short of the guess.
            # Without gravity in the guess it is the inertial position itself (`Solver.predict` writes both), unless
            # the collider barrier moves the guess.
            mode = solver.config.initialization
            aliased = ((mode == "inertial" or (mode != "extrapolated" and solver.model.config.gravity == 0.0))
                       and not solver.barrier and not solver.config.rigid_step)
            self.pred_remaining = torch.zeros_like(self.condition)
            self.pred_cond = torch.zeros_like(self.condition)
            self.pred_target = self.state.inertial if aliased else torch.empty_like(state.positions)
            self.walk_reference = torch.empty_like(state.positions)
            self.pred_remaining_wp = wp.from_torch(self.pred_remaining)
            self.pred_cond_wp = wp.from_torch(self.pred_cond)
        else:
            self.pred_target = None

        self.surface_ids = getattr(solver.detector, "surface_ids", None)
        self.surface_ids_wp = None if self.surface_ids is None else wp.from_torch(self.surface_ids)

        num_components = len(solver.body_query.components) if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=device)

        source_query = solver.detector.captured_query if solver.dat is not None else None
        self.query_source = source_query
        if source_query is not None:
            self.query = GridQuery(
                solver.detector,
                source_query.positions,
                source_query.radius,
                source_query.epsilon,
                source_query.capacities,
                capture=False,
            )
        else:
            self.query = None
        self.no_cloth_contact = solver.dat is None and solver.model.config.cloth_contact_stiffness == 0.0
        self.prepare_in_graph = (self.query is not None and solver.config.reuse_contacts) or self.no_cloth_contact

    def _capture_graph(self, state, control):
        device = state.positions.device
        self.load(state, control)
        stream = owned_stream(self, device)
        stream.wait_stream(torch.cuda.current_stream(device))
        warp_stream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(device).wait_stream(stream)
        # Private pool keeps temporary allocations valid across conditional captures.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (no_gc(), torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                self._capture_body(warp_stream)
            finally:
                self.wp_graph = wp.capture_end(stream=warp_stream)
        self.snapshot_source = None

    def _launch_finish(self):
        state = self.state
        base = self.solver.base_energy
        rigid = self.solver.rigid()
        if rigid is not None:  # (as `Solver.accept`) once the time step's iterations are done
            wp.launch(_done_gate, 1, inputs=[self.status_wp, int(self.solver.config.iterations),
                                             wp.from_torch(self.done)])
            wp.capture_if(wp.from_torch(self.done), lambda: state.candidate.add_(
                rigid.project(state.candidate, state.history.last_update[0])))
        if base.plastic:
            wp.launch(
                _maybe_plastic_flow,
                len(base.bending_state),
                inputs=[
                    from_torch(state.candidate, dtype=wp.vec3),
                    base.static[4],
                    base.bending_state_wp,
                    self.status_wp,
                    self.finish_flag_wp,
                    int(self.solver.config.iterations),
                ],
            )
        if base.body_slip is not None:
            # Must run before `_maybe_finish`: it reads the start-of-step `positions`.
            wp.launch(_finish_gate, 1, inputs=[self.status_wp, self.finish_flag_wp,
                                               int(self.solver.config.iterations), wp.from_torch(self.stick_gate)])
            base.stick_commit(state.candidate, state.positions, self.body, self.pairs,
                              pair_counts=self.pair_counts, gate=self.stick_gate)
        wp.launch(
            _maybe_finish,
            len(state.positions),
            inputs=[
                from_torch(state.candidate, dtype=wp.vec3),
                from_torch(state.positions, dtype=wp.vec3),
                from_torch(state.velocity, dtype=wp.vec3),
                from_torch(state.previous_velocity, dtype=wp.vec3),
                from_torch(state.previous_positions, dtype=wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
                int(self.solver.bdf2),
            ],
        )

    def _warmup(self, state, control):
        if self.prepare_in_graph:
            self.refit_body()
            self.prepare()
            if self.pred_target is not None:
                self._predictor_step()
        self.snapshot_source = None
        self.load(state, control)
        self.iteration()
        if self.query is not None:
            self.refresh()
        self.finish_flag.zero_()
        self._launch_finish()
        self.snapshot_source = None
        self.load(state, control)

    def _capture_body(self, warp_stream):
        if self.prepare_in_graph:
            # Warp's BVH refit needs scratch storage outside CUDA conditional nodes;
            # the contact query itself runs inside `prepare` only when `prepare_pending == 1`.
            self.refit_body()
            wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
        self._launch_finish()

    def mark_resident(self, state):
        self.resident = (state, state.frame)

    def is_resident(self, state, key):
        return (
            self.prepare_in_graph
            and self.key == key
            and self.resident is not None
            and self.resident[0] is state
            and self.resident[1] == state.frame
            and self.query_source is self.solver.detector.captured_query
        )

    def fits(self, snapshot):
        if self.query is not None and self.query_source is not self.solver.detector.captured_query:
            return False
        return all(src.numel() <= dst.numel() for src, dst in zip(snapshot.contacts.tensors(), self.pairs.tensors()))

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            dst[:len(src)].copy_(src)
        self.status[_VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[_EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))
        self.snapshot_source = snapshot

    def load_controls(self, control):
        targets = [self.control.body_current, self.control.body_next]
        sources = [control.body_current, control.body_next]
        if control.pin_targets is not None:
            targets.append(self.control.pin_targets)
            sources.append(control.pin_targets)
        if isinstance(self.energy, StitchEnergy) and self.energy.targets is not None:
            targets.append(self.energy.targets)
            attachment_targets = control.attachment_targets
            if attachment_targets is None:
                attachment_targets = self.solver.energy.targets
            sources.append(attachment_targets)
        torch._foreach_copy_(targets, sources)

    def load(self, state, control):
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.previous_positions,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        prev_pos = state.positions if state.previous_positions is None else state.previous_positions
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            prev_pos,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend((self.body.collision_points, self.body.collision_displacement, self.body.collision_normals))
            sources.extend((contact.collision_points, contact.collision_displacement, contact.collision_normals))
            if self.solver.body_query is not None:
                self.solver.body_query.invalidate_cache(self.body_prev_faces)
            else:
                self.body_prev_faces.fill_(-1)
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        self.status[ITER_INDEX].fill_(state.iteration)
        self.status[_UPDATED].zero_()
        self.prepare_pending.zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.control.body_next, merged=len(body_query.components) == 1)

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        if solver.prescribe_pins and solver.has_pins:
            state.positions[solver.pin_indices] = control.pin_targets
        if solver.body_query is not None:
            cull_radius = max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius)
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
                max_dist=1.0e8,
                cull_radius=cull_radius,
                prev_faces=self.body_prev_faces,
                refit=False,
                swept=solver.barrier,
            )
        if solver.dat is None:
            # (as `Solver.prepare`: the cloth contacts are detected at the start guess, its choice does not see them)
            solver.predict(state, control, inertial_out=state.inertial, target_out=state.candidate,
                           gradient=lambda x, inertial: self.energy.gradient(
                               x, inertial, state.positions, self.body, cloth_pairs=None,
                               body_stiffness=self.body_stiffness, cloth_stiffness=self.cloth_stiffness))
            if solver.rigid() is not None:
                state.candidate.copy_(solver.rigid().start(state.positions, state.candidate))
            if solver.barrier:
                state.candidate.copy_(solver.hold_start(state.positions, state.candidate, self.body, control))
            self.status[_REFRESH:_REFRESH + 1].zero_()
            self.condition.fill_(1)
            self.prepare_pending.zero_()
            return
        self.status[_REFRESH:_REFRESH + 1].zero_()
        target = self.pred_target
        solver.predict(state, control, inertial_out=state.inertial, target_out=target,
                       gradient=lambda x, inertial: self.energy.gradient(
                           x, inertial, state.positions, self.body, cloth_pairs=self.pairs,
                           pair_counts=self.pair_counts, body_stiffness=self.body_stiffness,
                           cloth_stiffness=self.cloth_stiffness, reference=self.snapshot.reference))
        if solver.rigid() is not None:
            target.copy_(solver.rigid().start(state.positions, target))
        if solver.barrier:
            target.copy_(solver.hold_start(state.positions, target, self.body, control))
        projection = solver.dat.project(
            self.snapshot, target, state.positions, pair_counts=self.pair_counts,
        )
        state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self._walk_refresh)
        wp.launch(
            _predictor_init,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )
        wp.capture_while(self.pred_cond_wp, self._predictor_step)
        self.condition.copy_(1 - self.status[_REFRESH:_REFRESH + 1])
        self.prepare_pending.zero_()

    def _predictor_step(self):
        projection = self.solver.dat.project(
            self.snapshot, self.pred_target, self.state.candidate, pair_counts=self.pair_counts,
        )
        self.state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self._walk_refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    def iteration(self):
        state = self.state
        control = self.control
        solver = self.solver
        current = state.candidate
        gradient = self.energy.gradient(
            current,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts,
            body_stiffness=self.body_stiffness,
            cloth_stiffness=self.cloth_stiffness,
            reference=self.snapshot.reference,
        )
        solver.release_held(gradient, current, self.body)
        rigid, moved = solver.rigid(), None
        if rigid is not None:  # (as `Solver.iterate`)
            moved = rigid(current, gradient)
        update, history = self.network(
            gradient=gradient[None],
            history=state.history,
            pinned=solver.model.pinned,
            graph=solver.graph,
        )
        proposal = solver.constrain((current if moved is None else moved) + update[0], control)
        proposal = solver.hold_outside(proposal, self.body)
        refresh = self.no_refresh
        if solver.dat is not None:
            projection = solver.dat.project(
                self.snapshot, proposal, current, pair_counts=self.pair_counts,
            )
            proposal = projection.positions
            refresh = projection.needs_refresh
        arrays = [
            from_torch(tensor.reshape(-1, 3), dtype=wp.vec3)
            for tensor in (
                current,
                proposal,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
                current[:0] if moved is None else moved,
                update,
            )
        ]
        host_refresh = self.no_refresh if self.query is not None else refresh
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        wp.launch(
            _accept,
            len(current),
            inputs=[*arrays, self.status_wp, self.condition_wp, wp.from_torch(host_refresh), float(max_log_scale),
                    *self.early_exit],
        )
        if self.query is not None:
            wp.capture_if(wp.from_torch(refresh), self.refresh)

    def _walk_refresh(self):
        self.solver.dat.walk_reference(self.state.candidate, self.pred_target, out=self.walk_reference)
        self.refresh(self.walk_reference)

    def refresh(self, reference=None):
        """Detect contacts at `reference` (default: the candidate), which becomes the snapshot's reference."""
        reference = self.state.candidate if reference is None else reference
        if self.surface_ids is not None:
            torch.index_select(reference, 0, self.surface_ids, out=self.query.positions)
        else:
            self.query.positions.copy_(reference)
        self.query.calculate()
        wp.launch(
            _check_capacity,
            1,
            inputs=[
                wp.from_torch(self.query.summary),
                len(self.pairs.vertex_ids),
                len(self.pairs.edge_a),
                self.query.vt.capacity,
                self.query.ee.capacity,
                self.query.vt.limit is None,
                self.query.ee.limit is None,
                self.safe_wp,
                self.status_wp,
                self.condition_wp,
            ],
        )
        wp.capture_if(self.safe_wp, lambda: self.pack_snapshot(reference))

    def _pack_slot(self, slot, sources, targets):
        pack[(triton.cdiv(slot.counts.numel(), 4),)](
            slot.kept, slot.targets, slot.offsets, sources, targets,
            slot.counts.numel(), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
        )

    def pack_snapshot(self, reference):
        self.snapshot.reference.copy_(reference)
        if self.query.counting is not None:
            self.query.counting.copy_pairs_into(
                self.pairs, self.status_wp, self.surface_ids_wp, self.bucket_ends_wp,
            )
            return
        self._pack_slot(self.query.vt, self.pairs.vertex_ids, self.pairs.face_ids)
        if self.surface_ids_wp is not None:
            wp.launch(
                _remap_surface_ids,
                len(self.pairs.vertex_ids),
                inputs=[from_torch(self.pairs.vertex_ids), self.surface_ids_wp, self.status_wp],
            )
        self._pack_slot(self.query.ee, self.pairs.edge_a, self.pairs.edge_b)
        self.bucket_ends[:16].copy_(self.status[_VT_COUNT:_VT_COUNT + 1].expand(16))
        self.bucket_ends[16:].copy_(self.status[_EE_COUNT:_EE_COUNT + 1].expand(16))

    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[_UPDATED] and self.query.counting is None:
            self.solver.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.solver.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    def run(self):
        self.status[_LIMIT].fill_(self.solver.config.iterations)
        self.condition.fill_(1)
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return self.last_status[ITER_INDEX], self.last_status[_REFRESH]

    def run_resident_batch(self, controls, *, do_finish_last):
        stream = stream_from_torch(torch.cuda.current_stream(self.state.positions.device))
        last_idx = len(controls) - 1
        for idx, control in enumerate(controls):
            self.load_controls(control)
            do_finish = int(do_finish_last) if idx == last_idx else 1
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.launch(
                    _reset_step_status,
                    1,
                    inputs=[
                        self.status_wp,
                        self.prepare_pending_wp,
                        self.finish_flag_wp,
                        self.condition_wp,
                        self.solver.config.iterations,
                        do_finish,
                        int(idx == 0),
                    ],
                )
            self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return bool(self.last_status[_OVERFLOW] or self.last_status[_REFRESH])

    def active_pairs(self) -> ContactPairs:
        vt_count = self.last_status[_VT_COUNT]
        ee_count = self.last_status[_EE_COUNT]
        return ContactPairs(
            self.pairs.vertex_ids[:vt_count],
            self.pairs.face_ids[:vt_count],
            self.pairs.edge_a[:ee_count],
            self.pairs.edge_b[:ee_count],
        )

    def store_snapshot(self, state):
        if self.query is not None and self.last_status[_UPDATED] and not self.last_status[_REFRESH]:
            vt_count = self.last_status[_VT_COUNT]
            ee_count = self.last_status[_EE_COUNT]
            pairs = ContactPairs(
                self.pairs.vertex_ids[:vt_count].clone(),
                self.pairs.face_ids[:vt_count].clone(),
                self.pairs.edge_a[:ee_count].clone(),
                self.pairs.edge_b[:ee_count].clone(),
                bucket_ends=self.bucket_ends.clone(),
                bucket_radius=self.pairs.bucket_radius,
            )
            state.collision_snapshot = ContactSnapshot(self.snapshot.reference.clone(), pairs)
            self.snapshot_source = state.collision_snapshot

    def store(self, state, *, materialize_snapshot=True):
        state.candidate = self.state.candidate.clone()
        state.inertial = self.state.inertial.clone()
        state.body_contact = self.body
        state.history = self.state.history.clone()
        if materialize_snapshot:
            self.store_snapshot(state)
