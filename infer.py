"""Run inference on a scene specified by a YAML file."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from examples.scenes import generated_scene
from nedo.collision.joint import JointBodyConfig
from nedo.collision.topology import morton_mesh_permutation
from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config, resolve_device
from nedo.energy import StitchEnergy
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.rigid import RigidWorld
from nedo.scene import Scene
from nedo.solver.joint_body import JointBody
from nedo.solver.solver import Solver
from nedo.solver.deformable_body import DeformableBody, DeformableBodyConfig
from nedo.state import Control, State


def reorder_scene(scene: Scene):
    """Morton-order vertices and elements for better GPU cache locality."""
    # Preserve original vertex ordering for pinned scenes so pins_at() indices stay aligned.
    if scene.pin_mask is not None and bool(scene.pin_mask.any()):
        return None, None
    elements = scene.tets if scene.tets is not None else scene.faces
    perm, inv_perm, elem_order = morton_mesh_permutation(scene.rest, elements, scene.groups)
    if scene.groups is not None:
        scene.groups = scene.groups[perm].contiguous()
    scene.rest = scene.rest[perm].contiguous()
    scene.positions = scene.positions[perm].contiguous()
    scene.velocity = scene.velocity[perm].contiguous()
    scene.components = scene.components[perm.cpu().numpy()]
    if scene.tets is not None:
        scene.tets = inv_perm[scene.tets][elem_order].contiguous()
        if scene.tet_density is not None:
            scene.tet_density = scene.tet_density[elem_order].contiguous()
        if scene.tet_stiffness_scale is not None:
            scene.tet_stiffness_scale = scene.tet_stiffness_scale[elem_order].contiguous()
        if scene.tet_components is not None:
            scene.tet_components = scene.tet_components[elem_order.cpu().numpy()]
        if scene.skin_tets is not None:
            scene.skin_tets = inv_perm[scene.skin_tets].contiguous()
        if len(scene.faces):  # mixed scene: the cloth triangles follow the tets' vertex order
            faces = inv_perm[scene.faces]
            scene.faces = faces[torch.argsort(faces.amin(1))].contiguous()
    else:
        scene.faces = inv_perm[scene.faces][elem_order].contiguous()
    if scene.stitch_indices.numel():
        scene.stitch_indices = inv_perm[scene.stitch_indices].contiguous()
    if scene.attachment_ids.numel():
        scene.attachment_ids = inv_perm[scene.attachment_ids].contiguous()
    return perm, inv_perm


def with_scene_constraints(energy, scene: Scene, plan: dict):
    attachment_stiffness = plan.get("attachment_stiffness", 0.0)
    ids = scene.attachment_ids if attachment_stiffness else scene.attachment_ids[:0]
    if not (scene.stitch_indices.numel() or ids.numel()):
        return energy
    stiffness = plan["stitch_stiffness"] if scene.stitch_indices.numel() else 0.0
    return StitchEnergy(
        energy, scene.stitch_indices, scene.stitch_ratios, stiffness, ids, attachment_stiffness,
    )


def hold_final_pose(scene: Scene, seconds: float):
    if scene.bodies is None:
        raise ValueError("hold_seconds is only supported for recorded body trajectories")
    scene.bodies = torch.cat((scene.bodies, scene.bodies[-1:]))
    scene.times = np.append(scene.times, scene.times[-1] + seconds)


def parse_value(text: str):
    """A parameter value typed by a person: YAML, except that numbers like 1e-5, which PyYAML reads as strings
    (it wants 1.0e-5), are numbers."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def load_plan_and_scene(path: Path, device: torch.device, overrides=()):
    plan = yaml.safe_load(path.read_text()) or {}
    for item in overrides:  # "section.key=value"
        keys, value = item.split("=", 1)
        section, key = keys.split(".")
        plan.setdefault(section, {})[key] = parse_value(value)
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    if "scene" in plan:
        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    # `material` is the cloth's, or the tets' in a tet-only scene; a mixed scene adds `tet_material`.
    if scene.tets is None or len(scene.faces):
        config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    if plan.get("hold_seconds", 0.0):
        hold_final_pose(scene, plan["hold_seconds"])
    return plan, config, scene


RELEASED_WEIGHTS = Path(__file__).resolve().parent / "checkpoints/2026-12-08.pt"


def scene_network(config_path: Path, given: Path | None = None) -> tuple[Path, list[str]]:
    """The network a scene runs with and the overrides that go with it. A scene YAML may name its own network with a
    top-level `weights` (a path relative to the YAML) and `with_weights` ({"section.key": value}: settings for that
    network only); without, the released network. `given` (a command line's) wins; the scene's settings then apply
    only if it is the scene's own network, so tools that pass a network get the YAML's plain settings.
    The architecture (`network.coarse`, ...) comes with the checkpoint, not from the YAML."""
    plan = yaml.safe_load(Path(config_path).read_text()) or {}
    own = (Path(config_path).parent / plan["weights"]).resolve() if "weights" in plan else RELEASED_WEIGHTS
    if given is not None and Path(given).resolve() != own:
        if "weights" in plan:
            print(f"note: {Path(config_path).name} is set up for {own.name}; running {Path(given).name} with the "
                  f"YAML's settings, not its `with_weights`", flush=True)
        return Path(given).resolve(), []
    return own, [f"{key}={value}" for key, value in (plan.get("with_weights") or {}).items()]


@torch.no_grad()
def compute_metrics(state, model, solver, joint_body, body, terms, dt, elapsed):
    ratio = model.edge_ratios(state.positions)
    row = {
        "step": state.frame,
        "time": state.frame * dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    if solver.body_query is not None:
        bq = solver.body_query
        planes = getattr(bq, "_metric_planes", None)
        if planes is None or len(planes.collision_points) != len(state.positions):
            planes = bq.allocate_planes(len(state.positions), state.positions.device)
            bq._metric_planes = planes
        bq.query_into(
            state.positions, body, body, planes,
            max_dist=1.0e8, cull_radius=1.0e-3 if bq.all_closed else 0.0, prev_faces=None, refit=True,
        )
        gap = ((state.positions[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if joint_body is not None:
        row.update(joint_body.metrics)
    detector = joint_body.joint.detector if joint_body is not None else solver.detector
    for kind, capacity in [("vt", detector.config.vt_buffer_size), ("ee", detector.config.ee_buffer_size)]:
        if kind in detector.buffers:
            counts = detector.buffers[kind][1]
            row[f"{kind}_max_candidates"] = int(counts.max())
            if capacity is None:
                dropped = 0
            else:
                dropped = int((counts - capacity).clamp_min(0).sum())
            row[f"{kind}_dropped_last_query"] = dropped
    return row


class RolloutRecorder:
    """Record rollout frames into pinned host memory asynchronously without GPU-CPU stalls."""

    def __init__(self, max_frames, cloth_shape, body_shape, inv_perm=None, skin=None):
        self.inv_perm = inv_perm
        self.skin = skin
        save_shape = (len(skin[0]), 3) if skin is not None else cloth_shape
        self.positions = torch.empty((max_frames, *save_shape), dtype=torch.float32, pin_memory=True)
        self.bodies = torch.empty((max_frames, *body_shape), dtype=torch.float32, pin_memory=True)
        self.saved_steps: list[int] = []

    def record(self, frame: int, cloth: torch.Tensor, body: torch.Tensor):
        idx = len(self.saved_steps)
        if self.skin is not None:
            skin_tets, skin_weights = self.skin
            ordered = (cloth[skin_tets] * skin_weights[..., None]).sum(1)
        elif self.inv_perm is not None:
            ordered = cloth[self.inv_perm]
        else:
            ordered = cloth
        self.positions[idx].copy_(ordered, non_blocking=True)
        self.bodies[idx].copy_(body, non_blocking=True)
        self.saved_steps.append(frame)

    def save(self, out: Path, *, faces, body_faces, components, face_components=None, dt, save_stride, result):
        torch.cuda.synchronize()
        count = len(self.saved_steps)
        payload = {
            "positions": self.positions[:count].numpy(),
            "body_positions": self.bodies[:count].numpy(),
            "faces": faces.cpu().numpy(),
            "body_faces": body_faces.cpu().numpy(),
            "component_id": components,
            "saved_steps": np.array(self.saved_steps),
            "times": np.array(self.saved_steps) * dt,
            "dt": dt * save_stride,
            "metadata_json": json.dumps(result),
        }
        if face_components is not None:
            payload["face_component_id"] = face_components
        np.savez(out / "rollout.npz", **payload)
        (out / "result.json").write_text(json.dumps(result, indent=2))


class Simulation:
    """A loaded scene, built and ready to step.

    `state` is the deformable state (vertices in the solver's Morton order; `inv_perm` maps back to the scene's).
    `body` holds the collider vertices at the current frame: the scene's schedule, or the co-simulated soft body.
    """

    def __init__(self, plan: dict, config, scene: Scene, checkpoint_path: Path, *,
                 deformable_body: DeformableBodyConfig | bool | None = None):
        device = scene.rest.device
        self.plan, self.config, self.scene = plan, config, scene
        weights = inference_weights(load_checkpoint(checkpoint_path))
        network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
        network.load_state_dict(weights["network"])

        # MuJoCo rigid bodies (`rigid.mjcf` in the scene YAML) join the scene's colliders; `advance` couples them.
        self.rigid = None
        if "rigid" in plan:
            self.rigid = rigid = RigidWorld(plan["rigid"]["mjcf"], config.physics.dt, config.physics.gravity, device)
            schedule = replace(scene)  # keeps the scene's own colliders
            rigid_offset = len(schedule.body_at(0.0))
            scene.body_faces = torch.cat((scene.body_faces, rigid.faces + rigid_offset))
            scene.body_fn = lambda t: torch.cat((schedule.body_at(t), rigid.vertices()))

        self.orig_faces = scene.faces
        self.orig_components = scene.components
        perm, self.inv_perm = reorder_scene(scene)
        if plan.get("exclude_hand_contact"):
            if scene.body_faces_without_hands is None:
                raise ValueError("exclude_hand_contact requires body_triangles_without_hands in body.npz")
            collision_faces = scene.body_faces_without_hands
        else:
            collision_faces = scene.body_faces

        self.skin = None
        self.face_components = None
        if scene.tets is not None:
            mixed = len(scene.faces) > 0
            tet_material = TetMaterial(**(plan.get("tet_material" if mixed else "material") or {}))
            model = TetModelBuilder(
                scene.rest,
                scene.tets,
                pinned=scene.pin_mask,
                tet_density=scene.tet_density,
                tet_stiffness_scale=scene.tet_stiffness_scale,
                cloth_faces=scene.faces if mixed else None,
                groups=scene.groups,
            ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings,
                    cloth_material=config.material if mixed else None)
            if scene.skin_tets is not None:
                self.skin = (scene.skin_tets, scene.skin_weights)
                self.orig_faces = scene.skin_faces
                self.orig_components = np.zeros(len(scene.skin_tets), dtype=np.int64)
            else:
                self.orig_faces = perm[model.faces] if perm is not None else model.faces
                if scene.tet_components is not None:
                    self.face_components = scene.tet_components[model.face_tet_ids.cpu().numpy()]
        else:
            model = ModelBuilder(
                scene.rest,
                scene.faces,
                pinned=scene.pin_mask,
                stitches=(scene.stitch_indices, scene.stitch_ratios),
            ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)
        solver = Solver(
            model,
            network,
            collision_faces,
            config=config.solver,
            prescribe_pins=scene.prescribe_before_step,
        )
        solver.energy = with_scene_constraints(solver.energy, scene, plan)
        if self.rigid is not None:
            if "deformable_body" in plan or "body_motion" in plan:
                raise ValueError("rigid coupling needs the plain solver, not a co-simulated body")
            self.rigid.bind(solver.body_query.components, rigid_offset)

        self.has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
        has_attachments = self.has_attachments
        previous_body = scene.body_at(0)
        joint_body = None
        plan_db = plan.get("deformable_body")
        use_db = (
            deformable_body is not False
            and (deformable_body is not None or (plan_db is not None and plan_db is not False))
        )
        if use_db:
            db_cfg = (
                deformable_body
                if isinstance(deformable_body, DeformableBodyConfig)
                else DeformableBodyConfig(**(plan_db if isinstance(plan_db, dict) else {}))
            )
            attachments = (
                (scene.attachment_body_ids, scene.attachment_barycentric, scene.attachment_offsets)
                if has_attachments
                else None
            )
            joint_body = DeformableBody(
                solver,
                previous_body,
                collision_faces,
                db_cfg,
                scene.targets if has_attachments else None,
                attachments=attachments,
            )
        elif "body_motion" in plan:
            joint_body = JointBody(
                solver,
                previous_body,
                collision_faces,
                JointBodyConfig(**plan["body_motion"]),
                scene.targets if has_attachments else None,
            )
        self.model, self.solver, self.joint_body = model, solver, joint_body
        self.dt = config.physics.dt
        self.state = State(scene.positions.clone(), scene.velocity.clone())
        self.body = self._scheduled_body = previous_body
        # Whole-batch graph replay needs the plain or the deformable-body solver; JointBody steps one at a time.
        self.can_batch = (joint_body is None or isinstance(joint_body, DeformableBody)) and solver.config.cuda_graph

    @torch.no_grad()
    def advance(self, steps: int, *, measure: bool = False) -> dict:
        """Step `steps` time steps along the scene's collider/pin schedule; energy terms of the last if `measure`."""
        if self.rigid is None:
            return self._advance(steps, measure)
        for index in range(1, steps + 1):  # rigid coupling: predict poses, deformable step, correct with its wrench
            self.rigid.predict()
            terms = self._advance(1, measure and index == steps)
            self.rigid.correct(self.solver.body_wrench(self.state))
            self.body = self._scheduled_body = self.scene.body_at(self.state.frame * self.dt)
        return terms

    def _advance(self, steps: int, measure: bool) -> dict:
        scene, solver, joint_body, state = self.scene, self.solver, self.joint_body, self.state
        controls = []
        for frame in range(state.frame + 1, state.frame + steps + 1):
            t = frame * self.dt
            body = scene.body_at(t)
            pins = scene.pins_at(t).to(body.device) if solver.has_pins else None
            att = scene.targets(body) if self.has_attachments and joint_body is None else None
            controls.append(Control(self._scheduled_body, body, pins, att))
            self._scheduled_body = body
        if joint_body is None:
            terms = solver.step_many(state, controls, compute_last_energy=measure)
            self.body = self._scheduled_body
        elif isinstance(joint_body, DeformableBody):
            terms = joint_body.step_many(state, controls, compute_last_energy=measure)
            self.body = joint_body.positions
        else:
            for index, control in enumerate(controls, 1):
                terms = joint_body.step(state, control, compute_energy=measure and index == len(controls))
            self.body = joint_body.positions
        return terms


def run_rollout(config_path: Path, checkpoint_path: Path | None, output_dir: Path, *,
                collision_backend=None, deformable_body: DeformableBodyConfig | bool | None = None, overrides=()):
    path = config_path.resolve()
    checkpoint_path, scene_sets = scene_network(path, checkpoint_path)
    overrides = [*scene_sets, *overrides]
    plan, config, scene = load_plan_and_scene(path, resolve_device(), overrides)
    if collision_backend is not None:
        config = replace(config, solver=replace(config.solver, collision_backend=collision_backend))
    sim = Simulation(plan, config, scene, checkpoint_path, deformable_body=deformable_body)
    model, solver, joint_body, state = sim.model, sim.solver, sim.joint_body, sim.state

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False) if overrides else path.read_text())

    started = time.monotonic()
    dt = sim.dt
    save_stride = plan["save_stride"]
    check_stride = plan["check_stride"]
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    max_frames = 1 + (steps + save_stride - 1) // save_stride
    recorder = RolloutRecorder(
        max_frames, state.positions.shape, sim.body.shape, inv_perm=sim.inv_perm, skin=sim.skin,
    )
    recorder.record(state.frame, state.positions, sim.body)

    failure = None
    strides = (save_stride, check_stride) if sim.can_batch else (1,)
    try:
        while state.frame < steps:
            start = state.frame
            step = min(min((start // stride + 1) * stride for stride in strides), steps)
            measure_step = step % check_stride == 0 or step == steps
            terms = sim.advance(step - start, measure=measure_step)
            body = sim.body

            if step % save_stride == 0 or step == steps:
                recorder.record(state.frame, state.positions, body)
            if measure_step:
                row = compute_metrics(state, model, solver, joint_body, body, terms, dt, time.monotonic() - started)
                line = json.dumps(row)
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(line + "\n")
                print(line, flush=True)
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        if recorder.saved_steps[-1] != state.frame:
            if joint_body is not None:
                actual_body = joint_body.positions
            else:
                actual_body = scene.body_at(state.frame * dt)
            recorder.record(state.frame, state.positions, actual_body)
        result = {
            "case": path.stem,
            "weights": str(checkpoint_path),
            "collision_backend": config.solver.collision_backend,
            "steps": state.frame,
            "total_steps": steps,
            "status": "failed" if failure else "complete",
            "failure": failure,
            "seconds": round(time.monotonic() - started, 3),
        }
        recorder.save(
            out,
            faces=sim.orig_faces,
            body_faces=scene.body_faces,
            components=sim.orig_components,
            face_components=sim.face_components,
            dt=dt,
            save_stride=save_stride,
            result=result,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path,
                        help="Model weights checkpoint (default: the scene's `weights` with its `with_weights` "
                             "settings, else the released network)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collision-backend", choices=("grid", "counting"), help="Override solver.collision_backend")
    parser.add_argument("--deformable-body", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable or disable DeformableBody co-simulation (defaults to scene YAML)")
    parser.add_argument("--body-target-stiffness", type=float, default=100.0)
    parser.add_argument("--body-membrane-stiffness", type=float, default=800.0)
    parser.add_argument("--body-regularization", choices=("membrane", "laplacian", "none"), default="membrane")
    parser.add_argument("--body-query-radius-scale", type=float, default=1.2)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="Override a scene YAML entry, e.g. --set material.bend_yield=0.02 (repeatable)")
    args = parser.parse_args()
    if args.deformable_body is True:
        db_cfg = DeformableBodyConfig(
            target_stiffness=args.body_target_stiffness,
            membrane_stiffness=args.body_membrane_stiffness,
            regularization=args.body_regularization,
            query_radius_scale=args.body_query_radius_scale,
        )
    elif args.deformable_body is False:
        db_cfg = False
    else:
        db_cfg = None
    run_rollout(
        args.config, args.weights, args.output,
        collision_backend=args.collision_backend, deformable_body=db_cfg, overrides=args.set,
    )


if __name__ == "__main__":
    main()
