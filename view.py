"""Interactive viewer: steps a scene in real time and streams it to a browser (viser).

    python view.py --config examples/configs/crumple.yaml      # then open http://<host>:8080

Left-drag the deformable to pull it. With --probe, drag the gizmo to push a kinematic sphere around.
The panel switches between the configs of the directory and edits a scene's parameters; "Restart" applies them.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import threading
import time
import traceback

import numpy as np
import torch
import trimesh
import viser
import yaml

from infer import Simulation, load_plan_and_scene, parse_value, scene_network
from nedo.config import TetMaterial, resolve_device
from nedo.energy import StitchEnergy
from nedo.energy.grab import GrabEnergy
from nedo.scene import Scene

_PALETTE = [(221, 168, 73), (39, 125, 168), (160, 97, 168), (64, 156, 125), (218, 113, 94), (117, 138, 189)]
_BODY_COLOR = (184, 191, 199)
GRAB_SLOTS = 12  # vertices pulled by one drag
PROBE_SPEED = 0.6  # m/s, cap on how fast the probe follows its gizmo


def add_probe(scene: Scene, radius: float, centre: np.ndarray, max_step: float) -> dict:
    """Append a kinematic sphere to the scene's collider.

    Returns {"centre", "target", "faces"} (numpy, world). The viewer writes `target`; every `scene.body_at` call (one per
    time step) moves `centre` toward it by at most `max_step`, so a jumping gizmo cannot tunnel the sphere through.
    """
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    device = scene.rest.device
    vertices = torch.as_tensor(sphere.vertices, dtype=torch.float32, device=device)
    inner = replace(scene)  # keeps the original collider schedule
    faces = torch.as_tensor(sphere.faces, dtype=torch.long, device=device) + len(inner.body_at(0.0))
    scene.body_faces = torch.cat((scene.body_faces, faces))
    if scene.body_faces_without_hands is not None:
        scene.body_faces_without_hands = torch.cat((scene.body_faces_without_hands, faces))
    probe = {"centre": np.array(centre, dtype=np.float32), "target": np.array(centre, dtype=np.float32),
             "faces": len(faces)}  # the probe's triangles are the last `faces` rows of scene.body_faces

    def body_at(t: float) -> torch.Tensor:
        step = probe["target"] - probe["centre"]
        probe["centre"] += step * min(1.0, max_step / (float(np.linalg.norm(step)) + 1e-12))
        return torch.cat((inner.body_at(t), vertices + vertices.new_tensor(probe["centre"])))

    scene.body_fn = body_at
    return probe


def _yaml(value) -> str:
    """One-line YAML that PyYAML reads back as the same value (json.dumps would write 1e-05, which it reads as text)."""
    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=float("inf"))
    return text.strip().removesuffix("...").strip()


def scene_parameters(plan: dict, config, scene: Scene) -> dict[str, dict]:
    """The entries of a loaded scene that `--set section.key=value` can change, with their effective values."""
    mixed = scene.tets is not None and len(scene.faces) > 0
    cloth = scene.tets is None or mixed
    sections = {
        "scene": {key: value for key, value in (plan.get("scene") or {}).items() if key != "type"},
        "material": asdict(config.material) if cloth else asdict(TetMaterial(**(plan.get("material") or {}))),
        "tet_material": asdict(TetMaterial(**(plan.get("tet_material") or {}))) if mixed else {},
        "physics": asdict(config.physics),
        "solver": asdict(config.solver),
        "rigid": plan.get("rigid") or {},
    }
    return json.loads(json.dumps({name: entries for name, entries in sections.items() if entries}))


class Viewer:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.drag = None  # {"ids": (K,), "offsets": (K, 3), "point": (3,)} while the user pulls the deformable
        # Set by GUI callbacks, served by the loop thread: ("config", name) | ("restart", None) | ("defaults", None)
        self.request = None
        self.server = viser.ViserServer(host=args.host, port=args.port, verbose=not args.frames)
        self.server.scene.set_up_direction("+y")

        self.config_path = args.config.resolve()
        self.base_overrides = list(args.set)  # --set entries; they belong to the config given on the command line
        gui = self.server.gui
        self.status = gui.add_markdown("starting…")
        self.error = gui.add_markdown("")
        names = sorted(path.stem for path in self.config_path.parent.glob("*.yaml"))
        self.config_choice = gui.add_dropdown("Config", names, initial_value=self.config_path.stem)
        self.config_choice.on_update(self._on_config)
        self.running = gui.add_checkbox("Run", True)
        self.substeps = gui.add_slider("Steps per frame", 1, 20, 1, 1)
        self.strength = gui.add_slider("Grab strength", 1.0, 200.0, 1.0, 20.0)
        gui.add_button("Restart", hint="Rebuild the scene with the parameters below").on_click(
            lambda _: setattr(self, "request", ("restart", None)))
        gui.add_button("Default parameters", hint="Undo all parameter edits and restart").on_click(
            lambda _: setattr(self, "request", ("defaults", None)))
        self.parameter_folder = None
        self.fields = {}  # (section, key) -> (GUI handle, value the config gives)
        self.server.on_client_connect(self._place_camera)
        self.load(self.config_path, self.base_overrides, new_config=True)

    # ------------------------------------------------------------------ scene
    def load(self, config_path: Path, overrides: list[str], *, new_config: bool):
        """Build the scene of `config_path` with `overrides` and switch to it: simulation, display meshes and, for a
        new config, the parameter fields and the camera. If building raises, the running scene is left as it is."""
        args = self.args
        weights, scene_sets = scene_network(config_path, args.weights)
        plan, config, scene = load_plan_and_scene(config_path, resolve_device(), [*scene_sets, *overrides])
        parameters = scene_parameters(plan, config, scene)
        probe = None
        if args.probe > 0 and not plan.get("deformable_body") and "body_motion" not in plan:
            low, high = scene.positions.min(0).values.cpu().numpy(), scene.positions.max(0).values.cpu().numpy()
            centre = (low + high) / 2
            centre[1] = high[1] + args.probe + 0.05
            probe = add_probe(scene, args.probe, centre, PROBE_SPEED * config.physics.dt)
        sim = Simulation(plan, config, scene, weights)

        # Mouse pulling needs the plain solver: the co-simulation solvers evaluate the energy themselves.
        grab = None
        if sim.joint_body is None:
            solver = sim.solver
            holder = solver.energy if isinstance(solver.energy, StitchEnergy) else solver  # StitchEnergy stays outermost
            attribute = "base" if holder is solver.energy else "energy"
            grab = GrabEnergy(getattr(holder, attribute), GRAB_SLOTS, scene.rest.device)
            setattr(holder, attribute, grab)
        sim.advance(1)  # a bad parameter may only fail once the scene steps, so step before switching to it

        # Built: from here on nothing fails, so the old scene can go.
        self.config_path, self.sim, self.probe, self.grab = config_path, sim, probe, grab
        if grab is not None:
            self.grab_unit = float(sim.model.vertex_mass.mean()) / sim.dt**2  # N/m per unit of "Grab strength"
        if new_config:
            self._build_parameter_fields(parameters)
        self.substeps.value = max(1, round(1.0 / (args.fps * sim.dt)))
        scene_api = self.server.scene
        scene_api.reset()
        self.positions = sim.state.positions.cpu().numpy()
        faces = sim.model.faces.cpu().numpy()
        if scene.tet_components is not None:
            face_component = scene.tet_components[sim.model.face_tet_ids.cpu().numpy()]
        else:
            face_component = scene.components[faces[:, 0]]
        self.meshes = []  # (handle, vertex ids into the solver's positions)
        for component in np.unique(face_component):
            ids, local = np.unique(faces[face_component == component], return_inverse=True)
            handle = scene_api.add_mesh_simple(
                f"/deformable/{component}", self.positions[ids], local.reshape(-1, 3),
                color=_PALETTE[int(component) % len(_PALETTE)], side="double")
            if self.grab is not None:
                handle.on_drag(self._on_drag)
            self.meshes.append((handle, ids))

        self.body_handle = self.shown_body = self.probe_handle = None
        body_faces = scene.body_faces.cpu().numpy()
        if self.probe is not None:
            # The probe is drawn on its own (opaque, at its physical position, which lags the gizmo).
            body_faces = body_faces[:-self.probe["faces"]]
            self.probe_handle = scene_api.add_icosphere(
                "/probe_sphere", radius=args.probe, color=(90, 110, 140), position=self.probe["centre"])
            gizmo = scene_api.add_transform_controls(
                "/probe", scale=4 * args.probe, disable_rotations=True, depth_test=False,
                position=self.probe["centre"])
            gizmo.on_update(lambda _: self.probe.__setitem__("target", np.array(gizmo.position, dtype=np.float32)))
        if len(body_faces):
            self.body_handle = scene_api.add_mesh_simple(
                "/collider", sim.body.cpu().numpy(), body_faces,
                color=_BODY_COLOR, opacity=plan.get("render", {}).get("body_opacity"))
            self.shown_body = sim.body
        if new_config:
            for client in self.server.get_clients().values():
                self._place_camera(client)

    # ------------------------------------------------------------------ parameters
    def _build_parameter_fields(self, parameters: dict[str, dict]):
        """One field per scene entry, grouped by YAML section. Booleans are checkboxes and strings plain text;
        everything else (numbers, null, lists) is a text field holding YAML."""
        gui = self.server.gui
        if self.parameter_folder is not None:
            self.parameter_folder.remove()
        self.fields = {}
        self.parameter_folder = gui.add_folder("Parameters", expand_by_default=False)
        with self.parameter_folder:
            for section, entries in parameters.items():
                with gui.add_folder(section, expand_by_default=False):
                    for key, value in entries.items():
                        if isinstance(value, bool):
                            handle = gui.add_checkbox(key, value)
                        elif isinstance(value, str):
                            handle = gui.add_text(key, value, multiline="\n" in value)
                        else:
                            handle = gui.add_text(key, _yaml(value))
                        self.fields[(section, key)] = (handle, value)

    def _edited_overrides(self) -> list[str]:
        """`section.key=value` for every field that differs from what the config gives."""
        overrides = []
        for (section, key), (handle, default) in self.fields.items():
            value = handle.value if isinstance(default, (bool, str)) else parse_value(handle.value)
            if value != default:
                overrides.append(f"{section}.{key}={_yaml(value)}")
        return overrides

    def _on_config(self, _event):
        if self.config_choice.value != self.config_path.stem:
            self.request = ("config", self.config_choice.value)

    def _serve(self, request):
        """Carry out a GUI request. A scene that cannot be built (a bad parameter, missing data) is reported in the
        panel and the current one keeps running."""
        kind, name = request
        with self.lock:
            self.drag = None
        self.status.content = "loading…"
        try:
            if kind == "config":
                self.load(self.config_path.with_name(f"{name}.yaml"), [], new_config=True)
                self.base_overrides = []
            else:
                if kind == "defaults":
                    for handle, default in self.fields.values():
                        handle.value = default if isinstance(default, (bool, str)) else _yaml(default)
                self.load(self.config_path, self.base_overrides + self._edited_overrides(), new_config=False)
        except Exception as error:
            traceback.print_exc()
            self.error.content = f"**Could not build the scene**\n\n`{type(error).__name__}: {error}`"
            self.config_choice.value = self.config_path.stem
        else:
            self.error.content = ""

    def _place_camera(self, client):
        render = self.sim.plan.get("render") or {}
        low, high = self.positions.min(0), self.positions.max(0)
        centre = np.array(render.get("center", (low + high) / 2), dtype=np.float64)
        direction = np.array(render.get("direction", [0.0, 0.0, 3.0]), dtype=np.float64)
        distance = 2.5 * max(float((high - low).max()), 0.2)
        client.camera.position = centre + direction / np.linalg.norm(direction) * distance
        client.camera.look_at = centre

    # ------------------------------------------------------------------ interaction
    def _on_drag(self, event):
        with self.lock:
            if event.phase == "end":
                self.drag = None
                return
            if event.phase == "start" or self.drag is None:
                start = np.array(event.start_position, dtype=np.float32)
                ids = np.argsort(np.linalg.norm(self.positions - start, axis=1))[:GRAB_SLOTS]
                self.drag = {"ids": ids, "offsets": self.positions[ids] - start}
            self.drag["point"] = np.array(event.end_position, dtype=np.float32)

    def _apply_drag(self):
        if self.grab is None:
            return
        with self.lock:
            drag = None if self.drag is None else dict(self.drag)
        if drag is None:
            self.grab.stiffness.zero_()
            return
        device = self.grab.ids.device
        self.grab.ids.copy_(torch.as_tensor(drag["ids"], dtype=torch.int32, device=device))
        self.grab.targets.copy_(torch.as_tensor(drag["point"] + drag["offsets"], device=device))
        self.grab.stiffness.fill_(self.strength.value * self.grab_unit)

    # ------------------------------------------------------------------ loop
    def frame(self) -> float:
        """Advance and publish one display frame. Returns the wall seconds spent simulating."""
        request, self.request = self.request, None
        if request is not None:
            self._serve(request)
        spent = 0.0
        if self.running.value:
            self._apply_drag()
            started = time.perf_counter()
            self.sim.advance(int(self.substeps.value))
            self.positions = self.sim.state.positions.cpu().numpy()  # the copy waits for the step to finish
            spent = time.perf_counter() - started
            for handle, ids in self.meshes:
                handle.vertices = self.positions[ids]
            # A co-simulated body is one tensor updated in place; scheduled colliders come as a new tensor when moved.
            if self.body_handle is not None and (
                    self.sim.joint_body is not None or self.sim.body is not self.shown_body):
                self.shown_body = self.sim.body
                self.body_handle.vertices = self.shown_body.cpu().numpy()
            if self.probe_handle is not None:
                self.probe_handle.position = self.probe["centre"]
        return spent

    def run(self):
        frame_seconds = 1.0 / self.args.fps
        spent_avg = pace_avg = None
        count = 0
        while not self.args.frames or count < self.args.frames:
            started = time.perf_counter()
            spent = self.frame()
            time.sleep(max(0.0, frame_seconds - (time.perf_counter() - started)))
            count += 1
            if not self.running.value or count < 5:  # skip graph capture and warm-up frames
                continue
            wall = time.perf_counter() - started
            simulated = int(self.substeps.value) * self.sim.dt
            spent_avg = spent if spent_avg is None else 0.95 * spent_avg + 0.05 * spent
            pace_avg = simulated / wall if pace_avg is None else 0.95 * pace_avg + 0.05 * simulated / wall
            if count % 15 == 0:
                state = self.sim.state
                self.status.content = (
                    f"**{self.config_path.stem}** · {len(state.positions):,} vertices · t = {state.frame * self.sim.dt:.2f} s\n\n"
                    f"pace **{pace_avg:.2f}×** real time · simulation {1e3 * spent_avg:.1f} ms/frame "
                    f"({simulated / spent_avg:.1f}× headroom)"
                )
        if spent_avg is not None:
            print(f"RESULT frames={count} sim_ms_per_frame={1e3 * spent_avg:.2f} pace={pace_avg:.2f} "
                  f"headroom={int(self.substeps.value) * self.sim.dt / spent_avg:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "examples/configs/crumple.yaml",
                        help="Scene to start with; the panel offers every config in the same directory")
    parser.add_argument("--weights", type=Path,
                        help="Network for every scene (default: each scene's `weights` with its `with_weights` "
                             "settings, else the released network)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fps", type=float, default=60.0, help="Display frames per second")
    parser.add_argument("--probe", type=float, default=0.0, metavar="RADIUS",
                        help="Add a draggable kinematic sphere of this radius [m] to the collider")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="Override a scene YAML entry (repeatable)")
    parser.add_argument("--frames", type=int, default=0, help="Stop after this many frames and print timing (0 = run)")
    Viewer(parser.parse_args()).run()


if __name__ == "__main__":
    main()
