"""Stiffer-fabric variants of plain-solver scenes, run with several networks and iteration counts: what a viewer
would notice (completion, stretch, lag against a converged reference, jitter, energy, crossings).

  stiff_scenes.py run SCENE KE NET K OUT [section.key=value ...]
                                                     one run, in this process (writes OUT/rollout.npz, frames.npz)
  stiff_scenes.py batch --root DIR [--runs 3] [--scenes swing,sphere,jump] [--ke 30,100,300] [--nets released,1m,cand]
                        [--K 8,15] [--gpus 0,1]      every missing run, a process each, one per GPU at a time
  stiff_scenes.py report --root DIR [--ref cand:60]  tables (crossings are cached per run in crossings.json)

Runs go to ROOT/<scene>-ke<KE>/<net>-K<K>/<n>/. KE "orig" = the scene's own material. A variant sets tri_ke = KE,
tri_ka = 2 KE (the eval states' ratio, middle of training's 1-3) and keeps density and bending: the scenes'
bending (sphere D ~ 6e-5 N m, jelly 6.2e-6) is already at or above real fabric while their membrane is 10-1000x
too soft, and stiffer bending is a convergence question of its own.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()).parent

NETS = {
    "released": MAIN / "checkpoints/2026-12-08.pt",
    "1m": MAIN / "outputs/train-1m/weights_1000000.pt",
    "cand": MAIN / "outputs/train-coarse-stiff-1m-solver/weights_1000000.pt",  # network.coarse 4 (in the checkpoint)
    "soft2": MAIN / "outputs/train-coarse-1m-solver/weights_1000000.pt",  # two-level, soft recipe (the stack's)
}
# scene: (config, overrides, phases [s]). The swing: jelly's sheet without balls, 0.5 m, 12.5 mm cells, pinned at
# two adjacent corners (x = -0.25), released horizontal, swings in the x-y plane.
SCENES = {
    "swing": ("jelly", ["scene.pin=two_corners", "scene.balls=[]", "scene.side=0.5", "scene.resolution=41",
                        "scene.sheet_height=0.75", "scene.duration=6.0", "render.center=[-0.2,0.52,0.0]",
                        "render.parallel_scale=0.45", "render.resolution=[1620,1080]",
                        "render.direction=[2.0,0.8,2.6]"]),
    "sphere": ("sphere", []),  # 5 sheets drape (0-2 s), the sphere turns once (2-4 s), hold (4-6 s)
    # dress on a dancer who jumps three times (4.4, 6.5, 8.9 s); camera: the scene's own fit, fixed for all runs
    "jump": ("jump", ["render.center=[-0.32,0.89,-0.13]", "render.parallel_scale=1.59",
                      "render.resolution=[1920,1080]", "render.direction=[0.0,0.0,3.0]"]),
}
UNDRIVEN = {"swing": [(0.0, 6.0)], "sphere": [(0.4, 2.0), (4.2, 6.0)], "jump": []}  # energy may only fall there


def overrides(scene, ke, K):
    extra = [] if ke == "orig" else [f"material.tri_ke={float(ke)}", f"material.tri_ka={2 * float(ke)}"]
    return [*SCENES[scene][1], *extra, f"solver.iterations={K}"]


# ------------------------------------------------------------------------------------------------------------- run
def run(scene_name, ke, net, K, out, extra=()):
    import torch
    import yaml
    from infer import RolloutRecorder, Simulation, compute_metrics, load_plan_and_scene
    from nedo.config import resolve_device

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    path = ROOT / "examples/configs" / f"{SCENES[scene_name][0]}.yaml"
    plan, config, scene = load_plan_and_scene(path, resolve_device(), [*overrides(scene_name, ke, K), *extra])
    (out / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    sim = Simulation(plan, config, scene, NETS[net])
    model, state, dt, stride = sim.model, sim.state, sim.dt, plan["save_stride"]
    steps = int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))
    mass = model.vertex_mass.double()
    free = ~model.pinned
    recorder = RolloutRecorder(1 + -(-steps // stride), state.positions.shape, sim.body.shape, inv_perm=sim.inv_perm)
    recorder.record(state.frame, state.positions, sim.body)
    rows, failure, started = [], None, time.monotonic()
    try:
        while state.frame < steps:
            terms = sim.advance(min(stride, steps - state.frame), measure=True)
            recorder.record(state.frame, state.positions, sim.body)
            x, v = state.positions.double(), state.velocity.double()
            if not torch.isfinite(x).all():
                raise FloatingPointError("non-finite positions")
            m = compute_metrics(state, model, sim.solver, None, sim.body, terms, dt, 0.0)
            ratio = model.edge_ratios(state.positions)
            speed = v[free].norm(dim=1)
            row = {"t": state.frame * dt, "wall": time.monotonic() - started,
                   "ke": 0.5 * float((mass * v.square().sum(1)).sum()),
                   "pe": sum(terms[k] for k in ("stretching", "bending", "gravity", "body_contact", "cloth_contact")),
                   **{k: terms[k] for k in ("stretching", "bending", "gravity")},
                   "s50": float(ratio.quantile(0.5)), "s99": float(ratio.quantile(0.99)),
                   "s999": float(ratio.quantile(0.999)), "smax": float(ratio.max()),
                   "depth": m.get("body_max_depth_mm", 0.0),
                   "v_rms": float(speed.square().mean().sqrt()), "v_max": float(speed.max()),
                   "com": (mass[:, None] * x).sum(0).div(mass.sum()).tolist(),
                   "ymin": float(x[:, 1].min()), "ymax": float(x[:, 1].max()),
                   "span": (x.amax(0) - x.amin(0)).tolist(),
                   "body_com": sim.body.double().mean(0).tolist(), "body_ymin": float(sim.body[:, 1].min())}
            rows.append(row)
    except Exception as error:  # a run that fails is a result: keep what it did
        failure = f"{type(error).__name__}: {error}"
    result = {"scene": scene_name, "ke": ke, "net": net, "K": K, "weights": str(NETS[net]), "steps": state.frame,
              "total_steps": steps, "status": "failed" if failure else "complete", "failure": failure,
              "seconds": round(time.monotonic() - started, 2)}
    recorder.save(out, faces=sim.orig_faces, body_faces=scene.body_faces, components=sim.orig_components, dt=dt,
                  save_stride=stride, result=result)
    np.savez(out / "frames.npz", **{k: np.array([r.get(k, np.nan) for r in rows]) for k in rows[0]} if rows else {})
    print(json.dumps(result), flush=True)


# ----------------------------------------------------------------------------------------------------------- batch
def run_dirs(root, scenes, kes, cells, runs):
    for scene in scenes:
        for ke in kes:
            for net, K in cells:
                for n in range(runs):
                    yield scene, ke, net, K, Path(root) / f"{scene}-ke{ke}" / f"{net}-K{K}" / str(n)


def batch(a):
    cells = [(net, K) for net in a.nets.split(",") for K in map(int, a.K.split(","))]
    todo = [job for job in run_dirs(a.root, a.scenes.split(","), a.ke.split(","), cells, a.runs)
            if not (job[-1] / "result.json").exists()]
    gpus = a.gpus.split(",")
    env = dict(os.environ, TRITON_CACHE_DIR=str(Path.home() / ".cache/triton"), OMP_NUM_THREADS="16",
               MKL_NUM_THREADS="16", OPENBLAS_NUM_THREADS="16")
    busy = {}  # gpu -> (process, job, log)
    print(f"{len(todo)} runs", flush=True)
    while todo or busy:
        for gpu in gpus:
            if gpu in busy and busy[gpu][0].poll() is not None:
                proc, job, log = busy.pop(gpu)
                log.close()
                print(f"done rc={proc.returncode} {job[-1]}", flush=True)
            if gpu not in busy and todo:
                job = todo.pop(0)
                scene, ke, net, K, out = job
                if out.exists():  # an interrupted run
                    subprocess.run(["rm", "-r", str(out)], check=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                log = open(str(out) + ".log", "w")
                proc = subprocess.Popen([sys.executable, __file__, "run", scene, ke, net, str(K), str(out)], cwd=ROOT,
                                        env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT)
                busy[gpu] = (proc, job, log)
        time.sleep(1.0)


# ---------------------------------------------------------------------------------------------------------- report
def load(out):
    result = json.loads((out / "result.json").read_text())
    f = dict(np.load(out / "frames.npz"))
    return result, f


def crossings_of(out, step=3):
    cache = out / "crossings.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from concurrent.futures import ProcessPoolExecutor
    from crossings import _frame, mesh_edges
    if np.load(out / "frames.npz")["smax"].max() > 10:  # torn: huge triangles make the pair search explode in RAM
        cache.write_text(json.dumps({"skipped": "torn (an edge beyond 10 rest lengths)"}))
        return json.loads(cache.read_text())
    d = np.load(out / "rollout.npz")
    faces, edges = d["faces"], mesh_edges(d["faces"])
    with ProcessPoolExecutor(4) as pool:
        counts = [len(e) for e, _, _ in pool.map(_frame, ((x, faces, edges) for x in d["positions"][::step]))]
    found = {"frames": len(counts), "with": int(np.count_nonzero(counts)), "worst": int(max(counts)),
             "end": int(counts[-1])}
    cache.write_text(json.dumps(found))
    return found


def window(f, lo, hi):
    return (f["t"] >= lo - 1e-9) & (f["t"] <= hi + 1e-9)


def energy_rises(f, scene, unit):
    """Largest rise of potential + kinetic energy between saved frames within the undriven phases, / unit, and
    how many frames rose by more than 1e-4 unit."""
    E, worst, count = f["ke"] + f["pe"], 0.0, 0
    for lo, hi in UNDRIVEN[scene]:
        d = np.diff(E[window(f, lo, hi)]) / unit
        if len(d):
            worst, count = max(worst, float(d.max())), count + int((d > 1e-4).sum())
    return worst, count


def swing_metrics(f):
    y, x, t = f["com"][:, 1], f["com"][:, 0], f["t"]
    start = 0.75
    low = y.min()
    lows = [i for i in range(3, len(y) - 3) if y[i] == y[i - 3:i + 4].min()]
    peaks = [i for i in range(3, len(y) - 3) if y[i] == y[i - 3:i + 4].max() and y[i] - low > 0.02]
    heights = [(y[i] - low) / (start - low) for i in peaks]
    length = f["ymax"] - f["ymin"]  # hanging extent; at the bottom of a swing the sheet hangs straight
    return {"t_bottom1": t[lows[0]] if lows else np.nan,
            "period": 2 * float(np.mean(np.diff(t[lows[:5]]))) if len(lows) > 2 else np.nan,
            "return1": heights[0] if heights else np.nan, "return3": heights[2] if len(heights) > 2 else np.nan,
            "x_amp_end": float(np.ptp(x[t > t[-1] - 1.2])),
            "hang_len": float(np.median(length[lows])) if lows else np.nan}


def sphere_metrics(f, out):
    """Drape: time to 90 % of the drop, last time off the 2.0 s height by > 1 mm; turn: mean angle [deg] the cloth
    (vertices > 5 cm off the axis) has turned about the y axis since 2.0 s, at 4.0 s (sphere stops) and 6.0 s."""
    y, t = f["com"][:, 1], f["t"]
    settle = window(f, 0, 2.0)
    y0, y2 = y[0], y[settle][-1]
    t90 = float(t[np.argmax(y <= y0 - 0.9 * (y0 - y2))])
    off = np.abs(y[settle] - y2) > 1e-3
    drape = {"t90": t90, "t_settle": float(t[settle][np.flatnonzero(off)[-1]]) if off.any() else 0.0,
             "y_end": float(y[-1] * 1e3)}
    cache = out / "turn.json"  # cached like crossings.json, so rollouts can be deleted once reported
    if cache.exists():
        return {**drape, **json.loads(cache.read_text())}
    d = np.load(out / "rollout.npz")
    x, times = d["positions"], d["times"]
    first = int(np.argmin(np.abs(times - 2.0)))
    phi = np.arctan2(x[first:, :, 2], x[first:, :, 0])
    turned = np.cumsum(np.remainder(np.diff(phi, axis=0) + np.pi, 2 * np.pi) - np.pi, axis=0)
    turned = (turned[:, np.linalg.norm(x[first, :, [0, 2]], axis=0) > 0.05]).mean(1)
    at = lambda s: float(np.degrees(turned[int(np.argmin(np.abs(times[first + 1:] - s)))]))
    turn = {"turn4": at(4.0), "turn6": at(6.0)}
    cache.write_text(json.dumps(turn))
    return {**drape, **turn}


def jump_offset(f):
    return f["com"][:, 1] - f["body_com"][:, 1]


def report(a):
    root = Path(a.root)
    ref_net, ref_K = a.ref.split(":")
    groups = {}
    for d in sorted(root.glob("*-ke*/*-K*/*")):
        if d.is_dir() and (d / "result.json").exists():
            scene_ke, cell = d.parent.parent.name, d.parent.name
            groups.setdefault(scene_ke, {}).setdefault(cell, []).append(d)
    lines = []
    for scene_ke, cells in groups.items():
        scene = scene_ke.split("-ke")[0]
        ref_cell = f"{ref_net}-K{ref_K}"
        refs = [load(d)[1] for d in cells.get(ref_cell, []) if load(d)[0]["status"] == "complete"]
        ref_off = np.mean([jump_offset(f) for f in refs], 0) if scene == "jump" and refs else None
        lines += [f"\n## {scene_ke} (reference {ref_cell}, {len(refs)} runs)\n"]
        table = []
        for cell in sorted(cells, key=lambda c: (c.split("-K")[0], int(c.split("-K")[1]))):
            per = []
            for d in cells[cell]:
                result, f = load(d)
                row = {"ok": result["status"] == "complete", "wall": result["seconds"]}
                if len(f.get("t", [])):
                    unit = float(f["gravity"][0]) if scene != "jump" else 1.0
                    rest = window(f, f["t"][-1] - 0.5, f["t"][-1])
                    row.update(s99=float(f["s99"].max()), smax=float(f["smax"].max()),
                               s99_end=float(f["s99"][rest].mean()), depth=float(f["depth"].max()),
                               v_rms_end=1e3 * float(np.sqrt((f["v_rms"][rest] ** 2).mean())),
                               v_max_end=1e3 * float(f["v_max"][rest].max()))
                    if UNDRIVEN[scene]:
                        row["E_rise"], row["E_rises"] = energy_rises(f, scene, abs(unit))
                    if row["ok"]:
                        row.update(swing_metrics(f) if scene == "swing" else
                                   sphere_metrics(f, d) if scene == "sphere" else {})
                        if scene == "jump" and ref_off is not None:
                            off = jump_offset(f)
                            row["lag_rms"] = 1e3 * float(np.sqrt(((off - ref_off) ** 2).mean()))
                            row["lag_max"] = 1e3 * float(np.abs(off - ref_off).max())
                            row["hem"] = 1e3 * float((f["ymin"] - f["body_ymin"]).min())
                        if not a.no_crossings:
                            c = crossings_of(d)
                            if "skipped" not in c:
                                row.update(cross_frames=c["with"] / c["frames"], cross_worst=c["worst"],
                                       cross_end=c["end"])
                per.append(row)
            table.append((cell, per))
        keys = [k for k in ["ok", "s99", "s99_end", "smax", "t_bottom1", "period", "return1", "return3", "x_amp_end",
                            "hang_len", "t90", "t_settle", "turn4", "turn6", "y_end", "lag_rms", "lag_max", "hem",
                            "v_rms_end", "v_max_end", "E_rise", "E_rises", "depth", "cross_frames", "cross_worst",
                            "cross_end", "wall"]
                if any(k in r for _, per in table for r in per)]
        lines.append("| cell | " + " | ".join(keys) + " |")
        lines.append("|---" * (len(keys) + 1) + "|")
        for cell, per in table:
            cells_text = []
            for k in keys:
                vals = np.array([r[k] for r in per if k in r and r[k] is not None], dtype=float)
                if k == "ok":
                    cells_text.append(f"{int(vals.sum())}/{len(per)}")
                elif not len(vals) or np.isnan(vals).all():
                    cells_text.append("-")
                else:
                    v = vals[~np.isnan(vals)]
                    fmt = lambda z: f"{z:.4g}"
                    cells_text.append(fmt(np.median(v)) + (f" ({fmt(v.min())}–{fmt(v.max())})" if len(v) > 1 else ""))
            lines.append(f"| {cell} | " + " | ".join(cells_text) + " |")
    text = "\n".join(lines)
    print(text)
    (root / "report.md").write_text(text + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7:])
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("batch", "report"))
    p.add_argument("--root", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--scenes", default="swing,sphere,jump")
    p.add_argument("--ke", default="30,100,300")
    p.add_argument("--nets", default="released,1m,cand")
    p.add_argument("--K", default="8,15")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--ref", default="cand:60")
    p.add_argument("--no-crossings", action="store_true")
    a = p.parse_args()
    batch(a) if a.mode == "batch" else report(a)
