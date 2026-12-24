"""The example scenes on the plain solver: today's setting (released network, the scene's own K and start) against
the full stack (two-level network + extrapolated start + step-scale raise) at several K, and a K = 60 reference.

  stack_scenes.py run SCENE CELL OUT          one run, in this process (OUT/rollout.npz, frames.npz, result.json)
  stack_scenes.py batch --root DIR JOBS...    every missing run of JOBS (SCENE:CELL:RUNS), one at a time
  stack_scenes.py analyze --root DIR [--keep GLOB] [--only SCENE] [--loop]   crossings (bench/crossings.py; ~12
                                              saved frames, 6 above 8K vertices; colliders: first and last frame) and
                                              a 1500-vertex trajectory into summary.npz / crossings.json, then deletes
                                              rollout.npz
  stack_scenes.py report --root DIR           tables (report.md); dev = mean vertex distance to the ref cell's mean
  stack_scenes.py video --root DIR SCENE CELL... --out FILE   side by side, one camera, run 0 of each cell

Cells: `today` (released, scene YAML as is: written before the YAMLs named their own `weights`); `ref` (released,
K = 60); `NET[FLAGS]-K<K>` with NET soft (the soft-recipe two-level network), stiff (the stiff-recipe one) or
released, FLAGS empty = extrapolated start + raise 6 (the stack), `0` neither, `x` extrapolated only, `r` raise only;
then `+g` for `solver.rigid_step` (`soft0+g-K10`).
Runs go to ROOT/<scene>/<cell>/<n>/.
Per saved frame (frames.npz): kinetic energy, stretch (max, p99, edges beyond 2x), collider depth, and per
connected component of the deformable mesh (solver order, components sorted by first vertex) its centre of mass,
v_rms, lowest point; per connected component of the colliders their centre (MuJoCo bodies are colliders).
`EXTRA` seconds are stepped past a scene's end (the schedule holds its last pose), as the eval's can / cup checks do.
"""
import argparse
import json
import shutil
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
    "soft": MAIN / "outputs/train-coarse-1m-solver/weights_1000000.pt",  # network.coarse 4 (in the checkpoint)
    "stiff": MAIN / "outputs/train-coarse-stiff-1m-solver/weights_1000000.pt",
}
FLAGS = {"": ["solver.initialization=extrapolated", "solver.scale_raise=6"], "0": ["solver.initialization=adaptive"],
         "x": ["solver.initialization=extrapolated"], "r": ["solver.initialization=adaptive", "solver.scale_raise=6"]}
RIGID = {"": [], "g": ["solver.rigid_step=true"]}
EXTRA = {"can": 2.1, "cup": 2.0}
SUBSAMPLE = 1500  # vertices kept per frame in summary.npz


def cell_setup(cell):
    """(weights, overrides) of a cell."""
    if cell == "today":
        return NETS["released"], []
    if cell == "ref":
        return NETS["released"], ["solver.iterations=60"]
    head, K = cell.split("-K")
    head, _, rigid = head.partition("+")
    net = next(n for n in NETS if head.startswith(n))
    return NETS[net], [*FLAGS[head[len(net):]], *RIGID[rigid], f"solver.iterations={int(K)}"]


# ------------------------------------------------------------------------------------------------------------- run
def run(scene_name, cell, out):
    import torch
    import yaml
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from infer import RolloutRecorder, Simulation, compute_metrics, load_plan_and_scene
    from nedo.config import resolve_device

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    weights, overrides = cell_setup(cell)
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs" / f"{scene_name}.yaml", resolve_device(),
                                              overrides)
    (out / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    sim = Simulation(plan, config, scene, weights)
    model, state, dt, stride = sim.model, sim.state, sim.dt, plan["save_stride"]
    steps = int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)) + round(EXTRA.get(scene_name, 0) / dt)

    def components(edges, n):
        e = np.asarray(edges)
        labels = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                      directed=False)[1] if len(e) else np.zeros(n, int)
        first = {}
        for i, l in enumerate(labels):
            first.setdefault(l, i)
        order = {l: k for k, l in enumerate(sorted(first, key=first.get))}
        return torch.tensor([order[l] for l in labels], device=state.positions.device)

    n = len(state.positions)
    comp = components(model.edges.cpu().numpy(), n)
    body_faces = scene.body_faces.cpu().numpy()
    nb = len(sim.body)
    bcomp = components(np.concatenate([body_faces[:, [0, 1]], body_faces[:, [1, 2]]]), nb) if nb else None
    mass = model.vertex_mass.double()
    free = (~model.pinned).double()
    nc = int(comp.max()) + 1
    nbc = int(bcomp.max()) + 1 if nb else 0
    onehot = torch.zeros(nc, n, dtype=torch.float64, device=comp.device)
    onehot[comp, torch.arange(n, device=comp.device)] = 1.0
    cmass = onehot @ mass
    cfree = (onehot @ free).clamp_min(1)

    recorder = RolloutRecorder(1 + -(-steps // stride), state.positions.shape, sim.body.shape, inv_perm=sim.inv_perm,
                               skin=sim.skin)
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
            v2 = v.square().sum(1)
            b = sim.body.double()
            ymin = torch.full((nc,), float("inf"), dtype=torch.float64, device=x.device)
            ymin = ymin.scatter_reduce(0, comp, x[:, 1], "amin")
            rows.append({
                "t": state.frame * dt, "wall": time.monotonic() - started,
                "ke": 0.5 * float((mass * v2).sum()), "smax": float(ratio.max()), "s99": float(ratio.quantile(0.99)),
                "n2": int((ratio > 2).sum()), "depth": m.get("body_max_depth_mm", 0.0),
                "com": ((onehot @ (mass[:, None] * x)) / cmass[:, None]).cpu().numpy(),
                "vrms": ((onehot @ (free * v2)) / cfree).sqrt().cpu().numpy(),
                "cke": (0.5 * (onehot @ (mass * v2))).cpu().numpy(),
                "ymin": ymin.cpu().numpy(),
                "bcom": (torch.zeros(nbc, 3, dtype=torch.float64, device=b.device).index_add_(0, bcomp, b)
                         / torch.bincount(bcomp, minlength=nbc)[:, None]).cpu().numpy() if nb else np.zeros((0, 3)),
            })
    except Exception as error:  # a run that fails is a result: keep what it did
        failure = f"{type(error).__name__}: {error}"
    result = {"scene": scene_name, "cell": cell, "weights": str(weights), "overrides": overrides,
              "K": config.solver.iterations, "steps": state.frame, "total_steps": steps,
              "status": "failed" if failure else "complete", "failure": failure,
              "seconds": round(time.monotonic() - started, 2), "vram_gb": torch.cuda.max_memory_reserved() / 2**30}
    recorder.save(out, faces=sim.orig_faces, body_faces=scene.body_faces, components=sim.orig_components,
                  face_components=sim.face_components, dt=dt, save_stride=stride, result=result)
    if rows:
        np.savez(out / "frames.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(json.dumps(result), flush=True)


# ----------------------------------------------------------------------------------------------------------- batch
def batch(a):
    todo = []
    for job in a.jobs:
        scene, cell, runs = job.split(":")
        todo += [Path(a.root) / scene / cell / str(i) for i in range(int(runs))]
    todo = [d for d in todo if not (d / "result.json").exists()]
    print(f"{len(todo)} runs", flush=True)
    if a.count:
        return
    for d in todo:
        if d.exists():  # an interrupted run
            shutil.rmtree(d)
        d.parent.mkdir(parents=True, exist_ok=True)
        with open(str(d) + ".log", "w") as log:
            started = time.monotonic()
            rc = subprocess.run([sys.executable, __file__, "run", d.parent.parent.name, d.parent.name, str(d)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"done rc={rc} {time.monotonic() - started:.0f}s {d}", flush=True)


# --------------------------------------------------------------------------------------------------------- analyze
def analyze_one(d, keep, no_body=False):
    import crossings as cr
    d = Path(d)
    f = np.load(d / "frames.npz") if (d / "frames.npz").exists() else None
    roll = np.load(d / "rollout.npz")
    x = roll["positions"]
    idx = np.unique(np.linspace(0, x.shape[1] - 1, min(SUBSAMPLE, x.shape[1])).round().astype(int))
    np.savez(d / "summary.npz", times=roll["times"], sub=x[:, idx].astype(np.float32), sub_idx=idx,
             final=x[-1].astype(np.float32))
    found = {}
    if f is not None and f["smax"].max() > 10:  # torn: huge triangles make the pair search explode in RAM
        found["skipped"] = "torn (an edge beyond 10 rest lengths)"
    else:
        frames = len(x)
        big = x.shape[1] > 8000  # garments, squishy-ball's skin: ~7 s a frame on a loaded host
        step = max(1, frames // (6 if big else 12))  # frames looked at for self crossings (+ the last)
        body_stride = frames  # collider crossings: the first frame here, the last below (slow on garments)
        sl = slice(0, frames, step)
        with_body = len(roll["body_faces"]) and not no_body
        counts, body = cr.report(d, sl, 4, (body_stride // step * step if body_stride >= step else step)
                                 if with_body else 0)
        last, last_body = cr.report(d, slice(frames - 1, frames), 1, 1 if with_body else 0)
        looked = body[body >= 0]
        found = {"frames": len(counts), "with": int(np.count_nonzero(counts)), "worst": int(counts.max()),
                 "end": int(last[0]), "body_frames": len(looked), "body_with": int(np.count_nonzero(looked)),
                 "body_worst": int(looked.max()) if len(looked) else 0,
                 "body_end": int(last_body[0]) if len(last_body) and last_body[0] >= 0 else 0}
    (d / "crossings.json").write_text(json.dumps(found))
    if not keep:
        (d / "rollout.npz").unlink()


def analyze(a):
    import fnmatch
    while True:
        todo = [d.parent for d in sorted(Path(a.root).glob(f"{a.only}/*/*/result.json"))
                if not (d.parent / "crossings.json").exists() and (d.parent / "rollout.npz").exists()]
        for d in todo:
            name = f"{d.parent.parent.name}/{d.parent.name}/{d.name}"
            keep = any(fnmatch.fnmatch(name, k) for k in a.keep)
            try:
                analyze_one(d, keep, a.no_body)
                print(f"analyzed {name}{' (kept)' if keep else ''}", flush=True)
            except Exception as error:
                print(f"FAILED {name}: {type(error).__name__}: {error}", flush=True)
                (d / "crossings.json").write_text(json.dumps({"error": f"{type(error).__name__}: {error}"}))
        if not a.loop:
            return
        if (Path(a.root) / "STOP").exists():
            return
        time.sleep(30)


# ---------------------------------------------------------------------------------------------------------- report
def load(d):
    result = json.loads((d / "result.json").read_text())
    f = dict(np.load(d / "frames.npz")) if (d / "frames.npz").exists() else {}
    s = dict(np.load(d / "summary.npz")) if (d / "summary.npz").exists() else {}
    c = json.loads((d / "crossings.json").read_text()) if (d / "crossings.json").exists() else {}
    return result, f, s, c


def peaks(y, t, after=0.0, prominence=0.005):
    """Local maxima of y (after a fall from the start) more than `prominence` above the preceding minimum."""
    out, low = [], np.inf
    for i in range(1, len(y) - 1):
        low = min(low, y[i])
        if t[i] > after and y[i] >= y[i - 1] and y[i] > y[i + 1] and y[i] - low > prominence:
            out.append((float(t[i]), float(y[i])))
            low = np.inf
    return out


def run_row(scene, f, s, c, result, ref_sub):
    """Per-run numbers: what a viewer would notice."""
    row = {"ok": result["status"] == "complete", "wall": result["seconds"]}
    if len(f.get("t", [])) < 3:
        return row
    t = f["t"]
    end = t >= t[-1] - 0.5 - 1e-9
    main = int(np.argmax(f["cke"].max(0) if f["cke"].ndim == 2 else [0]))
    row.update(smax=float(f["smax"].max()), s99=float(f["s99"].max()), n2_end=int(f["n2"][-1]),
               n2_max=int(f["n2"].max()), depth=float(f["depth"].max()), ke_end=1e3 * float(f["ke"][end].mean()),
               v_end=1e3 * float(np.sqrt((f["vrms"][end] ** 2).mean(0)).max()))  # worst component, mm/s
    if c and "frames" in c:
        row.update(cross=c["with"] / c["frames"], cross_worst=c["worst"], cross_end=c["end"])
        if c["body_frames"]:
            row.update(body_cross=c["body_with"], body_cross_end=c["body_end"])
    com = f["com"]  # (frames, comps, 3)
    if ref_sub is not None and "sub" in s and s["sub"].shape == ref_sub.shape:
        dev = np.linalg.norm(s["sub"] - ref_sub, axis=2).mean(1)  # mean vertex distance to the reference mean
        row["dev"] = 1e3 * float(dev.mean())
        row["dev_end"] = 1e3 * float(dev[-1])
    # centre-of-mass speed per component over the last 0.5 s (rolling balls, the can, the cup)
    dtf = t[1] - t[0]
    vcom = np.linalg.norm(np.diff(com, axis=0), axis=2) / dtf  # (frames-1, comps)
    row["vcom_end"] = 1e3 * float(vcom[end[1:]].mean(0).max())
    if scene == "sphere" and "sub" in s:  # mean angle the cloth (> 5 cm off the axis) turned since 2 s, at 4 and 6 s
        x, times = s["sub"], s["times"]
        first = int(np.argmin(np.abs(times - 2.0)))
        phi = np.arctan2(x[first:, :, 2], x[first:, :, 0])
        turned = np.cumsum(np.remainder(np.diff(phi, axis=0) + np.pi, 2 * np.pi) - np.pi, axis=0)
        turned = turned[:, np.linalg.norm(x[first][:, [0, 2]], axis=1) > 0.05].mean(1)
        row["turn4"] = float(np.degrees(turned[int(np.argmin(np.abs(times[first + 1:] - 4.0)))]))
        row["turn6"] = float(np.degrees(turned[-1]))
    if scene in ("can", "cup", "crumple") and "final" in s:  # the plastic shape left: its height
        row["height_end"] = 1e3 * float(np.ptp(s["final"][:, 1]))
    if scene == "can":
        w = (t[1:] >= 5.3) & (t[1:] <= 6.3)
        row["can_speed"] = 1e3 * float(np.sqrt((vcom[w, 0] ** 2).mean()))
        row["can_travel"] = 1e3 * float(np.linalg.norm(com[-1, 0, [0, 2]] - com[np.argmax(t >= 3.2), 0, [0, 2]]))
    if scene in ("trampoline", "jelly", "squishy-ball", "rigid-trampoline", "teapot-flat", "teapot-random"):
        # rebound heights of each body: soft balls are deformable components (not the sheet), rigid ones colliders
        bodies = [com[:, k, 1] for k in range(com.shape[1])]
        if scene == "rigid-trampoline":
            bodies += [f["bcom"][:, k, 1] for k in range(1, f["bcom"].shape[1])]
        reb = []
        for y in bodies:
            p = peaks(y, t, prominence=0.01)
            if p:
                reb.append(p[0][1] - y.min())
        if len(reb) > 6:  # many small bodies (squishy-ball): their median
            reb = [float(np.median(reb))]
        row["rebound1"] = [round(1e3 * r, 1) for r in reb]
    if scene == "rigid-trampoline":  # highest a MuJoCo body gets after its lowest point, over its drop height [mm]
        b = f["bcom"][:, 1:, 1]
        row["rigid_excess"] = 1e3 * max(float(b[m:, k].max() - b[0, k]) for k, m in enumerate(b.argmin(0)))
    if scene in ("swing-stiff",):
        y = com[:, 0, 1]
        p = peaks(y, t, prominence=0.02)
        lows = [i for i in range(3, len(y) - 3) if y[i] == y[i - 3:i + 4].min()]
        row["period"] = 2 * float(np.mean(np.diff(t[lows[:5]]))) if len(lows) > 2 else np.nan
        row["return1"] = (p[0][1] - y.min()) / (y[0] - y.min()) if p else np.nan
        row["sway_end"] = 1e3 * float(np.ptp(com[t > t[-1] - 1.2, 0, 0]))
    return row


def report(a):
    root = Path(a.root)
    lines = []
    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        scene = scene_dir.name
        cells = {c.name: sorted(d for d in c.iterdir() if (d / "result.json").exists())
                 for c in sorted(scene_dir.iterdir()) if c.is_dir()}
        refs = [load(d) for d in cells.get("ref", [])]
        subs = [s["sub"] for r, f, s, c in refs if r["status"] == "complete" and "sub" in s]
        ref_sub = np.mean(subs, 0) if subs and all(x.shape == subs[0].shape for x in subs) else None
        table = []
        for cell, dirs in sorted(cells.items(), key=lambda kv: (kv[0] != "today", kv[0] != "ref", kv[0])):
            if cell == "ref" and ref_sub is not None and len(subs) > 1:  # each against the mean of the others
                per = [run_row(scene, f, s, c, r, (ref_sub * len(subs) - s["sub"]) / (len(subs) - 1)
                               if "sub" in s and r["status"] == "complete" else None)
                       for r, f, s, c in map(load, dirs)]
            else:
                per = [run_row(scene, f, s, c, r, ref_sub) for r, f, s, c in map(load, dirs)]
            table.append((cell, per))
        keys = [k for k in ["ok", "smax", "s99", "n2_max", "n2_end", "depth", "ke_end", "v_end", "vcom_end",
                            "can_speed", "can_travel", "height_end", "turn4", "turn6", "rebound1", "rigid_excess",
                            "period", "return1", "sway_end", "dev", "dev_end", "cross", "cross_worst", "cross_end",
                            "body_cross", "body_cross_end", "wall"]
                if any(k in r for _, per in table for r in per)]
        lines += [f"\n## {scene}\n", "| cell | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for cell, per in table:
            text = []
            for k in keys:
                vals = [r[k] for r in per if k in r and r[k] is not None]
                if k == "ok":
                    text.append(f"{sum(vals)}/{len(per)}")
                elif k == "rebound1":
                    text.append(" ".join("/".join(f"{x:.0f}" for x in v) for v in vals) or "-")
                else:
                    v = np.array(vals, dtype=float)
                    v = v[~np.isnan(v)]
                    fmt = lambda z: f"{z:.3g}"
                    text.append("-" if not len(v) else
                                fmt(np.median(v)) + (f" ({fmt(v.min())}–{fmt(v.max())})" if len(v) > 1 else ""))
            lines.append(f"| {cell} | " + " | ".join(text) + " |")
    text = "\n".join(lines)
    print(text)
    (root / "report.md").write_text(text + "\n")


# ----------------------------------------------------------------------------------------------------------- video
def video(a):
    import yaml
    import imageio_ffmpeg
    from render import _fit_view
    root = Path(a.root) / a.scene
    dirs = [root / cell / "0" for cell in a.cells]
    plans = [yaml.safe_load((d / "plan.yaml").read_text()) for d in dirs]
    render = dict(plans[0].get("render") or {})
    if "center" not in render:  # one camera for all panels: fitted to all of them
        datas = [np.load(d / "rollout.npz") for d in dirs]
        direction = np.array(render.get("direction", [0.0, 0.0, 3.0]), dtype=float)
        parts = [p for data in datas for p in (data["body_positions"], data["positions"]) if p.shape[1]]
        center, across, along = _fit_view(parts, direction)
        width, height = render.get("resolution", [1920 if across > 1.4 * along else 1080, 1080])
        render.update(center=center.tolist(), parallel_scale=0.54 * max(along, across * height / width),
                      resolution=[width, height])
    tmp = Path(a.root) / "video-tmp"
    tmp.mkdir(exist_ok=True)
    panels = []
    for d, plan, cell in zip(dirs, plans, a.cells):
        panel = tmp / f"{a.scene}-{cell}"
        if panel.exists():
            shutil.rmtree(panel)
        panel.mkdir()
        (panel / "rollout.npz").symlink_to(d / "rollout.npz")
        (panel / "plan.yaml").write_text(yaml.safe_dump({**plan, "render": render}, sort_keys=False))
        subprocess.run([sys.executable, str(ROOT / "render.py"), str(panel), "--output", str(panel / "v.mp4")],
                       check=True)
        panels.append(panel / "v.mp4")
    labels = a.labels.split(",") if a.labels else a.cells
    filters = ";".join(f"[{i}:v]drawtext=text='{label}':x=20:y=20:fontsize=40:fontcolor=black[v{i}]"
                       for i, label in enumerate(labels))
    stack = "".join(f"[v{i}]" for i in range(len(panels))) + f"hstack=inputs={len(panels)}[out]"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    for p in panels:
        cmd += ["-i", str(p)]
    cmd += ["-filter_complex", f"{filters};{stack}", "-map", "[out]", "-c:v", "libx264", "-crf", "20",
            "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True)
    print(f"saved {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--root", required=True)
    b.add_argument("--count", action="store_true", help="only print how many runs are missing")
    b.add_argument("jobs", nargs="+")
    n = sub.add_parser("analyze")
    n.add_argument("--root", required=True)
    n.add_argument("--keep", action="append", default=[], help="glob of scene/cell/run whose rollout stays")
    n.add_argument("--loop", action="store_true", help="keep looking until ROOT/STOP exists")
    n.add_argument("--only", default="*", help="glob of the scenes to look at")
    n.add_argument("--no-body", action="store_true", help="no collider crossings (minutes a run on sphere)")
    r = sub.add_parser("report")
    r.add_argument("--root", required=True)
    v = sub.add_parser("video")
    v.add_argument("--root", required=True)
    v.add_argument("scene")
    v.add_argument("cells", nargs="+")
    v.add_argument("--labels")
    v.add_argument("--out", required=True)
    a = p.parse_args()
    {"batch": batch, "analyze": analyze, "report": report, "video": video}[a.mode](a)
