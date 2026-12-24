"""Step time per scene and phase alone on the GPU, with load-independent counts; A/B of two code trees or two
sets of overrides.

  step_time.py [--scenes sphere,crumple] [--runs 6] [--set solver.iterations=8 ...]    table for this tree
  step_time.py --a-root /tree/before --b-root /tree/after [--runs 6]                    A/B: code
  step_time.py --b-set solver.initialization=extrapolated                               A/B: overrides
  step_time.py --b-set weights=/abs/path/weights.pt         A/B: networks (default: the scene YAML's `weights`
                                                            and `with_weights`, else checkpoints/2026-12-08.pt)
  step_time.py --b-root .                                                               A vs A: the resolution
  step_time.py --report out.json                                                        print a --json file again

LOCK (our other GPU jobs take it too) is held per A/B pair (per run without B), released in between.
Before and after every run nvidia-smi lists the compute processes on the GPU; a run that saw another one is
reported and left out of the numbers.
A run is a process of its own (`--worker`): build the scene from the tree's own config, step it in chunks of
CHUNK steps (one 30 fps frame, synchronized), to the end of its last phase. A phase's ms/step = its chunks' time /
its steps; the first WARMUP steps (first step, graph capture) belong to no phase. Reported: median over runs and
± half the range over runs. A/B runs go A B, B A, A B, ... (cancels drift and order effects: with plain A B A B
an A vs A came out "differs" twice, by 1-2 %); ratio B/A per pair, mean of the log ratios with a 95 % t interval;
verdict "differs" if the interval excludes 1, else "no difference detectable at ±x %". Measured resolution (A vs
A, 8 pairs, whole runs): ±0.8-1.8 % by scene; phases ±1-3.5 %. Expect one false "differs" in ~20 phase lines.
Counts (means over runs; load-independent): iterations run, contact detections in the step graph per step (on
the walk to the start guess + in the iterations; DeformableBody: all its joint detections), candidate pairs
(vt + ee, mean of chunk ends), graph builds. Not counted: CUDA kernels; with conditional graph nodes neither
torch's profiler (sees none inside them) nor nsys --cuda-graph-trace=node (sees 8 of 15 iterations, not the
barrier's added kernels) gets them right.
Also reported per run: the largest edge stretch (length / rest length) at the end, and as ANOMALY every stretch of
whole seconds at more than SLOW x the run's median ms per step, with its detections and pairs (a torn garment on
breakdancing showed up as a 10x slower tail).
Not controlled: GPU clocks (not lockable without root; WARMUP takes them up) and host load (printed; crumple
measured 2 % slower at load ~48 than at ~33 on 120 threads; host-bound scenes: rigid coupling, DeformableBody).
"""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCK = "/tmp/claude-1000/s/925329728832/scratchpad/gpu1.lock"
CHUNK, WARMUP = 10, 30
SCENES = ["sphere", "crumple", "trampoline", "rigid-trampoline", "breakdancing"]
# Phases in simulated seconds (chunks inside [start, end]); a run stops at the end of its last phase, and `all`
# spans WARMUP to there. Chosen from each scene's timeline (detections and pairs per 0.2 s).
PHASES = {
    "sphere": {"landing": (0.1, 0.6), "turning": (2.2, 4.2), "rest": (4.6, 6.0)},
    "crumple": {"free": (0.1, 0.9), "squeeze": (1.0, 3.4), "rest": (4.6, 6.2)},
    "trampoline": {"impact": (0.1, 1.2), "rest": (2.4, 4.0)},
    "jelly": {"impact": (0.1, 1.2), "rest": (1.6, 2.8)},
    "rigid-trampoline": {"impact": (0.1, 1.2), "rest": (2.0, 4.0)},
    "breakdancing": {"dance": (0.1, 8.0), "late": (30.0, 37.4)},  # the garment was torn at ~32 s in 2 of 3 runs
    "ballet": {"run": (0.1, 12.8)},
    "rumba": {"run": (0.1, 4.8)},
    "kick": {"run": (0.1, 4.8)},
    "jump": {"run": (0.1, 9.6)},
    "two-layers": {"run": (0.1, 13.4)},
    "basketball": {"run": (0.1, 40.8)},
    "franka": {"run": (0.1, 33.7)},
}
SLOW = 3.0  # a second of the scene at more than SLOW x the run's median ms per step is reported as an anomaly


def phases_of(scene: str, dt: float, total_steps: int) -> dict:
    phases = PHASES.get(scene, {"run": (0.0, total_steps * dt)})
    end = min(max(b for _, b in phases.values()), total_steps * dt)
    return {"all": (WARMUP * dt, end), **phases} if len(phases) > 1 else {"all": (WARMUP * dt, end)}


def in_phase(row: dict, dt: float, phase: tuple) -> bool:
    return phase[0] - 1e-9 <= row["t"] - row["n"] * dt and row["t"] <= phase[1] + 1e-9


# ----------------------------------------------------------------------------------------------------- worker
def worker(root: Path, scene_name: str, overrides: list[str]):
    sys.path[0] = str(root)
    os.chdir(root)
    import torch
    import yaml
    from infer import Simulation, load_plan_and_scene

    weights = [o[len("weights="):] for o in overrides if o.startswith("weights=")]
    overrides = [o for o in overrides if not o.startswith("weights=")]
    path = root / f"examples/configs/{scene_name}.yaml"
    # the scene's own network and its settings, as infer.scene_network (inline: trees without it are timed too)
    own = yaml.safe_load(path.read_text())
    if not weights and "weights" in own:
        weights = [path.parent / own["weights"]]
        overrides = [f"{k}={v}" for k, v in (own.get("with_weights") or {}).items()] + overrides
    plan, config, scene = load_plan_and_scene(path, torch.device("cuda"), overrides)
    sim = Simulation(plan, config, scene, Path(weights[-1]) if weights else root / "checkpoints/2026-12-08.pt")
    dt = sim.dt
    total = plan.get("steps", int(math.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    end = round(phases_of(scene_name, dt, total)["all"][1] / dt)
    seen = {"graph": None, "sums": [0, 0, 0]}

    def counters():
        """[1 if the step graph is a new one, iterations, walk detections, iteration detections (since the last
        call; None where the tree has no counter), candidate pairs now]."""
        jb = sim.joint_body
        graph = (jb if jb is not None else sim.solver).iteration_graph
        if graph is None:  # eager path (solver.cuda_graph=false): the counters live in the step graphs
            return [0, None, None, None, None]
        s = graph.last_status
        if jb is not None:  # DeformableBody: no iteration counter; its joint counts every detection, per process
            sums = [None, jb.joint.detections, 0]
        else:  # SPENT, DETECTED, DETECTED + 1: since this graph was built (no detection counters before f072631)
            sums = [s[8], s[9], s[10]] if len(s) >= 11 else [s[8], None, None]
        new = graph is not seen["graph"]
        base = [0, 0, 0] if new and jb is None else seen["sums"]
        delta = [None if x is None else x - b for x, b in zip(sums, base)]
        seen["graph"], seen["sums"] = graph, sums
        return [int(new), *delta, s[4] + s[5]]

    rows, step = [], 0
    while step < end:
        n = min(CHUNK, end - step)
        torch.cuda.synchronize()
        start = time.perf_counter()
        sim.advance(n)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        step += n
        rows.append({"t": round(step * dt, 6), "n": n, "ms": ms, "c": counters()})
    finite = bool(torch.isfinite(sim.state.positions).all())
    stretch = float(sim.model.edge_ratios(sim.state.positions).max())
    print("RESULT " + json.dumps({"rows": rows, "dt": dt, "verts": len(sim.state.positions), "finite": finite,
                                  "stretch": stretch, "iterations": config.solver.iterations}), flush=True)


# ----------------------------------------------------------------------------------------------------- parent
def foreign(uuid: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return [l for l in out.splitlines() if l.startswith(uuid)]


def run(root: Path, scene: str, overrides: list[str], gpu: str, uuid: str) -> dict:
    before = foreign(uuid)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TRITON_CACHE_DIR=str(Path.home() / ".cache/triton"))
    proc = subprocess.run([sys.executable, __file__, "--worker", str(root), scene, *overrides], cwd=root, env=env,
                          capture_output=True, text=True)
    after = foreign(uuid)
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    if proc.returncode or line is None:
        raise RuntimeError(f"{scene} in {root} failed:\n{proc.stdout[-2000:]}{proc.stderr[-4000:]}")
    result = json.loads(line[7:])
    result["foreign"], result["load"] = before + after, os.getloadavg()[0]
    return result


def phase_values(result: dict, scene: str) -> dict:
    """{phase: (ms per step, counts dict)} of one run."""
    dt, rows = result["dt"], result["rows"]
    out = {}
    for name, phase in phases_of(scene, dt, round(rows[-1]["t"] / dt)).items():
        inside = [r for r in rows if in_phase(r, dt, phase)]
        steps = sum(r["n"] for r in inside)
        c = {"steps": steps, "builds": sum(r["c"][0] for r in inside)}
        for i, key in ((1, "iters"), (2, "det_walk"), (3, "det_iter"), (4, "pairs")):  # per step; pairs per chunk
            if inside[0]["c"][i] is not None:
                c[key] = sum(r["c"][i] for r in inside) / (len(inside) if key == "pairs" else steps)
        out[name] = (sum(r["ms"] for r in inside) / steps, c)
    return out


def anomalies(result: dict) -> list[str]:
    """Stretches of whole seconds of one run at more than SLOW x its median ms per step, with their counts."""
    dt = result["dt"]
    rows = [r for r in result["rows"] if r["t"] - r["n"] * dt >= WARMUP * dt - 1e-9]
    if not rows:
        return []
    per_step = sorted(r["ms"] / r["n"] for r in rows)
    median = per_step[len(per_step) // 2]
    seconds = {}
    for r in rows:
        seconds.setdefault(int(r["t"] - 1e-9), []).append(r)
    slow = [s for s, rs in sorted(seconds.items())
            if sum(r["ms"] for r in rs) / sum(r["n"] for r in rs) > SLOW * median]
    out = []
    while slow:
        end = 0
        while end + 1 < len(slow) and slow[end + 1] == slow[end] + 1:
            end += 1
        rs = [r for s in slow[:end + 1] for r in seconds[s]]
        steps = sum(r["n"] for r in rs)
        dets = [r["c"][2] + (r["c"][3] or 0) for r in rs if r["c"][2] is not None]
        out.append(f"{slow[0]}-{slow[end] + 1} s at {sum(r['ms'] for r in rs) / steps:.1f} ms per step "
                   f"({median:.2f} median)"
                   + (f", {sum(dets) / steps:.1f} detections per step" if dets else "")
                   + (f", pairs up to {max(r['c'][4] for r in rs):.3g}" if rs[0]["c"][4] is not None else ""))
        slow = slow[end + 1:]
    return out


def report(scene: str, runs: dict):
    first = runs["A"][0]
    clean = [i for i in range(len(runs["A"])) if not any(runs[k][i]["foreign"] for k in runs)]
    dirty = [p for k in runs for r in runs[k] for p in r["foreign"]]
    load = [r["load"] for rs in runs.values() for r in rs]
    print(f"\n{scene}: {first['verts']} vertices, K = {first['iterations']}, {len(clean)} clean runs, "
          f"host load {min(load):.0f}-{max(load):.0f}"
          + (f"; {len(runs['A']) - len(clean)} left out, other processes on the GPU: {sorted(set(dirty))}"
             if dirty else "")
          + ("" if all(r["finite"] for rs in runs.values() for r in rs) else "  NOT FINITE"), flush=True)
    if not clean:
        print("  no clean run: no numbers")
        return
    for k in runs:
        stretch = [r["stretch"] for r in runs[k] if "stretch" in r]
        if stretch:
            print(f"  {k} largest edge stretch at the end: {' '.join(f'{s:.2f}' for s in stretch)}")
        for i, r in enumerate(runs[k]):
            for line in anomalies(r):
                print(f"  {k} run {i + 1} ANOMALY: {line}")
    values = {k: [phase_values(runs[k][i], scene) for i in clean] for k in runs}
    for phase in values["A"][0]:
        line = f"  {phase:9s}"
        for k in runs:
            ms = sorted(v[phase][0] for v in values[k])
            med = ms[len(ms) // 2] if len(ms) % 2 else (ms[len(ms) // 2 - 1] + ms[len(ms) // 2]) / 2
            cs = [v[phase][1] for v in values[k]]
            counts = " ".join(f"{key} {sum(c[key] for c in cs) / len(cs):.3g}"
                              for key in ("iters", "det_walk", "det_iter", "pairs", "builds") if key in cs[0])
            line += f"  {k} {med:7.3f} ms ±{(ms[-1] - ms[0]) / med * 50:4.1f} % ({cs[0]['steps']} steps; {counts})"
        if "B" in runs and len(clean) > 1:
            logs = [math.log(vb[phase][0] / va[phase][0]) for va, vb in zip(values["A"], values["B"])]
            n = len(logs)
            mean = sum(logs) / n
            from scipy.stats import t
            half = float(t.ppf(0.975, n - 1)) * math.sqrt(sum((x - mean) ** 2 for x in logs) / (n - 1) / n)
            lo, hi = math.exp(mean - half), math.exp(mean + half)
            verdict = (f"differs: B/A {math.exp(mean):.3f} [{lo:.3f}, {hi:.3f}]" if lo > 1 or hi < 1 else
                       f"no difference detectable at ±{max(hi - 1, 1 - lo) * 100:.1f} % "
                       f"(B/A {math.exp(mean):.3f} [{lo:.3f}, {hi:.3f}])")
            line += f"\n  {'':9s}  {verdict}; pairs {' '.join(f'{math.exp(x):.3f}' for x in logs)}"
        print(line, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", default=",".join(SCENES))
    p.add_argument("--runs", type=int, default=6, help="runs per scene (A/B: pairs)")
    p.add_argument("--set", action="append", default=[], help="override for A (and B), section.key=value")
    p.add_argument("--a-root", type=Path, default=REPO)
    p.add_argument("--b-root", type=Path, help="A/B: the other code tree")
    p.add_argument("--b-set", action="append", default=[], help="A/B: overrides for B on top of --set")
    p.add_argument("--gpu", default="1")
    p.add_argument("--json", type=Path, help="write all runs here")
    p.add_argument("--report", type=Path, help="print the report of a --json file again (no runs, no lock)")
    p.add_argument("--worker", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        return worker(Path(a.worker[0]), a.worker[1], a.worker[2:])
    if a.report:
        for scene, entry in json.loads(a.report.read_text()).items():
            report(scene, entry["runs"])
        return

    versions = {"A": (a.a_root.resolve(), a.set)}
    if a.b_root is not None or a.b_set:
        versions["B"] = ((a.b_root or a.a_root).resolve(), a.set + a.b_set)
    uuid = subprocess.run(["nvidia-smi", "-i", a.gpu, "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()
    lock = open(LOCK, "w")
    print("; ".join(f"{k} = {r} {' '.join(s)}" for k, (r, s) in versions.items()), flush=True)
    log, waited = {}, 0.0
    for scene in a.scenes.split(","):
        runs = {k: [] for k in versions}
        for i in range(a.runs):  # A B, B A, A B, ...: each version runs first equally often
            start = time.perf_counter()
            fcntl.flock(lock, fcntl.LOCK_EX)  # per pair (or run), so that other jobs get the GPU in between
            waited += time.perf_counter() - start
            for k in (list(versions) if i % 2 == 0 else list(versions)[::-1]):
                root, sets = versions[k]
                runs[k].append(run(root, scene, sets, a.gpu, uuid))
            fcntl.flock(lock, fcntl.LOCK_UN)
        log[scene] = {"runs": runs}
        if a.json:
            a.json.write_text(json.dumps(log))
        report(scene, runs)
    print(f"\nwaited {waited:.0f} s for the GPU {a.gpu} lock")


if __name__ == "__main__":
    main()
