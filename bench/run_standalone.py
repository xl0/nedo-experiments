"""Run standalone NeDO example configs sequentially; summarise status and throughput.

Run with the root .venv python, CUDA_VISIBLE_DEVICES set.
Usage: run_standalone.py [--weights CKPT] [--out DIR] [--render] [names...]

Throughput is taken from metrics.jsonl (wall seconds at every check_stride), so it includes
infer.py's own metric/recording overhead. `contended` = fraction of 2 s samples during the run
in which another compute process was on the same GPU.
"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent  # our engine (vendored standalone)
ORDER = ["cup", "crumple", "can", "beam-mass-ratio", "beam-stiffness-ratio", "teapot-flat", "teapot-random", "twist", "sphere", "franka",
         "jump", "rumba", "ballet", "two-layers", "squishy-ball", "breakdancing", "basketball", "kick"]


def gpu_uuid():
    idx = os.environ["CUDA_VISIBLE_DEVICES"]
    return subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def sample(uuid, pid_tree, stop, hits, mem):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        rows = [l.split(", ") for l in out.splitlines() if l.startswith(uuid)]
        mine = [int(r[2]) for r in rows if int(r[1]) == pid_tree[0]]
        hits.append(any(int(r[1]) != pid_tree[0] for r in rows))
        if mine:
            mem.append(mine[0])
        stop.wait(2.0)


p = argparse.ArgumentParser()
p.add_argument("--weights", help="default: each scene's own (its YAML's `weights`, else the released network)")
p.add_argument("--out", default="outputs")
p.add_argument("--render", action="store_true")
p.add_argument("--extra", default="", help="extra infer.py args")
p.add_argument("--tag", default="", help="suffix of the output folder name, to keep variants apart")
p.add_argument("names", nargs="*", default=ORDER)
a = p.parse_args()
uuid = gpu_uuid()
env = dict(os.environ, TRITON_CACHE_DIR=str(Path.home() / ".cache/triton"))

for name in a.names:
    out = REPO / a.out / (name + a.tag)
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = REPO / "examples/configs" / f"{name}.yaml"
    plan = yaml.safe_load(cfg.read_text())
    base = yaml.safe_load((REPO / "config.yaml").read_text())
    dt = (plan.get("physics") or {}).get("dt", base["physics"]["dt"])
    iters = (plan.get("solver") or {}).get("iterations", base["solver"]["iterations"])
    log = open(out.parent / f"{name}{a.tag}.log", "w")
    t0 = time.monotonic()
    proc = subprocess.Popen([sys.executable, "infer.py", "--config", str(cfg),
                             *(["--weights", a.weights] if a.weights else []),
                             "--output", str(out), *a.extra.split()], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    stop, hits, mem = threading.Event(), [], []
    th = threading.Thread(target=sample, args=(uuid, [proc.pid], stop, hits, mem))
    th.start()
    rc = proc.wait()
    stop.set(); th.join()
    wall = time.monotonic() - t0
    row = {"case": name + a.tag, "rc": rc, "dt": round(dt, 5), "iters": iters, "wall_s": round(wall, 1),
           "contended": round(float(np.mean(hits)), 2) if hits else None, "gpu_mem_mb": max(mem) if mem else None}
    res = out / "result.json"
    if res.exists():
        r = json.loads(res.read_text())
        row.update(status=r["status"], steps=r["steps"], total=r["total_steps"], failure=(r["failure"] or "")[:160])
    met = out / "metrics.jsonl"
    if met.exists():
        m = [json.loads(l) for l in met.read_text().splitlines()]
        if len(m) > 3:
            st = np.array([x["step"] for x in m]); se = np.array([x["seconds"] for x in m])
            rate = np.diff(st) / np.diff(se)
            sps = float(np.median(rate[len(rate) // 10:]))   # skip warm-up
            row.update(steps_per_s=round(sps, 1), rt_factor=round(sps * dt, 3), eff_fps60=round(sps * dt * 60, 1),
                       ms_per_iter=round(1e3 / sps / iters, 4), sps_min=round(float(rate.min()), 1),
                       edge_max=round(max(x["edge_max"] for x in m), 2),
                       body_depth_mm=round(max(x.get("body_max_depth_mm", 0.0) for x in m), 2))
    try:
        d = np.load(out / "rollout.npz")
        row.update(verts=int(d["positions"].shape[1]), faces=int(len(d["faces"])), finite=bool(np.isfinite(d["positions"]).all()))
    except Exception as e:
        row["rollout"] = f"{type(e).__name__}"
    if a.render and rc == 0:
        rr = subprocess.run([sys.executable, "render.py", str(out)], cwd=REPO, env=env, capture_output=True, text=True)
        row["rendered"] = rr.returncode == 0
    print("RESULT " + json.dumps(row), flush=True)
