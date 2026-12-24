"""Whole-body motion of a bare sheet at few iterations, against the same steps converged (implicit Euler in
float64, `model_dynamics.Reference`): what `solver.rigid_step` is for.

  rigid_bodies.py [--cases spin,tumble,tumble0,hinge,corner] [--mu 10,300] [--nets released,cand] [--K 8,15,30]
                  [--variants off,rigid] [--set section.key=value ...] [--ref DIR]

Cases (0.3 m sheet, 1 cm cells, tri_ka = 2 tri_ke = 2 mu, no contact): `spin` in its plane at 10 rad/s while it
travels, no gravity; `tumble` about an in-plane axis at 6 rad/s while it falls (`tumble0`: without gravity);
`hinge` pinned along its top edge and `corner` pinned at one corner, released from 60 / 20 degrees.
Per run: angular momentum about the centre of mass, end / start (free cases); energy, end - start, and the steps
where it rises (count, largest), in % of the start's kinetic energy (free) or of the fall to the lowest energy
(pinned); linear momentum error / mass at the end [mm/s] (free); rms distance to the converged trajectory after
1/3, 2/3 and all of the run [mm]. One run a cell: the pinned cases and the tumble at tri_ke 300 are chaotic
(distances beyond ~10 mm say only "another branch"); the reference does not converge for the pinned cases at
tri_ke 300 (no distances there).
The converged trajectories are cached in --ref (default out/model/rigid-step/ref): 1-15 min each on 4 threads.
"""
import argparse
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import model_dynamics as md  # noqa: E402

MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()).parent
NETS = {"released": MAIN / "checkpoints/2026-12-08.pt",
        "cand": MAIN / "outputs/train-coarse-stiff-1m-solver/weights_1000000.pt",
        "soft2": MAIN / "outputs/train-coarse-1m-solver/weights_1000000.pt"}
VARIANTS = {"off": (), "rigid": ("solver.rigid_step=true",)}
N, SIDE = md.N, md.SIDE
TRAVEL = np.array([0.5, 0.2, 0.3])


def build(name, mu):
    """(Case, steps)"""
    material = dict(mu=mu, lam=2 * mu)
    rest, faces = md.grid(N, N, SIDE, SIDE, origin=(-SIDE / 2, 0, -SIDE / 2))
    if name == "spin":
        v = TRAVEL + 10.0 * np.stack((rest[:, 2], 0 * rest[:, 0], -rest[:, 0]), 1)
        return md.Case(rest, faces, rest, v, gravity=md.TINY_G, **material), 300
    if name in ("tumble", "tumble0"):
        v = TRAVEL + 6.0 * np.stack((0 * rest[:, 0], -rest[:, 2], 0 * rest[:, 0]), 1)
        return md.Case(rest, faces, rest, v, gravity=md.G if name == "tumble" else md.TINY_G, **material), 300
    hang, _ = md.grid(N, N, SIDE, SIDE, origin=(0, 0, -SIDE / 2), eu=(0, -1, 0))
    pins = np.zeros(N * N, dtype=bool)
    pins[:N if name == "hinge" else 1] = True
    angle = {"hinge": 60.0, "corner": 20.0}[name]
    return md.Case(hang, faces, md._swung(hang, angle), np.zeros_like(hang), pins=pins, **material), 450


def reference(path, job):
    if path.exists():
        d = np.load(path)
        return d["xs"], d["vs"]
    try:
        xs, vs = job.result()
    except RuntimeError as error:
        print(f"  (no reference: {error})")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, xs=xs, vs=vs)
    return xs, vs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default="spin,tumble,tumble0,hinge,corner")
    p.add_argument("--mu", default="10,300")
    p.add_argument("--nets", default="released,cand")
    p.add_argument("--K", default="8,15,30")
    p.add_argument("--variants", default="off,rigid")
    p.add_argument("--set", action="append", default=[], help="override for every run, section.key=value")
    p.add_argument("--ref", type=Path, default=ROOT / "out/model/rigid-step/ref")
    a = p.parse_args()
    md.POOL = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
    os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    built = {f"{name}-mu{mu}": build(name, float(mu)) for name in a.cases.split(",") for mu in a.mu.split(",")}
    jobs = {label: None if (a.ref / f"{label}.npz").exists() else case.exact("euler", steps)
            for label, (case, steps) in built.items()}
    for label, (case, steps) in built.items():
        print(f"\n{label}: L end / start, energy end - start [%], rises (count, largest %), momentum error [mm/s], "
              f"distance to the converged run at 1/3, 2/3, end [mm]", flush=True)
        ref = reference(a.ref / f"{label}.npz", jobs[label])
        model = case.reference()
        mass = model.mass.numpy()
        free = case.pins is None
        rows = {} if ref is None else {"converged": ref}
        for net in a.nets.split(","):
            md.WEIGHTS = NETS[net]
            for K in map(int, a.K.split(",")):
                for name in a.variants.split(","):
                    rows[f"{net} K={K} {name}"] = case.engine(K, steps, overrides=(*VARIANTS[name], *a.set))
        scale = None
        for name, (xs, vs) in rows.items():
            energy = model.energy(xs, vs)
            if scale is None:
                scale = float(model.kinetic(vs[:1]).sum()) if free else float(energy[0] - energy.min())
            count, largest = md.energy_rises(energy, scale)
            cells = [f"dE {100 * (energy[-1] - energy[0]) / scale:9.2f}", f"rises {count:3d} {largest:8.4f}"]
            if free:
                arm, speed = xs - md.centre(mass, xs)[:, None], vs - md.centre(mass, vs)[:, None]
                spin = np.linalg.norm((mass[:, None] * np.cross(arm, speed)).sum(1), axis=1)
                fall = np.array([0.0, case.gravity * steps * md.DT, 0.0])
                cells = [f"L {spin[-1] / spin[0]:.4f}", *cells,
                         f"p {1e3 * np.linalg.norm(md.centre(mass, vs[-1]) - TRAVEL + fall):8.3f}"]
            if ref is not None:
                cells.append("apart " + " ".join(
                    f"{1e3 * np.sqrt(((xs[i] - ref[0][i]) ** 2).sum(1).mean()):7.2f}"
                    for i in (steps // 3, 2 * steps // 3, steps)))
            print(f"  {name:22s} " + "  ".join(cells), flush=True)
    md.POOL.shutdown()


if __name__ == "__main__":
    main()
