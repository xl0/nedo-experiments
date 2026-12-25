# NeDO engine — state of the code

Goal: physically plausible, real-time (3080-class) deformable simulation built on NeDO
(Neural Deformable Optimizer, https://zhoujingyu.com/nedo/). Rigid bodies come from MuJoCo, coupled through contact; not NeDO-rigid.

The repo root is a vendored copy of the upstream standalone (github.com/zhojyu/nedo @ 7fdfb8c, Apache-2.0);
the first commit is pristine upstream, so `git diff 864cf92` = our changes.
Reports named `out/...` are not in git: they live in the main checkout's `out/`.

## Layout

- `nedo/` — the engine. `solver/` (`solver.py` `Solver`, eager; `graph.py` `IterationGraph`, the captured step;
  `rigid_step.py` `RigidStep`, the bodies' rigid-motion step; `deformable_body.py`, `joint_body.py`:
  co-simulated body solvers), `nn/` (`network.py` PyTorch network incl.
  `CoarseLevel`; `fused.py` FP16 Triton inference), `collision/` (`dat.py`; `body.py` collider queries + barrier;
  `joint.py` co-sim detector), `energy/`, `train/` (`batch.py` training step, `pool.py`, `runner.py`), `rigid.py`
  (MuJoCo), `warp_utils.py` (capture streams, `no_gc`).
- `infer.py` — scene YAML → `outputs/<name>/rollout.npz`; `--set section.key=value` overrides; refuses to overwrite
  an output dir. Its `Simulation` (build + `advance(steps)`) is shared with the viewer. `render.py` → mp4.
- `train.py` / `nedo/train` — upstream's cloth-only training plus our options. Data in `ext/datasets/`
  (`prepare_data.py`). Recipes: the `train*.yaml` at the root ("Training: recipes and options").
- `checkpoints/2026-12-08.pt` — released network, still the default; `2026-12-05.pt` the older release.
  Our networks: the main checkout's `outputs/<run>/weights_1000000.pt`. A scene YAML may name its own network:
  top-level `weights:` (relative to the YAML) and `with_weights:` (`section.key: value` applied before `--set`, only
  when that network runs; `infer.scene_network`, view, step_time). Anything passing a network (`--weights`, eval,
  tests, bench) gets the YAML's plain sections. can, cup, crumple, jelly, trampoline, swing-stiff, twist and both
  beams name `checkpoints/2026-12-23-coarse.pt` (ours: the two-level network, soft recipe, trained on the solver we
  run; `train_coarse_1m_solver.yaml`, 1M steps) with the stack's settings. The architecture (`network.coarse`)
  comes with the checkpoint.
- `view.py` — interactive viewer. `examples/scenes.py`, `examples/configs/*.yaml` — 22 scenes; ours: `cup`,
  `crumple`, `can` (plasticity), `jelly`, `trampoline` (cloth + tets), `rigid-trampoline` (+ MuJoCo), `swing-stiff`
  (tri_ke 100 sheet swinging from two corners; for the candidate network, "Stiffer fabric in scenes").
- `tests/test_*.py` — 17 plain-python files (no pytest installed; pytest-compatible); `tests/run.py` runs them, a
  process per file, timed. `test_integrator` / `test_crossings` import `bench/model_dynamics.py` / `bench/crossings.py`.
- `bench/` — `step_time.py` (timing, "Measurements"); `eval_network.py`, `eval_states.py` (score, "Network
  evaluation"); `residual_anatomy.py` ("What limits convergence"); `dat_audit.py` (how often DAT cuts); `crossings.py ROLLOUT_DIR... [--body N]` (edges
  through triangles per frame, "Self-contact"); `model_dynamics.py` (`INTEGRATOR=bdf2`, `KS=15,30,60`),
  `model_solids_contact.py`, `model_cloth_statics.py`, `solver_defects.py`, `stiffness_limits.py`, `bending_resolution.py` (physics vs theory,
  reports in `out/model/`); `run_standalone.py` (whole runs + renders, not for timing), `shape_report.py`,
  `mixed_report.py`; `stiff_scenes.py` (scenes at tri_ke 30–300 × networks × K against a converged reference);
  `stack_scenes.py` (every plain-solver scene: today's setting vs the stack vs K = 60; side-by-side videos);
  `rigid_bodies.py` (a bare sheet spinning, tumbling, hinged: few iterations against the converged steps);
  `bench_newton.py`, `newton_sphere_layers.py` (newton-neural comparison only).
- `.venv/` (gitignored) — built by `./setup_env.sh` from `requirements.lock` (torch 2.14.1+cu126, warp 1.18.0,
  triton 3.8.0, viser 1.1.1, mujoco-core 4.2.0, …) on a uv-managed CPython 3.14.8 in `.python/` (Triton needs the
  interpreter's own headers). `environment.yml` is upstream's looser list; the lock is what counts.
- `ext/` (gitignored): `nedo-standalone/` (pristine upstream), `newton-neural/`, `nedo-examples/` (assets),
  `dl/nedo.pdf|txt` (paper), `eval_states_v3/`, `eval_bank/`, `datasets/`. `out/`, `outputs/` gitignored.

## Running

```
export CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR=$HOME/.cache/triton   # GPU 1 is ours (0 trains); ~/.triton is read-only
PY=.venv/bin/python
$PY bench/run_standalone.py --render crumple        # or: $PY infer.py --config ... [--weights CKPT] --output ...
$PY tests/run.py                                     # every test file, timed; or: tests/run.py friction rigid
$PY bench/step_time.py --b-root ../other-worktree    # step time A/B; takes the GPU 1 lock itself
$PY bench/eval_network.py --weights CKPT --out DIR   # network / engine score
$PY view.py --config examples/configs/crumple.yaml --probe 0.04   # then open http://<host>:8080
```
Test suite ~2.5 min alone on the GPU; run it whole. Timings only count alone on the GPU (`step_time.py` checks).

## How the solver works

Per step: start guess → walk to it through DAT with re-detections → K fixed iterations of {energy gradient → GNN
(1 mean-aggregation block, width 96, 113,574 params, FP16 fused Triton) → `exp(log_scale)·direction` → collider
barrier hold → DAT truncation} → `v = (x_new − x)/dt`. No line search, no Hessian. The net sees only gradients and
its own last update, so new energies work zero-shot. Contact = cubic penalty + smoothed Coulomb friction (with a
static regime, "Coming to rest"); against colliders also a barrier. DAT = penetration-free truncation of each move
to a ball (0.425 `query_radius`) around the last detection. The network sets its own step scale; where it asks for
all it can raise in an iteration, the raise is what a secant along the last move measures ("Step scale after rest").

**Step logic lives in three places**: eager (`Solver.step` / `prepare` / `iterate`), the captured graph
(`IterationGraph`: one CUDA graph per step, GPU-resident across steps; anything per step must be a captured kernel,
host code does not run there), and the co-sim solvers (`DeformableBody`, `JointBody`). Most of our features are
plain `Solver` (eager + graph) only; see "Known open defects" for what the co-sim solvers lack.
With `solver.rigid_step` (opt-in) every body's rigid motion is solved in closed form before the network's move
("Rigid-motion step").

**CUDA graph rules** (each learned from a crash):
- Destroying a graph frees the cuBLAS workspaces of its capture stream, which other graphs captured on that stream
  replay with (Xid 31). `torch.cuda.Stream()` is never ours alone (32 pool streams, round robin). So inference step
  graphs capture on a stream no other live graph holds (`warp_utils.owned_stream`); training graph families each on
  a never-destroyed stream (`exclusive_stream`). The fused network uses no cuBLAS; the PyTorch path does.
  `tests/test_graph_streams.py`, `test_train_bounds.py`.
- Every capture runs with automatic GC off (`warp_utils.no_gc`): a collection inside a capture that frees a dropped
  graph destroys it and fails the capture.
- A captured graph bakes values set before capture (e.g. `Energy.inertia_dt`): parameter changes need a rebuild.

**Not reproducible**: identical runs differ after the first step (sphere 1 µm, trampoline 9, rigid-trampoline 18)
and drift apart by cm within 300 steps. Every comparison needs several runs per side.

**Start guesses** (`solver.initialization`, `Solver.predict`): `inertial` x̂ = x + dt v (upstream training);
`adaptive` (default) x̂ plus the last step's vertical acceleration clamped to [0, g dt²]; `extrapolated` (opt-in,
below). The chosen guess is held outside the collider planes, then walked to (≤ 8 rounds, detections made ahead
towards the guess, `DAT.walk_reference`; `DeformableBody` detects at the vertices; `JointBody` projects once).

**Time integrator** (`physics.integrator`): `euler` (default) minimises |x − x̂|²_M / (2 dt²) + U(x). `bdf2` (ours,
plain solver only; co-sim and training raise): dt² → β dt², β = 4/9, x̂ = 4/3 x − 1/3 x_prev + dt (8/9 v − 2/9
v_prev), v = (3 x_new − 4 x + x_prev) / (2 dt); drag implicit (`Solver.bdf2_drag`); the first step is Euler, eager,
so the graph is captured only for BDF2 steps. Results under "Is the model physical".

Colliders are kinematic triangle meshes (`body_at(t)`; MuJoCo bodies are fed the same way). Cloth–body contact is
penalty against per-step frozen planes, one per connected collider component, plus the barrier.
Which side of a closed collider a vertex is on = the crossing parity of a ray, and "inside" only if the majority
of `PARITY_RAYS` = 3 rays says so (`collision/body.py`). Upstream cast one: a ray through the edge two triangles
share is counted by both (Warp), so in a slab ~50 nm thick per collider edge a vertex was "inside" (a vertex
24 cm under `crumple`'s lid: plane upside down, pulled 4 cm in a step by barrier and penalty, stretch 2–9; with
the cached query the wrong sign stays while the vertex moves less than its distance). Eager path (no sign
cache): 3 of 4 `crumple` runs with the rigid step (it slides bodies slowly through the slabs); graph path: none
in 32 runs. An "outside" is not checked (three rays for every vertex: `jump` + 21 % per step).
`test_collider_barrier`.

## Collider barrier (ours)

A vertex's contact plane against a collider component (closest point at the end-of-step pose, frozen for the step)
is a hard one-sided constraint: no free vertex ends a step closer than `BARRIER_GAP` = 0.1 contact radii. The
penalty layer in front is unchanged, so resting cloth never meets it. Plain solver; kernels in `collision/body.py`.
- `Solver.hold_outside`: start guess and every network proposal moved out to the gap, before DAT (DAT only
  shortens moves and the half-space is convex, so both guarantees hold).
- `swept_plane`: once a thin collider has moved more than half its thickness into a vertex, the nearest surface is
  the wrong side; then the plane is the first face on the vertex's way whose own motion passed over it.
- `Solver.release_held`: the gradient's part into the plane at held vertices is taken out before the network
  (else held loads own its gradient normalisation and the rest goes unsolved) and kept in `Energy.barrier_load`,
  which counts, one iteration late, in `body_wrench` and friction (`_barrier_friction`). The eval scores the
  gradient after it.
- `Solver.mark_exempt` (per step): pins and both ends of any cloth edge a collider got through (ends' planes > 120°
  apart and each behind the other's) or stretched beyond `BARRIER_YIELD` = 2 rest lengths are let go. Needed
  because it is per vertex: a feature thinner than the cells gets between vertices and cloth held on both sides
  stays caught. Solids are never exempt.
- **Edges and corners: `solver.barrier_pairs`**, off by default (it changes the physics wherever cloth lies on a
  sharp collider edge, and the evaluation's states and baselines are built without it); on in `ballet` and
  `rigid-trampoline`. With it (`Solver.hold_start`, once per step → `PairPlanes`, ≤ `PAIR_SLOTS` = 8
  per vertex) the first release rule above is off: `edge_planes` lists, per vertex, the pairs within
  reach (`PAIR_REACH` = 1 contact radius beyond the gap) that start the step apart: cloth edge × sharp convex
  collider edge (faces > 20° apart), cloth face × pointed convex collider corner (> 15°), and the vertex itself at
  a sharp edge ("rim"). `collider_frames` (per step) marks which collider edges / corners count; the search runs
  in a second BVH of only the faces that have any (`BodyContactQuery.features`; ballet 6344 of 13776 faces).
  - `hold_outside_planes` lays each pair's plane **anew at every hold**, from the proposal: for an edge pair the
    plane of largest clearance among the collider edge's two face planes and the plane through the collider edge
    parallel to the cloth edge (if within the edge's cone); for a corner pair the plane through the corner parallel
    to the face. Both ends / all three vertices go to the gap. One plane frozen per step locked the pivot (cloth
    could not turn around a rim) and was dropped.
  - `rim_planes` (in the gradient kernels) re-lays a rim vertex's component plane as the face plane it is farther
    in front of. Without it the per-step tilted planes at a thin plate's upper rim fought the pairs at the lower
    rim: reported wrench half the true force, a 0.2 kg plate rebounding 25–45 % higher than dropped.
  - Pair loads: out of the gradient with the vertex loads (`release_held` → `pairs.load`), in the wrench and in
    friction (`_pair_friction`: rate friction, no stick).
  - A pair that starts cut (segment–triangle test) is listed too and pushed back: recovery, a step late.
  - A pair moves a vertex only as far as the planes of the *other* components that face it leave room. Cloth
    pressed between two parts (finger and table, two pads) cannot satisfy both; pushed into the other part's gap
    and back out, it went sideways by the pair's tilt at every hold (`franka`: 7 mm in a step).
  - The stretch release stays with pairs: a hand moving 10 mm/step is followed by the vertices it pushes but, at
    K = 5, not by the cloth around them; held regardless, 4–13 thousand of ballet's edges were beyond 2× at once
    in 8 of 8 runs.

Off in training unless `train.barrier`; off under `JointBody` / `DeformableBody` (joint DAT is the barrier there).
Guaranteed: a vertex of a solid, or of cloth not let go, against the plane it started the step in front of — any
speed, any K, static / animated / MuJoCo colliders. Edge and corner pairs (`solver.barrier_pairs`) are **not a
proof**: the planes move between holds and DAT shortens the held move afterwards, so a pair can end a step
short; and a pair is only listed within reach of the start guess (cloth the solve moves farther past a thin part
in one step is cut for that step, then put back). Rod, blade and cube corner below: nothing cut in any frame at
K = 8 and 15, to 2 m/s.
**Not covered**: cloth let go (stretched > 2×: it goes through, as before; ballet and the 1 kg plate still show
cuts for moments); edges blunter than 20° and corners blunter than 15° (an edge sinks ≤ 0.09 of its length into
them); more than 8 pairs per vertex; concave parts of one connected mesh (one plane per component: floor and wall
as two meshes are exact); open meshes (inside by ray parity); vertices that start inside; co-sim solvers.
Measured (`tests/test_collider_barrier.py`): stiff ball, sheet at 10 m/s on a 5 mm plate, plate rising through a
sheet: through → held at 0.2 mm, K = 8–30; an 8 kg cube rests with reaction = weight to 0.01 %. Dancers' worst
depth below the body: jump 2–26 → 0.7–2.8 mm, ballet 5.6–7.9 → 2.2–4.7, two-layers 6.7–7.3 → 1.3–5.1. Cost of
the vertex barrier: sphere +3.1 %, crumple +7.4 %, trampoline +2.6 %, rigid-trampoline +3.2 % (a9aaa29 vs b0d1e63).
`solver.barrier_pairs` off → on (cuts = cloth edges through collider triangles + collider edges through cloth
triangles):
- 4 mm rod / 5 mm blade between two rows of a 1 cm sheet, to 2 m/s, K = 8 and 15: the sheet passed through (82
  edges cut on the way) → hangs on the rod / is lifted by the blade, 0 cuts.
- Cube corner under the middle of a cell: 30–40 edges + 16–21 collider edges through at the end → 0.
- 5 mm MuJoCo plate dropped flat from 0.45 m on a pinned sheet: 0.2 kg caught with 144–236 cuts → none in any
  frame (12 runs of 12); 1 kg went through → mostly caught (lowest 8 cm above ground), 13–52 cuts around the
  lowest point in every run (sheet at 2.1–3.1×, let go), a vertex above the plate's bottom face in 10 of 150
  runs and the plate through the sheet in 3. Rebounds decay (first: 0.2 kg 0.34–0.42 m, 1 kg 0.34–0.447; off
  0.444–0.450 at 0.2 kg). **Without friction** 0.41–0.47: up to 9 % more energy than the drop gives (off
  0.443–0.445): the planes laid per hold do some work. Open. The test asserts the 0.2 kg plate only (0 cuts).
- **On: `rigid-trampoline`** (4 runs each): ends with 27–42 cuts by the box in every run → 0 in every run; peak
  stretch 2.5–2.8 → 1.8–2.3.
- **On: `ballet`** (8 and 16 runs): ends caught (edges beyond 2× or cuts in the last frame) 6 of 8 → 3 of 16;
  torn at some time (an edge beyond 10×) 6 of 8 → 5 of 16; most edges beyond 2× at once 195–629 → 30–393; peak
  stretch 8.8–30.8 → 5.1–28.5. Cuts for moments remain (worst frame 297 → 170): cloth let go passes the hands as
  before. (Rims listed only within the contact radius, tried for `franka`'s slots: ballet 9 of 16 torn, two runs
  with 5 thousand edges stretched at once.)
- Off, no clear gain: `two-layers` (8 runs each: torn 1 → 0, peak 4.1–6.4 both, worst frame 20–82 → 21–68 cuts);
  `jump` (edges beyond 2× at once 11–32 → 22–88; its rare burst of thousands for 0.1 s, when the body moves
  14 mm/step with no barrier load, is in both: 1 run of 20 and 1 of 8). `breakdancing` and the other co-sim
  scenes have no barrier.
- **Off, worse: `franka`** (cloth in a gripper of overlapping boxes, pressed on a table; 6 and 8 runs): peak
  stretch 2.1–2.7 → 2.6–10.7, stretch at the end 1.26 → 1.3–3.8. Two causes found in traces. Cloth pressed
  between two parts walks sideways under a pair: fixed (the limit above). Beside the gripper the rims of every
  box take all 8 slots, 2–3 per box, so real pairs are dropped and a box's corner is seen through one of its
  three edges: with rims listed only within the contact radius most runs came to 2.3–3.7 (one 9.7), but ballet
  got worse (above), so that is not in; rims need slots of their own. Ruled out: pair friction (without it
  peaks 6–16), edges inside another box (leaving them out changed nothing). Putting cut pairs back is part of
  it (without: 2.4–4.8, but the 1 kg plate's cuts double).
- `PAIR_REACH` is a trade, see its comment: one edge length instead of one radius never cut the 0.2 kg plate but
  hooked more cloth (ballet 4 of 8 caught, franka 4 of 6 ending stretched).
- On, the physics changes where cloth lies on sharp collider edges (rim planes, pair friction): the eval's saved
  answers for `jump` and `franka` no longer solve their steps (residual 0.02 → 0.1–0.5, franka manipulated 0.05 →
  2.5 vertex weights). Off, all 73 saved answers solve their steps as before (residuals equal to 4 digits) and the
  evaluation is within the baselines' noise.
- Cost when on, per step: 3 more kernel launches (`collider_frames`, `edge_planes`, a second hold of the start
  guess) and the BVH refit of the feature faces; per iteration no launch (more work in `hold_outside_planes`,
  `release_held` and the gradient for the vertices with pairs: ballet 7 %, 0.2 pairs per vertex). Step time
  alone on a GPU: not measured.

## Self-contact between near neighbours (`solver.filter_rings`, `rest_exclusion_radius`)

Cloth–cloth contact and DAT see only the pairs detection lists: `filter_rings: 1` (base config) leaves out pairs
sharing a vertex, `2` (upstream; training, `kick`, `squishy-ball`) also pairs one ring apart. **DAT's guarantee
holds for listed pairs only.** The filter merges stitched vertices, so a seam's two sides are never detected.
`bench/crossings.py` counts rings and parts through stitches (a seam's own overlap, ≤ 3 mm in rumba, 8 in kick, is
left out) and with `--body N` collider crossings.
- Survey, every scene to its end, 3 runs, configs before the switch: one ring apart in nearly every frame on
  rings 2 — breakdancing ≤ 565 per frame, basketball ≤ 322, kick ≤ 1144 (mostly through seams), twist 83–85 % of
  frames ≤ 616, 10–19 mm deep; squishy-ball ≤ 66 in 2 frames at impact; crumple ≤ 2 in one run. Nothing further
  apart, between parts or in a first frame, but in teapot-random (DAT off: its scrambled start untangles in
  0.1 s). Elsewhere no crossing has all five of its pairs detectable: no DAT hole, nothing missing from detection.
  rumba's / kick's "between components" were the old tool counting a seam's two sides and panels sewn to
  themselves (it also called pairs > 6 rings apart "between": dijkstra's limit).
- Collider crossings (per-vertex contact limits, "Collider barrier"): ballet 67–100 % of the frames looked at
  (≤ 208), franka 33 %, two-layers ≤ 8 %, rigid-trampoline every frame (the 12-triangle box's corners, ≤ 4 mm).
- Base on 1 (breakdancing, basketball, twist, can, crumple, cup, trampoline, jelly, rigid-trampoline; 3 runs each,
  can 7): no crossings left, all complete, largest stretch lower (breakdancing 3.2 vs 3.5–4.0, basketball 2.0–2.1
  vs 2.3) or in the spread (twist 2.88–2.94 vs 2.81–2.87), end speeds in the spread. Pairs rings 1 adds within
  the contact radius at rest and in the first frame: none in the grid and tet scenes. Step time, rings 1 / rings 2
  (`out/eval/timing-report.md`): sphere 1.01, trampoline 1.01, jelly 1.015, crumple 1.04, ballet 1.04,
  two-layers 1.08, breakdancing 1.10, basketball 1.14.
- `kick` stays on 2: on 1 a few seam edges stretch to 6× and stay at 3.1–3.8 (2: peak 3.6, end 1.8); presumably
  contact one ring across a seam against the stitches.
- `rest_exclusion_radius` drops every pair close at rest, at any mesh distance: holes where a garment's rest
  has parts close (breakdancing crossed 2+ rings apart, ≤ 12 mm; kick 26–33K per run); under co-sim it would also
  drop cloth–body pairs. Only for slivers, after looking: `ballet` 0.002 (crossings gone in 12 of 17 runs).
- Training stays on 2 (`train.yaml`; every network but the `*_r1` recipes). The eval state set is frozen on 2
  (but jump, franka); `--set solver.filter_rings=1` scores on 1 ("Network evaluation", rings-1 answers).

## Cloth + tets in one scene (ours)

One mesh, one solve, one contact set: `TetModelBuilder(..., cloth_faces=, groups=)` builds a `Model` whose `faces`
are the cloth triangles followed by the tets' boundary triangles (zero rest area). Cloth–tet contact is ordinary
self-contact, two-way by construction. `Energy.cloth_faces` replaces upstream's "tets ⇒ no cloth elasticity".
- Optimizer groups (`Model.groups`): per-vertex body id, contiguous runs, no edges across. `FusedOptimizer` gives
  each its own gradient normalisation, pool and step scale (`history.log_scale` `(1, groups, 3)`) in the same four
  launches (one group = bitwise upstream). Needed: with one normalisation a ball hitting the ground wrecks the
  solve of a sheet it does not touch (14 cm). Groups need the fused network (width 96, depth 1, coarse or not).
- Vertex order: `reorder_scene` sorts by (group, Morton); pinned scenes are not reordered (emit groups contiguously).
- Scene YAML: `material` = cloth, `tet_material` = tets (tet-only scenes: `material` = tets). Friction from `material`.
- `_soft_ball`: geodesic surface, BCC interior, Delaunay, ODT, sliver-free (min dihedral 21°), deterministic.
  Resting height depends on orientation (~0.1 mm): a ball set down off a minimum rolls.
- Not covered: mixed scenes under co-sim solvers; cloth and tets sharing vertices need one group.

## Rigid bodies via MuJoCo (ours)

`rigid: {mjcf: <inline MJCF>}` in a scene YAML. `nedo/rigid.py` `RigidWorld` owns the MuJoCo model (CPU, ~8 µs/step,
y-up, solver's dt and gravity); every geom becomes a collider mesh component.
- `Solver.body_wrench(state)`: per component, contact + friction force and torque from the last step's planes plus
  the barrier's load. Bodies at rest load the ground with their weight to 0.1 %.
- Per step (`Simulation.advance`): `rigid.predict()` → deformable step against predicted poses →
  `rigid.correct(wrench)`. Plain one-step-late coupling gains energy at every contact; with the corrector rebounds
  decay and settled bodies carry 0.99–1.01 × weight. A diverged MuJoCo state raises (MuJoCo would silently reset).
- One host sync per step (no multi-step graph batches). Body contact is deformable-vertex vs collider-triangle,
  plus the barrier's edge and corner pairs (their loads are in the wrench). Plain solver only. Not tried:
  joints/actuators, very stiff stacks.

## Elastoplastic bending (ours)

Paper eq. 16, per hinge: `Φ = min_dp k/2 (θ − p − dp)² + kH/2 (α + |dp|)² + k θy |dp|`.
- `Material.bend_yield` (None = elastic), `bend_hardening` (H), `bend_rest_shape` (rest angles from the mesh; shells).
- State `Energy.bending_state[h] = (p, θy + Hα, H)`, in `Energy`, not `State` (one solver = one trajectory). Return
  map `plastic_return` inside `bending()`; flow committed at step end by `Solver.finish`, `_finalize_resident` and
  `_maybe_plastic_flow` in the graph. A contact-buffer overflow replays with plastic state advanced (not exact).
- Not wired into `DeformableBody`/`JointBody`. Membrane stays elastic (expect partial springback).
- `Material.bend_stiffness` D [N m], opt-in (None = upstream `½ edge_ke L θ²`, what the network was trained on):
  hinge weight `D L²/A`, resolution independent; `bend_yield` becomes a curvature. On criss-cross grids (`_sheet`,
  can tube: our scenes) 0.80 D along the axes, 1.00 diagonal, no bend–twist coupling. Valid where
  D dt²/(ρ h⁴) ≲ 1.7. Our scenes use it (D = 0.924 edge_ke h); upstream's and the garments keep legacy weights.

## Interactive viewer (`view.py`, ours)

Loop thread: `Simulation.advance(substeps)` → host → viser meshes → sleep; `substeps = round(1 / (fps · dt))`.
Config dropdown and "Parameters" (what `--set` reaches); "Restart" rebuilds in-process, building and stepping the
new scene before dropping the old (bad values show an error). Mouse pull (`energy/grab.py`, 12 spring slots written
in place, plain `Solver` only); `--probe R` kinematic sphere on a gizmo (≤ 0.6 m/s). Checked headless only; not yet
tried by a human with a mouse.

## Coming to rest: static friction and bending damping (ours)

Upstream cloth never rests, and it is the model: friction is Coulomb smoothed over `friction_eps` = 1 cm/s
(loaded contacts creep) and nothing damps the cloth. A smaller `friction_eps` makes the 15-iteration solve inexact.

**Static friction** (`physics.friction_stick`; dataclass default off = upstream, base `config.yaml` on). Friction
acts on the tangential displacement since the contact last stuck, kept within the leash `friction_eps·dt` (33 µm),
so sliding friction is unchanged. State in `Energy`, committed per step by `Energy.stick_commit`.
- Collider contact: stored slip per (vertex, component), relative to the collider's motion. Exact for translation;
  under rotation the displacement is taken at the wrong point and the stored slip does not turn (a sheet on a
  1 rad/s turntable creeps out at 0.67 mm/s, stick on or off).
- Cloth on cloth (and tet surfaces): a stick point per contact pair in material coordinates (`StickTable`,
  `stick_pair_update`): (b1, b2, h) in a triangle frame of the other side, so rigid motion gives zero slip and
  stacks of any depth hold. Open-addressing hash keyed by (vertex, face) / (edge, edge), two buffers stamped by
  commit number (no clearing), 16 slots per face (sphere 29 MB, squishy-ball 235). A pair without entry or slot
  gets upstream's friction; the table does not grow. Rejected: per-vertex world anchors (depth limit, turntables).
- Off in the co-sim solvers; in training only with `train.stick`.

**Damping**, Kelvin–Voigt (strain rate; rigid motion untouched), gradient path only (`evaluate` does not see it):
`material.bend_damping` / `damping` (membrane) / `tet_material.damping` are relaxation times [s]. Base config:
`bend_damping: 0.02` (free), membrane 0 (costs convergence: 40° slide at K = 15 reaches 73 % instead of 91 % of
the right acceleration at 0.003 s), tets 0 (capped at a strain change of 0.3 per step; under BDF2 use 0.003).

Measured, last-second v_rms: sheet on the sphere 0.012–0.015 mm/s (was 6–10); 20° slope < 20 µm in 2 s; 5-layer
drape 0.024–0.032 mm/s (3 of 16 runs: a fold at the ground keeps shaking); stacks of 2–8 sheets on 20°: 0–9 µm over
2 s (stick off 15–63 mm). Sliding unchanged (40°, K = 60: 1.004 × exact). Cost: none measurable.
Still does not rest: soft balls rolling on the trampoline (~36 mm/s at 10 s; `material.damping=0.003` → 5); jelly's
second ball rolls off its slab; deep stacks set down at K = 15 (top sheets slide 1–5 cm; K = 30 clean); a sheet on
a fully pinned sheet at K = 15 with stick on (8 of 8; guess, untested: the stored-displacement spring is too stiff
for 15 iterations); 5 vertex-aligned sheets dropped 4 mm apart tunnel (also upstream).

## Is the model physical (checked against theory; `bench/model_*.py`, reports in `out/model/`, not in git)

Each check compares the engine with a closed form and a float64 re-implementation solved to convergence.
Right: membrane Lamé μ = `tri_ke`, λ = `tri_ka` (Y = 4μ(μ+λ)/(2μ+λ)) to 0.1 %; mass, gravity; tets with
`lame_shift: true` (E, ν to 0.5 %); contact gaps; ground reaction = weight; friction.
Wrong or missing:
- Legacy bending (`edge_ke · L`): rigidity halves on refinement and depends on direction (upstream scenes, garments).
- `lame_shift: false` (beam scenes, teapots) is a different material: ν 0.3 acts as 0.167.
- Collider penalty per vertex: the resting gap depends on the mesh.
- **float32 absolute positions**: metres from the origin forces lose resolution (gravity off 0.7 % at 8 m; stiff
  beams never rest). Soft cloth hits the float32 floor from K ≈ 20–30.
- Parameters: scene cloth is rubber-like (Y 30–90 N/m; real knits ~1e2–5e3, wovens ~1e3–1e5, recalled not looked
  up); tets at E 5e4–1e5 Pa are gelatin; linear tets lock in bending.

Implicit Euler at 1/300 s loses 1 − exp(−4π² f dt) per period. Against BDF2 (`model_dynamics.py`; ref = float64
converged solve of the same scheme):

| check | Euler ref / K=15,30,60 | BDF2 ref / K=15,30,60 |
|---|---|---|
| hanging sheet 1.09 Hz, energy lost per period | 13.6 / 13.8, 13.6, 13.6 % | 0.1 / −0.2, 0.1, 0.1 % |
| 15 Hz stretch: lost per period | 86 % | 12 % |
| free spin, angular momentum after 1 s, 10 / 20 rad/s | 0.78 / 0.53 | 1.00 / 0.99 |
| soft ball E 5e4, kinetic energy kept by a bounce | 0.27 (0.75 at dt 1/4800) | 0.74 (0.81 at 1/4800) |

BDF2 breaks: mixed scenes need tet damping 0.003; the stiff-membrane energy gain is no longer absorbed; K = 15
rests worse (K ≥ 20–30 fine); energy is not monotone even converged ("energy rises" no longer isolates solver error);
a resting soft ball keeps bouncing (`test_rigid`'s reaction check fails under BDF2).

Solver at our K:
- K = 15, base material: momentum drifts (spinning sheet +43 mm/s per s); clean from K = 30–60.
- Stiff membrane gains energy, more with more K: the step scale climbs to its only bound `max_log_scale` = log(DAT
  ball). Scales with Y dt²/(ρ h²); dt 1/600 is clean. `bench/solver_defects.py`, `tests/test_solver_defects.py`.
- Stiff bending (edge_ke ≥ 0.1) and plates do not converge. Stiffer cloth (`stiffness_limits.py`): no blow-up to
  Y = 9000 N/m but the residual in motion grows with stiffness; 4× the iterations buys ~3× the stiffness.

## Training: recipes and options (ours)

Upstream's shipped recipe (`train.yaml`, 500k steps, ~100 min) reproduces the older release 12-05, not 12-08.
**`train_1m.yaml` (1M steps, schedule stretched) reproduces the released network** and is the baseline recipe
(seeds `train_1m_seed2/3.yaml`). Pristine upstream code trains to the same score (within ~10 %). 2M is no better
(`out/eval/score2m-report.md`). Mid-run checkpoints jitter up to 1.38×: a run cut short does not rank recipes.
Options (defaults = upstream): `train.material_log` (log-uniform ranges), `train.tri_ka_ratio`; `train.barrier`,
`stick`, `damping`; `network.depth`, `network.coarse`; `train.new_parameter_lr_scale`. Each run writes
`episodes.jsonl` (per ended episode: reason, K, horizon, material).
- `train_stiff*` = "the stiff recipe": tri_ke 5–300 log-uniform, tri_ka 1–3×, density 0.05–1. On a plain network it
  costs soft cloth ×1.1–1.9 and fails cup and can checks (`out/eval/arch-report.md`).
- `*depth2*`, `train_coarse*` — depth 2 / two-level; `*_solver*` — trained on the solver we run; `train_ft*` — fine-tunes.
- Closed, negative: `train_budgets*` (budgets 5–60: broken on stiff cloth), `train_both*` incl. mid/wide (no win
  on soft cloth, franka worse), `train_2m.yaml`, `train_coarse_mid_1m.yaml`. The plain 1M network already has the
  stiff-strip fix (old score): that stiff-membrane gain was under-training, not the material range.

## Training step: where the time goes (ours)

A step = one iteration of 8 of the 12 pool episodes: pack → forward graph → energy → backward graph → one host read
of the finiteness checks → optimizer graph → bookkeeping. GPU ≈ 3.8 ms/step (2.3 FP32 network, ~0.35 Muon). The host
is the other bound; made output-preserving: captured contact queries, packing and checks inside graphs,
`EpisodePool.prepare_ahead` (next frames on stand-ins before the check read), event-waited reads (late 163 → 194
steps/s). Not output-preserving, so not done: merged SMPL posing, lagged checks. Resets ~5 ms each (SMPL).

## Training on the solver we run (ours; `train.barrier`, `stick`, `damping`)

Training (`train/batch.py`: loss = the step's energy at the proposal, backpropagated through the move) shares the
energy with inference but not what the plain solver does around the network:

| ingredient of inference | training | state |
|---|---|---|
| collider barrier (swept planes, edge and corner pairs, held start/proposals, held load out of the gradient, its friction, let-go) | none | `train.barrier` |
| static friction | empty tables | `train.stick` (`Solver.finish` commits per frame) |
| Kelvin–Voigt damping | not in the trajectory gradient | `train.damping` |
| start guess `adaptive` / `extrapolated` | `inertial` (train.yaml) | config only / raises |
| DAT truncation, ball refresh, `max_log_scale` cap, the walk | none | `train.dat` |
| plasticity; tets and optimizer groups | elastic; garments only | untested; redesign |

- Barrier in the batch: `prepare_batch` holds the start (`hold_start`: let-go, pairs); per iteration
  `batch._Barrier` (the episodes' pair planes joined, vertex ids offset) runs `release_held` on the network's
  input gradient, `hold_outside_planes` on the proposal, `held_backward` (I − n nᵀ) on the loss gradient.
- Checkpoints do not save barrier loads or stick state (a resumed frame starts them empty).
- The batch module compiles with the inference Warp options (upstream had `fuse_fp` off): rounding-level change.
- Equivalence (`tests/test_train_physics.py`): with all options + adaptive start the training move equals
  `Solver.iterate`'s (DAT off) to 2.6e-4 of the largest move, the solver's own repeat noise. Cost ~0.88 of steps/s.
- DAT in training (`train.dat`): truncation of each move, the step-scale cap and the walk to the start guess with
  re-detection, in inference's order; one projection per batch. With it the training move equals `Solver.iterate`
  with DAT on to the solver's repeat noise (2.6e-4; a garment folding onto itself, up to 98 vertices cut).
  Differences left: training detects contacts fresh at each frame start (inference reuses the previous step's),
  never re-detects after a frame's last iteration, and a resumed frame does not redo the walk. Cost on top of the
  other options: ~0.88 of steps/s early, ~0.75 late (shared GPU, noisy). Training no longer moves pinned
  vertices to their targets before every iteration (wrong with DAT: the walk can stop them short).
  Recipes `train_1m_solver_dat.yaml`, `train_coarse_stiff_1m_solver_dat.yaml`; in 3-minute smokes no episode
  ended by over-stretch (2.3–2.6 % without DAT).
  Trained results (two-level; ratios to `train-1m` at K = 5 / 8 / 15 / 30): with DAT "all" 0.88–0.91 / 0.86–0.88 /
  0.63–0.64 / 0.43–0.44 (stiff recipe, two seeds; without: 0.87 / 0.83 / 0.69 / 0.55) and a slower can, but
  stacked soft sheets 1.2–1.4 / 1.8–2.2 / 1.6–2.9 / 1.6–1.8 (without: 0.96 / 1.14 / 1.48 / 1.31); soft recipe
  the same pattern (stacked 1.28 / 1.6 at K = 15 / 30 against 1.06 / 1.03). Not worth its cost: default training
  stays without DAT. Training with `filter_rings: 1` on top: ×1.07 / 1.21 / 1.34 worse at K = 8 / 15 / 30 than its
  rings-2 twin, under either scoring (`--set solver.filter_rings=1` scores on rings 1). Range to tri_ke 1000
  (`train_coarse_stiffer_1m_solver_dat.yaml`): level with ≤ 300 on the eval's states (which end at 300).

Results (1M steps; `out/eval/v3/<run>/eval.md`; ratios to `train-1m` from `eval_network.py --compare`; engine
9823a53, which differs from the baseline's only in opt-in training paths):
- Plain (`train-1m-solver`, `-seed2`): no gain to K = 15 (seed 2 ke10 ×1.57 at 15: first step after rest), ke100
  ×0.79–0.87 at K = 30; seed 2 fails the drape rest (0.09–0.12 mm/s).
- Two-level stiff (`train-coarse-stiff-1m-solver`, `-seed2`): the candidate, see "Two-level network".
- Depth 2 and two-level + depth 2 (`train-1m-d2-solver`, `train-coarse-d2-stiff-1m-solver`) still stall on the 40°
  slide (share ~0.98 at K ≥ 8): the barrier in training does not cure depth 2's stall.

## Network evaluation (`bench/eval_network.py`, `bench/eval_states.py`, ours)

Scores the code it is run from (any worktree); weights, state set and baselines are the main checkout's.
```
bench/eval_network.py --weights CKPT --out DIR [--repeats N] [--iterations 5,8,15,30] [--parts step,checks]
                      [--set solver.initialization=extrapolated] [--without trampoline]
bench/eval_network.py --compare out/eval/v3/train-1m DIR [DIR ...]   # ratios; * = beyond the baseline's noise
bench/eval_network.py --compare DIR                                  # DIR/eval.md again, from its eval.json
bench/eval_network.py --make-states                                  # the state set, once per change of physics
bench/eval_network.py --weights CKPT --out DIR --set solver.filter_rings=1   # on the scenes' contact physics
bench/eval_network.py --make-rings1                                  # its answers, ext/eval_states_v3_r1 (~25 min)
```
`--compare` reads only JSON (CPU is fine; relative paths resolve against the cwd, so run it inside `out/eval/v3`
or pass absolute paths). Alone on a GPU, K = 5, 8, 15, 30: `step` ~50 s (2–3× on the PyTorch path), `checks` ~3 min.
`eval.json` records the `engine` (hashes of `nedo/`, `examples/scenes.py`, `infer.py`); same engine = comparable.

**One-step accuracy** (`step`): for saved states, ONE step at K iterations against x*, the positions that step
converges to: the share of the start guess's distance left ("51 %" = half the correction missing), µm at rest.
- State set `ext/eval_states_v3/` (9 min, from the 1M network at K = 60): 77 cases × 7 states. Cloth at tri_ke
  10 / 100 / 300: drape on the sphere, sheet on top, pinned swing, 40° slide, 5 stacked sheets; once each
  `trampoline` (cloth + tets), `crumple`, `jump` (garment), `franka`, `can`. Rows are groups (stiffness × phase:
  free, smooth, closing, rest, kick = first step after rest, stacked); "all" = geomean of moving groups except
  franka and plastic. "all" hides trade-offs between stiffnesses and everything at rest: read the groups.
- x* from solvers that share no path (400 iterations of two networks; Newton on the float64 `Mirror` where it
  applies), known to 0.02–0.3 % of the correction. Scoring first checks x* still solves the step and stops if not
  (physics changed → `--make-states`, re-score baselines). No x*: the can, franka's dragged states (franka has
  2 moving cases: not a group to judge by), tri_ke 1000, rigid-trampoline, co-sim scenes.
- History matters as much as the network: a candidate first solves the 3 states before the 4 measured ones at its
  own K, carrying only its history. Eager path. Residual (the old score: 54–90 % short-wave) and long-wave share
  are reported too. Energy gain, drift, rest and low-K trajectories are the checks' job.

**Rings-1 answers** (`ext/eval_states_v3_r1/`, `es.make_rings1`): the set is frozen on `filter_rings: 2` (jump,
franka on 1), the scenes run on 1. `--set solver.filter_rings=1` scores every scene on 1 against these answers;
without it nothing changes (same code path; re-scored within noise). Reports and `--compare` say which physics
(`--compare` flags a scoring against the other's answers). Scorings: `out/eval/v3/<name>-rings1/`.
- Measured (`on_v3_states` in its manifest): each measured step of the set re-solved on rings 1 from the same
  state. At the reference floor (≤ 1–2× `ref_um`): free, closing, kick, swing, hang, cap, slope, trampoline,
  can, stack touch / impact. Different: every state that already holds crossed creases — edges through triangles
  one ring apart (2–110 per state), made by rings-2 physics in the generator's run: drape slide and rest at tri_ke
  100 / 300, drape rest at 10, stack draping / turning / hold at every stiffness: rings-1 x* 29–100 % of the
  step's correction away (rest steps are no longer at rest: 33–72 µm). Without crossings only drape-10 slide
  (15 %, 24 µm) and crumple compact (37 %) / pressed (2 µm at rest).
- So: those 14 cases are **regenerated** (the generator's own run on rings 1, same times; none of their states
  crosses), the other 55 cases of rings-2 scenes keep their states with rings-1 x*, jump and franka keep the set's.
  Same rows; comparable to the v3 scoring only row by row as "the same question on the other physics".
- Scored on rings 1 (step, 2 runs; released, `train-1m`, `train-coarse-1m-solver`, `train-coarse-stiff-1m-solver`,
  `-dat`, `-dat-r1`) against the same six on v3, same engine 238fe82: ratios to `train-1m` move ≤ 0.03 on all /
  ke100 / ke300 (`-dat-r1` ke300 at K = 15: 0.90 → 0.97); the rankings in all / ke* hold but for near-ties
  (≤ 0.07 apart, ke10 and ke300 at K = 15): **v3 remains a fine proxy for ranking**. Moves beyond that: ke10 at
  K = 30 (float floor), plastic rest (two-level ×0.86–0.89 → 0.63–0.71 of `train-1m` at K = 15–30: the crushed
  ball on rings 1), soft stacks.
- Trained on rings 1 (`-dat-r1`) against its rings-2 twin (`-dat`), "all" at K = 5 / 8 / 15 / 30: v3 1.01 / 1.06 /
  1.26 / 1.34, rings 1 1.00 / 1.07 / 1.21 / 1.34; ke100 / ke300 ×1.2–1.7 from K = 15 in both, ke10 level, stiff
  rest ×0.77–0.89 in both. The deficit is the network's, not the mismatch.

**Behaviour checks** (`checks`), closed loop on the graph path. Band = around the converged engine (K = 60),
widened by its spread. Released network:

| check | catches | band | 5 | 8 | 15 | 30 | 60 |
|---|---|---|---|---|---|---|---|
| 40° slide, acceleration / exact | under-solved sliding | 0.97–1.02 | 0.55–0.56 | 0.71–0.72 | 0.91–0.92 | 0.98 | 1.00 |
| swing, steps with an energy rise (of 1200) | energy from an inexact solve | 0 | 209–228 | 85–90 | 0 | 0 | 0 |
| swing, first return height / drop | the same, as damping | 0.77–0.81 | 0.70 | 0.72 | 0.78 | 0.79 | 0.79 |
| swing at tri_ke 100, energy rises | step scale gaining energy on stiff cloth | 0 | 421–539 | 486–504 | 376–464 | 241–263 | 40–42 |
| swing at tri_ke 100, return height | | 0.76–0.79 | 1.12–1.17 | 1.01–1.07 | 0.58–0.61 | 0.69 | 0.75 |
| drape, v_rms in the last s of 8 [mm/s] | cloth that does not rest | < 0.05 | 0.029–0.033 | 0.028–0.029 | 0.012–0.014 | 0.011–0.013 | 0.011–0.012 |
| cup, v_rms 2 s after its end [mm/s] | the same, plastic | < 1 | 3.4–22 | 4.6–14 | 1.3–2.5 | 0.21–0.37 | 0.32–0.40 |
| crumple, v_rms in the last s of 10 [mm/s] | the same, crushed ball | < 1.5 | 0.8–2.4 | 0.3–1.3 | 0.06–2.6 | 0.17–1.1 | 0.33–0.38 |
| can, COM speed at 5.3–6.3 s [mm/s] | released can speeding up | < 30 | 18–28 | 19–41 | 6–14 | 11–14 | 6 |
| trampoline, share of the ball's fall recovered | too little bounce | 0.93–0.96 | 0.69–0.71 | 0.73–0.75 | 0.84–0.86 | 0.92 | 0.945–0.947 |
| stall: share of iterations at the floor with Q > 1e4 (slide, slide tri_ke 300, swing, swing tri_ke 100; eager) | a controller that stops the solver | ≤ 0.001 | 0 | 0 | 0 | 0 | |
| crossings after a fold, from the state set's impact states on rings 1: one sheet on the sphere (60 steps), 5 sheets (45), `jump` garment (60) | cloth through itself | 0 | 0 | 0 | 0 | 0 | |
| largest edge stretch / collider depth [mm] | blow-ups, tunnelling | < 3.2 / < 1 | 2.7–2.8 / 0 | 2.9 / 0 | 2.9 / 0 | 2.9 / 0 | 2.9 / 0 |

The released network at K = 15 fails slide, cup and trampoline, and the stiff swing to K = 60 (clean from 120).
The crumple check is weak (40× between runs). A stall's onset is chaotic: read it as pass/fail. The cup at K = 5
leaves at 1.6–7.5 m/s in 7 of 15 runs (engines before and after 11c3c31 alike; the 3.4–22 above saw none).
Crossings: 0 in all 3 runs of `2026-12-08-crossings` (the checks re-scored with these rows, engine 1a04cb7-…) and
in 4 runs before; controls at K = 5 / 15 (drape / stack / garment), `--set solver.filter_rings=2` 8–34 / 31–40 /
7–8, `solver.dat=false` 69–120 / ~1e4 / 3–17. Cost 2.5–5.8 s per K, 1.5–4 % of the checks (counted on a thread
while the next case runs).

**How much to believe a difference**:
- Scoring noise (1 σ of one run): "all" 0.2–2 %, ke100 / ke300 0.1–1.4 % to K = 15; ke10 up to 7 % (soft cloth at
  the float32 floor from K = 15). `*` = beyond the baseline's noise at 99 %; step rows need 3 repeats, checks ≥ 5.
- Training noise is larger: 1M seeds differ ×0.96–1.07 on ke100 / ke300, up to ×1.2 on "all" (one seed's first
  step after rest on soft cloth: a geomean counts 0.06 → 1 µm like 60 → 1000). A recipe has to beat ~7 % on
  ke100 / ke300; read ke10 group by group.
- Checks: cup, crumple and can move 10–140 % (1 σ of the log) between runs.

**Baselines** (`out/eval/v3/`; engine cfee9dc-baf2aa3-a89c278 = master 9107e6c unless noted), error left [%] at
K = 5 / 8 / 15 / 30:

| scoring | all | ke10 | ke100 | ke300 |
|---|---|---|---|---|
| released `2026-12-08` (3 runs) | 51.5 / 28.8 / 9.5 / 2.2 | 32.6 / 10.5 / 1.56 / 0.098 | 55.9 / 38.4 / 15.1 / 4.2 | 79.3 / 59.4 / 30.6 / 14.2 |
| `train-1m` (2 runs) | 49.9 / 26.2 / 8.9 / 1.9 | 30.9 / 8.9 / 1.48 / 0.084 | 53.6 / 34.9 / 13.5 / 3.5 | 78.9 / 57.0 / 28.6 / 12.8 |
| `train-1m-seed2` (step only) | 51.1 / 28.5 / 10.8 / 2.3 | 32.8 / 10.8 / 2.67 / 0.166 | 55.7 / 37.3 / 14.1 / 3.7 | 78.2 / 57.9 / 29.5 / 12.6 |
| `train-1m-seed3` (step only) | 51.7 / 27.7 / 9.2 / 1.9 | 33.6 / 10.0 / 1.53 / 0.088 | 55.3 / 35.8 / 14.1 / 3.4 | 79.3 / 58.8 / 30.5 / 12.4 |
| older release `2026-12-05` | 53.2 / 31.7 / 12.5 / 2.8 | 35.5 / 14.1 / 3.27 / 0.19 | 57.7 / 40.0 / 17.4 / 5.0 | 80.6 / 60.2 / 32.2 / 15.0 |
| `train-1m` + `--set solver.initialization=extrapolated` | 27.6 / 14.0 / 4.9 / 1.2 | 12.4 / 3.4 / 0.65 / 0.058 | 31.0 / 19.2 / 7.0 / 1.7 | 55.4 / 39.2 / 19.0 / 8.4 |
| `train-coarse-stiff-1m-solver` (engine 9823a53; first of 2 runs) | 44 / 21.3 / 5.71 / 0.92 | 29.4 / 7.98 / 1.39 / 0.131 | 46.7 / 26.3 / 6.5 / 1.0 | 67.9 / 48.3 / 19.9 / 4.57 |
| `train-coarse-stiff-1m-solver-seed2` (same) | 42.3 / 21.7 / 5.58 / 0.81 | 26.4 / 8.61 / 1.48 / 0.128 | 46.6 / 25.8 / 6.27 / 0.81 | 66.4 / 48.5 / 18.6 / 3.96 |

The two-level rows are the PyTorch path without trampoline (the fused path scores the same, "Two-level network").
Also in `out/eval/v3/`: `*-rings1` (step on rings 1, above), `*-stall` (stall-check re-runs), `*-nt` (without trampoline, to compare with two-level
scorings), `ft2-*`, `ft3-*` (fine-tunes), `bank/`. Contradicted by this score: "the 1M network is 8 % behind the
release at K = 5" (a residual effect; on the error it is level). Retired: `--quick`, `--make-bank`, `--eager`, the
K = 10 column, the 20° hold and free-fall checks (tests hold them), routine whole-scene runs (`--parts scenes`).

### The old score (`--parts bank`, optional) and what it found

30-step windows from the 30 states of `ext/eval_bank/` (soft cloth), residual |g_i| / (m_i g), geomean; compare
without franka (chaotic windows). Cannot be rebuilt; pre-barrier scores are 3–7 % higher. Its findings that still
stand (recipes, 500k vs 1M, upstream reproduction) are under "Training: recipes and options"; numbers in
`out/eval/curves-report.md`, `score3-report.md`, `score2m-report.md`.

## What limits convergence (`bench/residual_anatomy.py`, ours; report `out/model/residual-anatomy.md`)

Single steps (sheets on the sphere, pinned swing; tri_ke 10 / 100 / 1000) against the step converged in float64
(`Mirror`: the step's incremental potential from the engine's tensors, dense Hessian, no cloth self-contact), re-run
with one ingredient made ideal. Experiments `states`, `anatomy`, `curves`, `reach`, `folds`, `oracles`, `loop`.
- Conditioning sets the rate: κ (largest Hessian eigenvalue over M/dt²) 30–300 / 230–870 / 1900–7300 at tri_ke
  10 / 100 / 1000; error shrinks 0.60–0.75 / 0.77–0.95 / 0.89–0.993 per iteration, in every wavelength band, down
  to the float32 floor. The leftover error is long-wave, in the softest modes, in-plane, not at contacts or pins.
- One network evaluation reaches one hop (plus the global normalisation and step scale).
- Oracles at equal K: exact line search on the network's direction gains nothing in motion (only on the first step
  after rest); a 4 h Galerkin coarse correction 1.6–6.4× at tri_ke ≤ 100; Jacobi-PCG no better than the network:
  **no one-level first-order method has headroom**. Extrapolated start 1.9–4× in smooth motion; coarse and
  extrapolated multiply. At tri_ke 1000 the coarse correction destabilises K = 8 (the fine level does not smooth).
- Not covered: cloth self-contact (stiff folds at rest plateau at ~1.1 vertex weights for any K), tets, plasticity.
- `once` (report `out/ext/ac9-experiments.md`): ONE Galerkin correction per step before the iterations, closed
  loop, tri_ke 10–300. Keeps 70–100+ % of the every-iteration gain; nodes that move and turn (6 dofs) at 8 h ≈
  moves-only at 4 h with half the unknowns; a 1-step-old coarse matrix keeps ≥ 70 %; rest-shape matrix or
  per-node blocks without coupling do not (≈ plain / ~40 %). R8 over plain: residual ×2–3.6, error ×2.5–4
  (free swing ×5–10 / ×5–25), contact onset nothing. Once per step the plain bilinear basis beats the smoothed one.
- `probe` / `once ...-probe`: the same coarse matrix from the engine's float32 gradient (finite differences
  along coloured basis columns, no Hessian): 66–90 gradient evaluations per rebuild on sphere / crumple /
  two-layers (cloth + tets: ~500), probe step 1e-6–1e-5 m (1e-7 float32 noise, ≥ 1e-4 m contact nonlinearity);
  reproduces the exact gain, also in contact. On the two-level candidate it adds only ×1.3–2.5 (residual): plain
  K = 15's error at K ≈ 12–14 in contact, 6–10 on free cloth; with ~8 ms per rebuild (sphere) and ~0.2 ms per
  step it does not pay: not built.
- `rollout` (report `out/model/three-level.md`): the stiff swing of `stiff_scenes.py` run whole, an exact
  correction before every iteration of the two-level candidate (Hessian and basis per step). **At tri_ke
  1000–3000 the swing's missing accuracy is the sheet's rigid motion**, not a hierarchy. Period over the
  K = 240 reference, candidate alone → with the correction:
  - exact 16 h level (bilinear nodes that move): tri_ke 300 / 1000 / 3000 at K = 15 +8 / +35 / +91 % → 0 / +0.6 /
    0 %, sway −30 / −54 / −30 % → +1 / −11 / −16 %, largest energy rise 0.006–0.008 → ≤ 0.0005; 1000 at K = 8
    +76 → +2.6 %. An exact 4 h level has the same period (sway −3 / −12 % at 1000 / 3000); 16 h nodes that
    also turn reproduce the reference (sway −1 %); 16 h without coupling between nodes +1.3 %; one cell for
    the whole sheet +2.6 %.
  - **The sheet's rigid motions alone, with the mass over dt² as the matrix (no Hessian: the step's net force and
    torque moving the sheet as a rigid body, here the turn about the line through its two pins)**: +2.6 % at
    K = 15 and +3.2 % at K = 8 at tri_ke 1000, +1.3 / +2.6 % at 3000 (candidate alone +91 / +169 %), +1.3 /
    +3.3 % at 300 (+8 / +25 %), all without a line search. With the exact Hessian instead: the same (+3.2 %). It is less damped than the reference: sway
    +4–10 % at 1000, +18–21 % at 3000, third return 0.57–0.64 against 0.49–0.50, edge stretch p99 1.008–1.011
    against 1.004; at 3000 K = 8 energy rises in 130 frames (≤ 0.014 of the release energy). Once per step
    instead of before every iteration: +11–12 % at K = 15, +19 % at K = 8. A one-cell Galerkin matrix kept for
    30 steps keeps the period and gains energy (0.075).
  - The basis of the third network level that was tried ("Two-level network") with exact coefficients: +0.6 %.
    That level fine-tuned: +31 %. A learned level does not find the size of the correction: the softest modes
    want a step κ times the stiff modes', and the network's one step scale is set by the stiff ones.
  - In contact (drape impact, cap sliding on the sphere; `loop`, error of the 11th step) a 16 h level on the
    candidate gains ×1.0–1.3 at tri_ke 300–3000, an exact 4 h level ×1.3–2.1; 16 h on top of an exact 4 h
    level adds nothing anywhere (its space is inside the 4 h one).
  Variant names: `levels_of`, `coarse_steps` (T / R bilinear nodes, N the network's own coarse basis, G / M the
  mesh's rigid motions with the Hessian / the mass alone; `-once`, `-lagN`, `-blocks`, `-raw`). `--unseen`: the candidate
  takes its step scale to the floor when it is shown the corrections as part of its last update (the oracles
  above, run with the plain 1M network, did show them).

## Extrapolated start guess (`solver.initialization: extrapolated`, ours, opt-in)

Per optimizer group B = x̂ + β dt w a (a = v − v_prev; w = per-vertex agreement of the last two accelerations,
clamp(a_n·a_n−1 / max(|a_n|², |a_n−1|²), 0, 1)), used instead of the adaptive A if E(B) − E(A) < −0.5 · ½|B − A|²_M
/ h² (`EXTRAPOLATION_MARGIN`; energy difference from one midpoint gradient). Eager and graph; co-sim and training
raise. Not tested: BDF2, viewer grab.
- The energy test rejects velocity jumps (extrapolation 2–4× farther on impacts, kicks); w handles touchdowns
  (without it a K = 5 drape failed to rest in 2 of 17); neither alone suffices.
- Gain: "all" ×0.53–0.62 (1M network); slide 0.997 and swing clean from K = 8. Cost +17–38 µs per step.
- **Not the default**: energy gain on modes the solve barely moves (free motion in frictional contact): the released
  `can` accelerates along the ground (to 0.8–1.2 m/s at K = 30; scaling the extrapolation does not help), cup and
  crumple settle ~10× slower. Adaptive keeps velocity, extrapolated keeps acceleration. With the two-level networks
  it is the other way round for can and cup ("The full stack in the scenes"), but squishy-ball's tentacles flicker.
- Per scene (released network): only `beam-mass-ratio` qualified (K 15 → 12; 0.706 → 0.592 ms). Not: sphere,
  trampoline, rigid-trampoline, jelly, squishy-ball, teapot-random (NaN), beam-stiffness-ratio, twist. With the
  two-level network it is in the YAMLs of 9 scenes ("The full stack in the scenes").
- Tried, dropped: per-vertex guards (clamps, force gates, contact skips); a step-scale reset on the first step after
  rest (1.2–3× better on 3 kick cases, 1.3–1.4× worse on swing-100).

## Step scale after rest: the secant raise (`solver.scale_raise`, ours, opt-in; evaluated at 6)

The controller raises the log step scale by at most +1 per iteration (answer in (−3, +1), per group and axis). The
first step after rest (`kick` cases; released, `train-1m`, two-level; per iteration against an exact line search
and x*; scratch scripts, not in git):
- At rest the scale sits at −14…−15 (the gradient's float noise as a length, dt² rms(g/m)), however long the rest
  (1–1000 steps: ±0.3); the kicked step needs −9.5…−10.5. The controller answers +1.00 on every axis for 3–5
  iterations: that many of the step's 8–15 move the cloth < 10 % of what is missing. The gap is the same for a bump
  at the centre, at a corner or a uniform kick, and per axis (±0.5): the climb rate is the limit, not one scale
  per body. Direction meanwhile: cosine to x* − x 0.62–0.70 (tri_ke 10), 0.42–0.56 (100); 0.85–0.95 once at scale.
- An axis nothing pulled on sinks below float resolution and stays e-folds behind (two-level, hanging sheet: x from
  −20 to −12 in 30 iterations; its 10 µm at K = 30 against the plain network's 0.08 is that).
- dt² rms(g/m) does not predict the scale: scale minus it is −6…−1.5 in ordinary moving steps, −5…−8 on kicks.

`nn.network.secant_raise` (fused kernels and PyTorch path, so every solver; training untouched): each call has the
last move u and the gradient before and after it, so the energy's slope along u at both ends; for a quadratic the
minimum is at slope / (slope − slope after) times the move. When the controller answers ≥ 0.9 (`RAISE_GATE`) on
every axis and the log of that factor (≤ `scale_raise`) is more, the raise is that log; an axis below −16
(`RAISE_LIVE`, float32 spacing of positions) then starts from the lowest axis above it. No flag for a step's first
iteration: across steps the new gradient is far larger (factor ≪ 1) or, at rest, noise as within a step. On the
kicked step the second iteration raises by 3.4–4.9 and the line search then asks −0.5…+0.1: one iteration lost,
not 3–5. `tests/test_scale_raise.py`: the kicked step (error ×0.2–0.45 at K = 15), both paths equal, 100 rest steps
without a raise.
- Rest is left alone by the controller's vote (no +1 on noise) and because a move at the floor changes no gradient:
  no raise in the rest cases looked at (sheet on the sphere, hanging sheet; three networks) nor in the test's 100
  steps, rest rows of the step score unchanged; `test_bending`, `test_integrator` pass with it on.
- Step score, raise 6 against 0 on the same engine (2 runs each; scorings in the main checkout's
  `.cache/scratch/kick/eval*/`, scratch), error ratio at K = 5 / 8 / 15 / 30:

  | row | released | `train-1m` | two-level |
  |---|---|---|---|
  | ke10 kick | 0.33 / 0.37 / 0.28 / 0.58 | 0.38 / 0.59 / 0.52 / 0.74 | 0.30 / 0.40 / 0.12 / 0.054 |
  | ke100 kick | 0.75 / 0.62 / 0.67 / 0.81 | 0.76 / 0.68 / 0.82 / 0.81 | 0.84 / 0.57 / 0.55 / 0.26 |
  | ke300 kick | 0.85 / 0.75 / 0.77 / 0.91 | 0.89 / 0.81 / 0.92 / 0.98 | 0.89 / 0.68 / 0.75 / 0.86 |
  | all | 0.90 / 0.89 / 0.85 / 0.93 | 0.90 / 0.93 / 0.90 / 0.94 | 0.91 / 0.89 / 0.79 / 0.73 |

  "all" beyond noise at every K, the kick rows at K ≤ 8 and most at 15; rest, free, plastic, cloth+tet, garment and
  franka rows within it. Worse beyond noise, single cases at low K where a raise that overshoots is not repaired
  within the step: released ke10 smooth ×1.07 at K = 8 (40° slide ×1.6); `train-1m` ke10 stacked ×1.07 at K = 5
  (the 5-sheet impact ×1.6; released ×1.5, two-level ×0.74); two-level ke10 closing ×1.26 at K = 5 (first touch
  ×2.0), ke100 smooth ×1.06 (its 40° slide ×1.2–1.6 at every K). The soft slide case moves ×1.3–2.5 between
  equivalent engines; the others do not.
- Checks, 0 → 6 (one run per side and K = 8 / 15 / 30, three networks): no check goes from pass to fail but two
  single runs; stall 0 everywhere; drape rest 0.005–0.027 → 0.005–0.026 mm/s; slide +0.013…−0.007, swing return
  ±0.006, trampoline −0.06…+0.03, the stiff swing fails as before. The two: two-level cup at K = 8 0.04 → 76 mm/s
  (5 more runs each: 0.04–0.05 either way, one 0.23 with the raise) and released crumple at K = 15 0.29 → 2.7
  (5 more runs: 0.4–2.5 without, 0.5–2.0 with). The two-level can at K = 15 ran away without the raise
  (810 mm/s) and not with it (3.9): one run, its known chaos.
  Co-sim scenes run with it (`basketball`, `kick` to the end, largest stretch 2.25 → 2.17 and 3.60 → 3.63).
- **Why opt-in**: at K ≥ 15 nothing is worse beyond noise and the kicks gain most; at K = 5–8 the cases above are.
  Per scene: `solver.scale_raise: 6` in its YAML.
- Dropped on the way (plain network, kick error µm at K = 8 / 15 / 30): the scale bounded below by
  log(dt² rms(g/m)) − 2 at a step's start (hang-100 133 / 87 / 42 → 293 / 222 / 105: the stiff pinned sheet, as with
  the old reset; cap-10 no gain); a blind +2 / +3 / +5 when the controller saturates (helps the kick the number
  matches, ordinary steps pay up to 6×: the amount has to be measured); raising single axes that ask (the factor
  is of the whole move: the contact-normal axis of a sliding sheet overshoots) or by per-axis secants (cross-talk
  from the larger axes; with a low gate it acts at rest); pulling raised axes to within 1 e-fold of each other
  (the 40° slide at K = 5 gets 4.5× worse: its contact-normal axis is legitimately 2–4 e-folds lower).
- Not tried: the scale estimate as a network input (the controller already saturates; its bound, not its
  information, is the limit) or a per-vertex scale (nothing to gain on the climb; after a corner bump the line
  search asks 3× more for 6 iterations while the pooled controller lowers the scale: that is what it would buy).
- Not checked: tri_ke 1000; colliders starting to move, released pins; BDF2 and depth-2 (PyTorch path) networks
  beyond the tests; checks with repeats (but cup, crumple above); step time (two sums in `fused_reduce`, one
  reduction in `fused_finish`: expected < 1 µs per iteration, not measured).

## Step-scale floor: networks that stall there (open; no engine guard, and the training fixes tried do not repair it)

The log step scale (per group and axis, carried across steps) is clamped at `MIN_LOG_SCALE` = −20 (2 nm). At the
floor a move no longer changes the float32 gradient, so the inputs are a fixed point and the controller decides: a
stalling network answers "smaller" forever and the sheet slides on unsolved. (The other direction, the climb back
after rest at +1 per iteration, is what `solver.scale_raise` shortens, above; it acts only on the controller's own
+1, so a network that answers "smaller" stalls as before.)
- Who: depth 2 stalls by architecture (soft recipe both seeds from K = 8; also trained with the barrier), two-level
  + depth 2 too; two-level trained without the barrier on the draw (stiff seed 1 yes, seed 2 almost never).
  **Two-level stiff trained with the barrier: 0 in both seeds, 2 runs each** (recipes for seeds 3–4 exist). Plain
  and released: 0 (plain trained on the solver, seed 2: 0.004 on the slide at K = 8, 15, a marginal fail).
- The collider barrier makes a stall permanent at inference (without it d2 climbs out after 30–48 steps).
- Healthy networks use the floor at converged rest (released, `test_bending`'s cantilever: 835 of 2141 steps), so no
  floor above −20 is safe; Q = dt² rms(g/m) / e^−20 separates stall from rest only in motion (stalls 1e4–3e8, stiff
  rest noise up to 1e4): hence the stall check, not an engine guard.
- Dropped (break rest or cure half): reading the floor as log(initial_scale), per-step reset, floors −18…−14.
  Training fixes (8e139eb, reverted in bc72b97): straight-through floor + 5 % of frames started at the floor, also at
  10× LR and with slide episodes: repair neither d2 nor two-level stiff; the plain network's can runs away at K = 5.

## Rigid-motion step (`solver.rigid_step`, ours, opt-in; `nedo/solver/rigid_step.py`, reports `out/model/rigid-step.md`, `rigid-step-2.md`)

The network is poor at whole-body motion (one hop per iteration, one step scale per group): a stiff sheet swings
slow, bodies in frictional contact drift, free bodies lose their momenta. A body's rigid motion has a closed
form, because elastic energy does not change under it: within the rigid motions the step's Hessian is M / h² plus
what holds the body from outside. With the option, per body (a connected part of the mesh; stitches connect):
- **Which motions**: those its pins leave. No pin: all six; pins at one point: the turns about it; pins on a line:
  the turn about it; pins spanning a plane: none (no body: `twist`, the beams, a pinned trampoline sheet).
- **Every iteration**, from the gradient g: A q = −Jᵀg, A = Σ Jᵀ(m/h² + K)J over the body's vertices (6 × 6,
  about one of its vertices), applied as a translation and a proper rotation. K = what holds a vertex, written
  by the gradient kernels (`RigidHold.anchor`): per collider contact the penalty's curvature along the normal
  and friction's force over its slip across it, and attachment springs. With inertia alone a resting body is
  thrown about (5 of 8 cups left at 11–14 m/s). Sums in float32 (float64: + 13–34 % of a step); a turn they do
  not resolve is not taken (`_resolved`).
- **A body touching another part** of the mesh (`RigidHold.pairs`: the load of its contacts with other parts)
  takes no step in that iteration. Its motion is coupled to the other body's; solving each against the others
  where they are, with the contact's stiffness in the matrix, overshoots: stacked sheets 2.4–4.5× worse (the
  stiffness counted once) or 1.1–1.9× (twice), and `jelly`'s light sheet between its two balls thrown up at
  4 m/s in 7 of 26 runs at K = 30–120. A coupled solve over the bodies in contact is not built.
- **A body in contact with more than one collider** (`RigidHold.colliders`: per vertex, the lowest and highest
  collider component it touches) takes no step either: it is held between them, and where they press the cloth
  gives, not the body. With the step, the penalty of one vertex a wall presses on (0.7–7 N; `crumple`'s sheet
  weighs 0.18 N) is a net force on the body: the step moves all of it by 0.1–0.5 mm, the network moves it back
  in the same iteration (every other vertex's gradient then asks for that), the vertex stays, the wall comes on
  and the force grows. Replayed from saved states: a step that 100 iterations solve without the option was not
  solved by 600 with it (100 do with the step in a time step's first iteration only, or capped at 10 µm); edge
  stretch 1.19 → 3.6–4.0 in 12 steps (without: 1.25). This was `crumple`'s stretch peaks while it is squeezed.
- **The network** gets the gradient predicted after that move, g + (M/h² + K) J q, so it solves what is left
  with one gradient evaluation per iteration; proposal = x + rigid move + update, one hold and one DAT truncation;
  its history keeps its own share of the move (`_accept`, `Solver.evaluate_update`).
- **End of a time step**: the rigid part of the network's last update (a tenth to four fifths of an update is
  rigid motion; each next step takes it back, the last one's would stay) is taken out for the bodies nothing
  holds (`RigidStep.project`; at most half a contact radius, DAT does not see it). Their steps then end with net
  force and torque balanced.
- **Start guess**: x + dt v turns a body by stretching it (angle² / 2 per step; a stiff swing: 3·10⁻⁴, three
  times the sheet's weight in tension at tri_ke 3000). The turn in the guess is made a proper rotation
  (`RigidStep.start`); x̂ in the inertia term is unchanged. Harmful without the per-iteration step.
- Eager (`Solver.prepare` / `iterate` / `accept`) and graph (`IterationGraph`: three launches per iteration —
  the sums as a Triton program per tile of a body's vertices, the solve per body, the move per vertex —, the
  end-of-step part behind one conditional after the loop). Co-sim solvers and training raise.

Measured, final code, option off → on (`bench/rigid_bodies.py`, `stiff_scenes.py`, `stack_scenes.py` cells `+g`,
`eval_network.py`; 3–16 runs a cell; swing and bare sheet from before the last two changes, which single-part
scenes without contact do not reach, re-run for the two-level stiff network at tri_ke 1000 / 3000):
- **Stiff swing** (two corners pinned; period over the K = 240 reference), all three networks alike:

  | tri_ke | K = 8 | K = 15 | energy rises summed over the 6 s / release energy, off → on: two-level stiff; soft; released (K = 8, 15) |
  |---|---|---|---|
  | 300 | +27…+84 % → +1…+3 % | +8…+50 % → +1…+3 % | 0.18 → 0.000, 0.14 → 0.000; 0.21 → 0.006, 0.13 → 0.000; 1.3 → 0.96, 0.99 → 0.15 |
  | 1000 | +77…+164 % → +2…+3 % | +38…+107 % → +2…+3 % | 0.34 → 0.008, 0.17 → 0.000; 0.39 → 0.09, 0.28 → 0.004; 1.1 → 3.3, 1.9 → 0.88 |
  | 3000 | +165…+207 % → +1…+3 % | +88…+123 % → +1 % | 0.49 → 0.12, 0.23 → 0.006; 0.71 → 0.47, 0.41 → 0.05; 2.9 → 10, 2.0 → 2.8 |

  It stays less damped than the reference: sway −3…+11 % at tri_ke 300, +7…+15 % at 1000, +19…+24 % at 3000;
  third return 0.52–0.70 against 0.49–0.50; stretch p99 1.004–1.018 against 1.002–1.011. The released network
  still gains energy on stiff cloth by itself (its returns no longer exceed the release height, 0.83–0.87
  against 1.1–1.3, but its frame-to-frame energy jitter grows at tri_ke ≥ 1000). At K = 30 (two-level stiff,
  tri_ke 1000 / 3000): period +1 / +0 %, sway −5 / +14 %, no energy rise.
- **Bare sheet, 1 s** (spin, tumble, hinge, one corner; against the converged steps): linear momentum error
  10–500 mm/s → ≤ 2 mm/s, angular momentum within 0.3 % of the converged run's (off: up to ±50 %), distance to
  the converged run 5–200× smaller at K = 8, no energy rise on soft cloth (off: up to 190 steps); pinned stiff
  sheets 120–190 rising steps → 0–60 (two-level). Where the network alone is converged (two-level, K = 15–30,
  soft) nothing is gained and single runs are 2–10 mm apart either way.
- **Step score** (error left, ratio to off at K = 5 / 8 / 15 / 30; released; soft two-level; two scorings of 2
  repeats each, `out/eval/v3/rigid2-*`): all 0.80 / 0.80–0.81 / 0.79–0.81 / 0.77–0.78; 0.81–0.82 / 0.79–0.81 /
  0.78–0.79 / 0.83–0.89. ke100 0.61–0.76; 0.69–0.79. ke300 0.64–0.70; 0.59–0.73. The gain is in the smooth
  groups (sliding, swinging: ke100 and ke300 0.22–0.44, ke10 0.33–0.54 to K = 15) and at rest (0.60–0.96).
  Stacked sheets, cloth + tets, plastic: 0.92–1.1 (ke10 stacked to 1.2).
- **Checks**, off → on over the four repeats. Released: 40° slide acceleration / exact 0.53–0.55 / 0.71 / 0.91 →
  1.00 (FAIL → ok at K = 5–15); swing return in band from K = 5 (was 15), its rising steps 211–223 → 19–22,
  77–120 → 0; stiff swing (tri_ke 100) rising steps 485–519 / 482–506 / 394–445 / 219–243 → 458–497 / 256–296 /
  52–69 / 2, return 1.13–1.15 / 1.03–1.11 / 0.58–0.59 / 0.69–0.70 → 0.82 / 0.81 / 0.79 / 0.78 (in band at
  K = 30); no cup leaves at K = 5 (2 of 4 → 0 of 4; both above the band). ok → FAIL: the largest edge stretch
  at K = 5 / 8 (2.77–2.81 → 3.30–3.32, 2.88–2.91 → 3.16–3.21: the pinned swing's corner edges; band < 3.2);
  the can at K = 5 (12–24 → 29–71 mm/s; band < 30), and it is faster at 8 (15–42 → 27–74) and 30 (8–15 →
  6–33), slower at 15 (6–12 → 0.5–1.4).
  Soft two-level: with the option every check passes at every K but the trampoline's rebound (unchanged,
  0.67–0.92), energy rises at K = 5 (swing 1–5, stiff swing 9–24; twice 2 steps at K = 8, 15) and one drape.
  FAIL → ok: slide at K = 5, 8 (0.57–0.65, 0.91 → 1.00); swing at 5; stiff swing return at K = 5–15 and its
  rising steps at 8, 15 (178–212, 35–108 → 0–2); the can (2–73 mm/s and one run away at 1.2 m/s → 0.02–0.47);
  the cup (flew off in 2 of 16 runs → 0 of 16).
  Either network: the drape at K = 5 does not rest in 3 of 8 repeats (0.18–1.1 mm/s; off 1 of 8, and once at
  K = 30; where it rests, 0.007–0.017 against 0.02–0.034). The garment's collider depth at K = 30 (2–5 mm inside the body after
  its jump, in 2 of 14 repeats of that check alone, the same with the code before the inside test changed) is
  not the option's.
- **Scenes**, soft network with the scenes' own settings (extrapolated start, raise 6; K = 10, `cup` 8), 16–96
  runs a cell, off → on. `can`, speed of its centre of mass at the end: 4.4 mm/s (to 30) → 0.16–0.29 (to 19; one
  run of 48 with an edge at 2.6 as the plate lifts off); with the adaptive start instead 0.05 (to 0.11; 48
  runs, no such edge). `cup`: 0 of 29 runs with an edge above 1.5 → 0 of 64; rest 0.046 →
  0.028 mm/s. `crumple`: 0 of 32 → 0 of 96; still above 1.5 mm/s at the end 8 of 32 → 6 of 96. `swing-stiff`
  (the one scene whose YAML turns it on): period 1.33 → 1.29 s (converged 1.28), first return 0.80 → 0.86
  (converged 0.79–0.82: less damped), largest stretch 1.42 → 1.32. `jelly` (K = 8): one run of 8 with an edge at 2.2 and the sheet through itself (off:
  none; K = 6: none either way). `trampoline`: no change. `twist`, the beams: no body, nothing changes.
  Fewer iterations with it: `can` (adaptive start) at K = 6–8 rests at 0.17–0.20 mm/s (off at 8: 4.8) but one
  run of 40 ran away (63 mm/s); `swing-stiff` at K = 8 gains energy (first return 0.87–1.16); `cup` runs at K = 6 with or without.
  Not re-measured since the several-colliders rule: `sphere`, `rigid-trampoline`, `squishy-ball` (no change
  before it), the released network's `can` with the extrapolated start (8 of 8 ran away → 0.8–7.4 mm/s).
- **Cost**, alone on a GPU, per step at equal K, soft network at the scenes' own settings (`step_time.py`, 4
  pairs): + 9–14 % (can 1.26 → 1.40 ms, cup 1.30 → 1.43, crumple 1.22 → 1.38, swing-stiff 1.06 → 1.22, jelly
  1.10 → 1.25, trampoline 1.39 → 1.52). Released network at K = 15, before the several-colliders rule (two more
  sums, not re-measured there): + 9–20 %; per iteration ≈ 15 µs: the hold's stiffness 2, sums 4, solve 5, move 4.
- **Net**: the option reaches off's step-score error at K = 15 with K = 13.4 / 13.6 ("all"; released / soft),
  12.1 / 13.1 (ke100), 11.4 / 10.3 (ke300), < 5–7 (ke100, ke300 smooth), 11.6 / 13 (ke10 smooth); at + 15 % per
  iteration K = 13.5 costs what K = 15.5 does: by the step-score average it is even, on stiff or smooth-moving
  cloth it pays (ke300: × 0.8–0.87 of the time; a swing or slide at K = 8 is better than off at K = 30–60:
  × 0.7 of K = 15's time). What it buys is behaviour the step score weighs little: periods, sliding
  acceleration, drift at rest, energy and momenta.
- **Worse with it** (why it is opt-in):
  - **a soft sheet at rest on its contacts, two-level network with the adaptive start**: edges stretched for a
    few steps. `crumple`, runs with an edge above 1.5 (K = 10): off 0 of 16; with the step 12 of 32 before the
    several-colliders rule, 8 of 96 with it, all after the walls have let go (the wad alone on the ground, peaks
    1.5–4); `cup` 10 of 40 once the punch has left (one thrown at 13.8 m/s: the "one cup of 40" of the first
    report). Replayed: the step turns the cup in its ring by 100–600 µrad every iteration, the same way for 40
    steps, the network undoes it, stretch + 10 % a step. That setting is not stable without the option either
    (cups fly off: 2 of 16, eager 3 of 8). **With the scenes' own settings** (extrapolated start, raise 6):
    `crumple` off 0 of 32, on 0 of 96; `cup` off 0 of 29, on 0 of 64. The `can`, after its plate has lifted:
    an edge at 2.6–3.7 for ~80 ms in 1 of 48 runs (own settings) and 1 of 72 (adaptive); off 0 of 40.
    The wad also settles later (above 1.5 mm/s at 6.2 s in 10 of 64 runs, off 0 of 16; from the same state it
    decays as without the option). Tried and dropped (report): the step capped; stiffly held motions damped;
    a held vertex's residual kept out of the body's force (fewer events, the can rests worse); half steps.
  - contacts closing on soft cloth (ke10 closing × 1.2–1.3 / 1.1–1.2 / 1.9–2.0 / 2.6–2.9 released: off's K = 15
    needs K = 19–20; at a 0.2–0.6 % error level; soft × 1.1–1.2 / 1.2–1.3 / 3.3–3.6 / 4.1–4.5), garments
    (× 1.6 / 1.3 released at K ≤ 8, × 1.3 / 1.2 / 1.2–1.3 soft to 15), soft stacks (× 1.0–1.2). The cause is
    the several-colliders one with
    a single collider: the few vertices in contact are a net force on the whole body. With what a vertex's
    contacts answer of its gradient, K (K + m/h²)⁻¹ of it, kept out of the body's force (tried, not kept) these
    rows are level (released: ke10 closing 0.83 / 0.85 / 1.4 / 0.99, garment 0.91–0.97), but the smooth rows
    gain half as much at K ≤ 8 (0.56–0.89 against 0.30–0.44), the can rests worse (0.2 against 0.05 mm/s) and
    the body is then pushed by unconverged stress at its contacts.
  - the released network's `can` at K = 5 (12–24 → 29–71 mm/s), less so at 8 and 30 (the checks, above); the
    drape at K = 5 (does not rest in 3 of 8 repeats, off 1 of 8).
  - The swing stays less damped than its reference; the released network's energy gain on stiff cloth remains
    (and grows at tri_ke ≥ 1000, K = 8).
- Not built: per coarse cluster (a cluster is held by its neighbours through the membrane: its matrix needs the
  stiffness, i.e. the Galerkin level of "What limits convergence"); a coupled solve over bodies in contact.
  Dropped on the way (report): the network's rigid motion projected out every iteration or hidden in its
  history, one rigid step per time step, bodies in contact each solved against the others.
- Not checked: garments with attachments, BDF2, the viewer's grab (its springs are not in K), `solver.tolerance`
  with it, tets beyond the trampoline and jelly balls; the checks' cup, can and crumple are single runs.

## Fine-tuning ("rung 2": judge a network change in ~10 minutes)

```
train.py --config train_ft.yaml --resume outputs/ft-start/checkpoint.pt --output outputs/ft-<name> [--steps N]
bench/eval_network.py --weights outputs/ft-<name>/weights_1060000.pt --out out/eval/ft-<name> --parts step
bench/eval_network.py --compare out/eval/v3/ft2-control out/eval/ft-<name>   # the fine-tuned control, never the start
```
Continues the 1M run from step 1M for 60k steps at LR 3e-6 (`--steps` = absolute end; keep the YAML's schedule end
equal). `outputs/ft-start/checkpoint.pt` = `train-1m/checkpoint.pt` + the pool's `ends` counter.
- New parameters: allowed if the grown network starts as the checkpoint's function (`runner.load_grown` checks bit
  for bit); they get their own AdamW at `train.new_parameter_lr_scale` × LR (30 in `train_ft.yaml`; at 1× they do
  not move). A fine-tune's checkpoint cannot be resumed with new parameters. Weights-only runs resume from a
  checkpoint assembled with fresh optimizer state and `ft-start`'s pool.
- A fine-tune carries ~±10 % training noise: compare with a control fine-tuned identically (`ft2-control` is
  `train_ft_stiff.yaml`'s), treat < ~15 % as none. It predicted the from-scratch two-level verdict (×0.93 / 0.94 /
  0.82 / 0.59 vs ×0.89 / 0.93 / 0.81 / 0.55 on "all").
- Negative with it: the remaining iteration budget as an input (branch `worktree-agent-a414fa38a5984b02a`); a
  third network level ("Two-level network").
- From the two-level candidate, tri_ke 5–1000: `train_ft_stiffer.yaml` with `--resume
  outputs/train-coarse-stiff-1m-solver/checkpoint.pt` (`outputs/ft4-control`, scored in `out/eval/v3/ft4-control`).
  `load_grown` compares on the CPU: a coarse level's sums are not bitwise reproducible on the GPU.

## Two-level network (`network.coarse`, ours; experiment, report `out/model/two-level.md`)

`network.coarse: N` (default 0; old checkpoints load unchanged) adds `nn.network.CoarseLevel`: the optimizer once
more (encoder, one block, head; 113,574 → 217,545 parameters) on coarse nodes. `network.depth: 2` is the
alternative (a second fine block; no fused kernels).
- Coarse nodes (`network.clusters`, once per mesh in `MeshGraph.build`): greedy seeds ≥ N mesh edges apart, each
  vertex to its nearest seed, edges between clusters sharing a mesh edge. N = 4: 15–21 vertices per node; 8: 53–76.
- A node sees the mean of its vertices' 9 input features (gradient channels re-normalised over the nodes). Its
  output goes back to the vertices, is smoothed by N/2 neighbour means and added to the fine direction **before the
  tanh**; added after it, it wrecks the step-scale controller (scale → floor).
- Fused (`nn/fused.py`) in the plain network's four launches, per optimizer group: node sums in int64 fixed point
  (deterministic), one extra update program per 16 nodes (`_coarse_level`, 4 warps), one sparse prolongation map
  (`_prolongation`). Without a coarse level: bitwise as before. Equal to the PyTorch path to FP16 rounding
  (`tests/test_coarse.py`). Cost per network call (shared GPU): +6 / +8 / +12 µs (sphere / crumple / trampoline) on
  iterations of ~107 / 80 / 97 µs, +5–12 %.
- Training: buckets pack coarse graphs like fine ones (`batch._pack`, room for n_cap / 4 nodes).

Results (1M steps from scratch; `out/eval/arch-report.md`, `arch-report-2.md`, `out/eval/v3/`):
- Gains on stiff cloth in smooth motion and contact closing, growing with K. Candidate
  (`train-coarse-stiff-1m-solver`, 2 seeds) vs `train-1m`, "all": ×0.85–0.89 / 0.84–0.85 / 0.67–0.69 / 0.50–0.56 at
  K = 5 / 8 / 15 / 30; ke100 ×0.46–0.48 at 15; ke10 ×0.85–0.97 to 15, ×1.55 at 30 (float floor). Trained without
  the barrier (`train-coarse-stiff-1m`): ×0.90 / 0.88 / 0.74 / 0.55. Depth 2 gains on soft scenes and contact;
  two-level + depth 2 has the best step score but stalls.
- Weak spots: first step after rest on soft cloth (ke10 kick ×0.94–1.5 at K = 15, ×10–11 at 30: an axis left at
  the step-scale floor; gone with `solver.scale_raise`, "Step scale after rest"), soft stacks
  ×1.4–1.7 at 15, franka ×0.74–1.68 (2 chaotic cases).
- Candidate checks (2 seeds × 2 runs): slide passes from K = 15 (seed 2 5 % too fast at 8), swing ≤ 1 rise at 8,
  0 from 15; cup (one run at K = 5 aside), crumple, drape pass; no stall. Fails the stiff swing (but seed 2 at 30)
  and **the can**: seed 1 133 / 756 mm/s at K = 15, 7 / 1209 at 30; seed 2 18–43 at 15, 26–35 at 30 (band < 30);
  all four runs fail at K = 5 (49–131), all pass at 8.
- Fused path (scored in the c1b4b9d worktree, `out/eval/fused2/` there, not in the main checkout): "all" 1.00 / 1.00
  / 0.997 / 1.02 of the PyTorch-path score; cloth + tet (trampoline) ×0.71 / 0.66 / 0.54 / 0.46 of `train-1m`.
- Equal accuracy: the plain K = 15 error is reached at K ≈ 12.6 ("all"; ke100 11.2, ke300 11.7, ke10 14.8).
  Measured alone on a GPU (`out/eval/timing-report.md`): two-level / plain step time 1.03–1.07 (sphere, crumple),
  1.11–1.12 (trampoline) at K = 8–15. At equal error against plain K = 15: 0.93–0.96× the step time ("all"),
  0.85–0.88× (ke100), 0.88–0.91× (ke300), 1.04–1.10× (ke10: slower on soft cloth).
- Dropped on the coarse level: per-vertex gate, pooled |feature| inputs, zeroing near collider contact, acting on
  the first iterations only. One node per part: half the gain. 8 h nodes matched 4 h in fine-tunes
  (`train_coarse8_stiff_1m_solver.yaml` asks from scratch).
- **A third level, dropped** (`network.coarse: [4, 4]`; the code is commit 3392e02, reverted; report
  `out/model/three-level.md`). Clusters of the first level's nodes at spacing 4 (~16 mesh edges; 9 nodes on a
  41 × 41 sheet), a `CoarseLevel` of the first level: mean of its nodes' pooled features in, its output added to
  the first level's per node after 2 neighbor means on the coarse graph (a V-cycle), zero-initialised, buckets
  with n_cap / 16 nodes, PyTorch path. Grown onto the candidate and fine-tuned 60k steps on tri_ke 5–1000
  against `train_ft_stiffer.yaml` (the same without it): step score within the fine-tune's noise ("all" ×1.00 /
  1.05 / 1.01 / 1.19, ke300 ×1.01 / 0.99 / 0.98 / 1.07, ke10 ×1.5 at K = 30), stall 0. Stiff swing, period over
  the K = 240 reference at K = 8 / 15 / 30 (3 runs): tri_ke 1000 +64 / +35 / +15 % → +60 / +31 / +11 %, 3000
  +166 / +81 / +40 → +124 / +64 / +34, 300 unchanged; 1 run of 3 gains energy at 1000 K = 8 and 3000 K = 15. The
  new level at 10× its learning rate: no faster than the control, energy gain in most cells. An exact 16 h level
  in its place makes both stiffnesses exact at K = 8–15 ("What limits convergence", `rollout`): what is missing
  is a correctly scaled solve of the softest modes, which a level that outputs a bounded direction times the
  fine level's step scale does not learn. In the fused kernels it would have cost one more program per 16 nodes
  in the update launch and a wider prolongation gather, no launch: est. +1–3 µs per network call.

### Stiffer fabric in scenes (`bench/stiff_scenes.py`; videos `out/stiff/`)

`swing` (jelly's sheet, no balls, 0.5 m, 12.5 mm cells, two adjacent corners pinned, released flat), `sphere`
(5-layer drape, turn) and `jump` (dress) at tri_ke 30 / 100 / 300, tri_ka 2×, density and bending unchanged (the
scenes' bending is already at or above real fabric's; the membrane is what is 10–1000× too soft). Released, `train-1m`
and candidate at K = 8 / 15, 3 runs each. Reference: candidate K = 60; the stiff swing needs K = 120 (tri_ke 100) /
240 (300), where the released network agrees (±1 %); at K = 60 no network converges it. Findings:
- Swing (free cloth, where it shows): released at tri_ke 30, K = 8 / 15: 3–10 % slow, −30–37 % sway by 5 s;
  candidate K = 8 −2 % period, −9 % sway. tri_ke 100: released K = 8 gains energy (returns above its start, p99
  strain 12 % vs 3.3 %), K = 15 +21 % period, −28 % sway; candidate K = 15 +6 %, −7 %. tri_ke 300: released flails
  at K ≤ 15 (period +60–80 %, energy gain, 10 % strain vs 1.1 %) and loses half the sway even at K = 60; candidate
  K = 8 +25 % period, K = 15 +7 %, −29 % sway. `train-1m` is no better than the release.
- Dress (offset to the body, rms vs the reference mean; reference spread 2–4 mm): tri_ke 100 released 15 / 6.6 mm
  at K = 8 / 15, candidate 4.2 / 3.9; tri_ke 300 released K = 8 tears it in 1 of 3 runs, 21–43 mm into the body in
  the others, K = 15 15 mm; candidate 6.8 / 5.3. At tri_ke 30 all within 6 mm.
- Sphere drape: no visible difference at any stiffness or K (contact-dominated); only released K = 8 at tri_ke 300
  rests worse (0.12 mm/s, one run jittering, vs 0.025).
- All runs complete; self-crossings only for the released swing at tri_ke 300 (≤ 3 in ≤ 4 % of frames).
Verdict: released usable only to tri_ke ~30 where cloth moves freely (over-damped already there at K = 15); the
candidate makes tri_ke 100 good at K = 15 (garment at 8) and 300 usable at 15. `swing-stiff`: released → candidate 0.75 → 0.81 ms at K = 8 (4.1× real time), 1.23 → 1.33 ms at
K = 15 (2.5×).
Beyond that (`out/eval/stiffer-report.md`; usable = swing period within 10 % of the K = 240 reference, no energy
gain, jump 3/3 without tearing): tri_ke 1000 only at K = 30, with the two-level networks trained with DAT (≤ 300:
period +10 %, sway −25 %; trained to 1000: +7 %, −33 %); released fails at any K (tears even at 240), the no-DAT
candidate at +18 %. tri_ke 3000: nothing is usable; every jump run tears from ~4.0 s for every network up to
K = 240, the swing is ≥ 27 % slow. Training to tri_ke 1000 buys little over ≤ 300, a third network level too
("Two-level network"). What the swing lacks is its rigid motion: with `solver.rigid_step` its period is within
3 % at tri_ke 300–3000 from K = 8 ("Rigid-motion step"); the jump at 3000 tears at any K, which that does not
address.
`bench/stiff_scenes.py`'s own crossings count no longer matches `bench/crossings.py` (stitched seams): unfixed.

### The full stack in the scenes (`bench/stack_scenes.py`; `out/eval/stack-scenes-report.md`, videos `out/stack/`)

Stack = soft-recipe two-level network (`outputs/train-coarse-1m-solver`) + extrapolated start + scale raise 6. The 19
plain-solver scenes, today's setting vs the stack at K = 8 / 10 / 12 vs released K = 60, 4–12 runs a cell; step time
alone on a GPU (3 pairs). Faster and as good or better: can 30 → 10 (2.2×), cup 25 → 8 (1.9×), beam-stiffness-ratio
15 → 8 (1.7×, settles where today's keeps swinging), beam-mass-ratio 12 → 8 (1.4×), jelly 15 → 8 (1.4×), swing-stiff
15 → 10 (1.3×; period 1.32 s vs 1.28 converged, today 1.53), crumple 15 → 10 (1.2×), trampoline 15 → 10 (1.16×),
twist 10 → 8 (1.1×). On K = 15 cloth scenes K = 10 buys only 1.16–1.27× and K = 12 nothing (fixed per-step costs,
coarse level).
Not: sphere (a layer keeps sliding at 7–13 mm/s at the end in 2 of 4 runs at every K), rigid-trampoline (defects),
squishy-ball (the extrapolated start keeps its 5897 tentacles flickering, end KE 50 mJ vs 3, and it runs slower),
teapot-random (diverges at K ≤ 12 with any network and start), and the K = 5 scenes (dancers, franka, teapot-flat): the
stack at K = 5 is 1.05–1.22× slower, though 2–5× closer to K = 60 (jump, rumba, two-layers, teapot-flat).
- **With the two-level networks the extrapolated start keeps the can and cup still**, the opposite of the released
  network: K = 10, 8 runs each, can > 30 mm/s / cup flying off at 2.3–3.7 m/s with the adaptive start (soft 1/8 / 4/8,
  stiff 3/8 / 0) and with the raise alone (soft 3/8 / 2/8, stiff 2/8 / 0); extrapolated alone 0 of 32, both 1 can of 32
  (stiff, 57 mm/s).

## Measurements (RTX 6000 Ada ≈ 4090-class; 3080 assumed ≈ half; dt = 1/300 unless noted)

`bench/step_time.py`: ms per step per scene and phase alone on GPU 1 (lock per A/B pair, foreign-process check),
with counts (iterations, detections, pairs); A/B of two trees (`--a-root/--b-root`) or overrides (`--b-set`),
alternated A B, B A, ratio with a 95 % interval; per run the end-of-run edge stretch and an ANOMALY flag (seconds at
> 3× the median step). Every scene runs to its end. Resolution (A vs A, 8 pairs): ±0.8–1.8 % per scene, phases
±1–3.5 %. Plain A B A B order gave false 1–2 % differences; absolute ms move ~2 % with host load: compare within one
invocation.

**Step-time baseline**, K = 15 (`--set solver.iterations=15`), code 7819a9b, released network, mean of 2 runs
(range), host load 52–73 of 120 threads. Detections per step, candidate pairs, largest edge stretch at the end.

| scene (verts) | ms per step | × rt | phases | detections | pairs | stretch |
|---|---|---|---|---|---|---|
| sphere (13.0K) | 2.11 (2.10–2.11) | 1.58 | landing 2.35, turning 2.25, rest 2.02 | 0.86 | 163K | 1.15 |
| crumple (3.7K) | 1.50 (1.49–1.50) | 2.22 | free 1.44, squeeze 1.57, rest 1.43 | 0.12 | 25K | 1.09 |
| trampoline (5.8K) | 1.62 (1.62–1.62) | 2.05 | impact 1.71, rest 1.58 | 0.90 | 12K | 1.17 |
| rigid-trampoline (4.4K) | 2.98 (2.83–3.13) | 1.12 | impact 3.15, rest 2.84 | 0.72 | 3.4K | 1.14 |
| jelly (5.8K), to 2.8 s | 1.54 (1.52–1.56) | 2.16 | impact 1.59, rest 1.50 | 1.23 | 16K | 1.09 |
| cup (1.7K) | 1.62 (1.60–1.64) | 2.06 | | 0.23 | 2.0K | 1.08 |
| can (5.4K) | 1.42 (1.42–1.42) | 2.35 | | 0.10 | 338K | 1.13 |
| squishy-ball (76.3K) | 7.00 (6.99–7.00) | 0.48 | | 1.03 | 2.3M | 1.70 |
| breakdancing (14.0K), co-sim | 4.79 (4.76–4.82) | 0.70 | first 8 s 4.15, last 7.4 s 4.81 | 1.49 | 4.6M | 1.63 |
| basketball (21.0K), co-sim | 6.13 (6.09–6.18) | 0.54 | | 1.48 | 5.8M | 1.74 |
| kick (30.5K), co-sim | 10.07 (10.00–10.14) | 0.33 | | 1.47 | 12M | 2.15 |
| ballet (20.8K) | 2.69 (2.69–2.69) | 1.24 | | 2.04 | 146K | 2.57 |
| rumba (15.7K) | 2.26 (2.26–2.26) | 1.47 | | 1.55 | 214K | 1.42 |
| jump (8.4K) | 1.74 (1.73–1.74) | 1.92 | | 1.27 | 166K | 1.24 |
| two-layers (23.1K) | 2.87 (2.87–2.87) | 1.16 | | 1.38 | 618K | 1.37 |
| franka (6.4K) | 2.00 (1.99–2.01) | 1.67 | | 0.16 | 311K | 1.28 |
| twist (2.5K), dt 1/600 | 1.68 (1.66–1.69) | 0.99 | | 1.23 | 12K | 3.09 |
| teapot-flat (1.5K), dt 1/120 | 0.71 (0.70–0.72) | 11.7 | | 0 | 0 | 1.00 |
| teapot-random (1.5K) | 0.68 (0.67–0.69) | 4.9 | | 0 | 0 | NaN at K = 15 (fine at its own 30) |
| beam-mass-ratio (153), dt 1/120 | 0.71 (0.71–0.71) | 11.7 | | 0 | 0 | 1.02 |
| beam-stiffness-ratio (153), dt 1/120 | 0.70 (0.69–0.71) | 11.9 | | 0 | 0 | 2.41 |

At the scenes' own K: ballet 1.43 ms (K = 5), rumba 1.07 (5), jump 0.87 (5), two-layers 1.39 (5), franka 0.82 (5),
basketball 7.33 (20), kick 19.4 (40), teapot-random 1.28 (30), beam-mass-ratio 0.59 (12, extrapolated; its row
above needs `--set solver.initialization=adaptive` to re-measure). Since this table: `filter_rings: 1` in the base config
(+0–4 % on plain-solver scenes, +8–14 % on two-layers / breakdancing / basketball, "Self-contact"); the two-level
network +3–7 % (+11–12 % with tets, "Two-level network"); `solver.scale_raise` 6 against 0: +0–1.2 %.

K = 8 (a9aaa29): sphere 1.32 ms, crumple 0.93, trampoline 0.93, rigid-trampoline 2.14. Per iteration: sphere 107 µs,
trampoline 97, crumple 80, rigid-trampoline ~70; the rest of a step (walk, detections, collider query, host) is
~0.29 ms crumple, ~0.46 sphere. So **a network as good at K = 8 as today's at 15 buys 1.6–1.7× on plain scenes**,
1.4× breakdancing, 1.2× rigid-trampoline — not 15/8.

Where the time goes:
- Small scenes are bound by a fixed ~70–85 µs per iteration: each kernel's serial depth, not launch latency (17
  kernels at ~1 µs each in the graph; merging has ≤ 3 % to give). Above ~15K vertices ~10 ns per vertex per
  iteration. Per stage [µs] gradient / network / DAT / rest: crumple 20 / 29 / 15 / 8, sphere 64 / 36 / 65 / 0,
  two-layers 42 / 55 / 27 / 7, squishy-ball 98 / 167 / 38 / 94. Network tile size and warps are at their optimum.
- Re-detection: due once a vertex would leave the DAT ball; ~60 µs each (~115 sphere), mostly on the walk while
  bodies move fast. The walk-ahead cut detections 35–40 % (sphere 0.962, trampoline 0.971 of the step).
  `solver.query_radius` trades detections against pairs; scene configs sit at their optimum except breakdancing
  (none set: base 2 cm, ~330 pairs per vertex). Graph counters: `IterationGraph.last_status[DETECTED]` (walk),
  `[DETECTED + 1]` (iterations), `[SPENT]` (iterations run). Rejected: a wider detection margin.
- **The walk-ahead tears breakdancing under `DeformableBody`** (7 of 8 runs, at ~32 s where an arm sweeps over the
  garment and the body overlaps itself; ~200 body vertices left behind; the tail then runs 25–85 ms per step).
  Unexplained (re-detecting at the vertices after the walk still tore 3 of 4). So `DeformableBody` detects at the
  vertices: ~5 % slower on breakdancing, ~10 % on basketball.
- Rigid coupling ~+0.8 ms per step, mostly from one step per call. Peak VRAM ≤ 5 GB (older measurements).

DAT on every 2nd / 3rd / last iteration (tried, removed): no crossings, but garments ×1.1–1.5 worse and ≤ 2 %
faster; how often DAT cuts: `bench/dat_audit.py`; see `out/ext/ac9-experiments.md`.

Early exit (`solver.tolerance` [m], default 0 = off; plain solver, graph path): a step stops once the largest update
is below it, unless a gradient jumped. 2e-7: a resting drape runs ~5 iterations (2× faster), rests at 0.03 vs
0.01 mm/s; 5e-7 under-solves. Not a default.

Shape retention (mean |dihedral| after release, plastic vs elastic): crumple 0.25 vs 0.00, cup 0.14 vs 0.006; the can
keeps 6.8 of 12 cm (crushed to 4.5). Mixed scenes: no body vertex crosses the cloth (clearance ≥ 1.03 mm at 2 mm).
newton-neural PR (reference only): matched 5-layer sphere 4.8–7.1 ms/step vs 2.7 here; inference-only. Not used.

## Known open defects

- The defects of whole-body motion below are those of the default; `solver.rigid_step` (opt-in) removes or
  reduces them at +9–14 % per step, and has defects of its own ("Rigid-motion step": with the adaptive start a
  soft sheet resting on its contacts gets edges stretched for moments, and one cup of 40 is thrown; closing
  contacts and garments are solved worse; the released network's can is slower to rest at K ≤ 8).
- The released `can` runs away along the ground: with the extrapolated start; with the candidate two-level network
  at K = 15–30 (seed 1 up to 1.2 m/s, seed 2 marginal) and at K = 5 in every run. Two-level networks with the
  adaptive start at K = 10: the can and the cup take off ("The full stack in the scenes"). (Rigid step: the
  can none; the cup 1 of 40, with edges stretched for moments in 10 of 40.)
- `rigid-trampoline` with the soft-recipe two-level network: MuJoCo bodies rebound above their drop height in 1–3 of
  8 runs with any start / raise; with the stack a capsule was launched 0.84 m, MuJoCo diverged (2 of 20). Not seen
  with the released network nor the stiff-recipe one (4 runs). Energy through the one-step-late coupling; unexplained.
- Stack (two-level + extrapolated) on `sphere`: a sheet of the 5-layer stack does not come to rest (2 of 4 runs);
  on `squishy-ball` the tentacles never settle (extrapolated start). Rigid step: both unchanged.
  `teapot-random` diverges at K ≤ 12 for any network and start.
- Stiff pinned cloth gains energy (step scale climbs to its DAT bound): the stiff swing fails for every network to
  K = 60; worse under BDF2. tri_ke 1000–3000: free cloth is 35–90 % slow at K = 15 for want of its rigid motion
  (rigid step: within 3 % from K = 8, two-level networks without energy gain at K = 15), cloth in contact is not
  reachable by any coarse oracle.
- Step-scale stall at the floor for depth-2 networks (also trained with the barrier).
- First step after rest is under-solved by default (the scale climbs back at +1 per iteration; two-level worse);
  `solver.scale_raise` fixes it but is opt-in: single landing / sliding cases get worse at K ≤ 8.
- Barrier gaps: collider edges/corners between cloth vertices unless `solver.barrier_pairs` (opt-in: it stretches
  cloth in `franka`'s grasp, and the plate without friction gains energy); cloth stretched beyond 2× is let go
  either way; concave single meshes, open meshes; nothing of it in the co-sim solvers.
- `kick` (on rings 2) crosses one ring apart through its seams; on 1 seam edges stay stretched. `rest_exclusion_radius`
  opens holes wherever a rest shape has parts close together.
- Rest: turntable creep, deep stacks at K = 15, a sheet on a fully pinned sheet, balls rolling on the trampoline /
  off jelly's slab; the stick table does not grow when full.
- Walk-ahead tears breakdancing under `DeformableBody` (unexplained; disabled there).
- `teapot-random` diverges at K = 15 (fine at its 30); stiff bending (edge_ke ≥ 0.1) and plates do not converge.
- Co-sim solvers lack plasticity flow, static friction, the barrier, the extrapolated start, BDF2 and grab.
- float32 absolute positions; `lame_shift: false` scenes are a different material; legacy bending on upstream scenes.
