# Plan

Intent: a physically plausible, real-time (small scenes, 3080) simulator built on NeDO, covering what the paper
shows but the released code doesn't. In scope: crumpling/plasticity, soft bodies, rigid bodies interacting with
deformables. Out of scope for now: glass shatter. Tearing: low priority.

Base decided: the standalone NeDO code, vendored at the repo root. Rigid bodies via MuJoCo (CPU, `mujoco-core`)
coupled through contact. Newton PR not used.

Where things stand:
- Engine: plasticity, cloth + tets, MuJoCo coupling, static friction and damping, collider barrier, self-contact
  rings, opt-in BDF2, opt-in extrapolated start, viewer. Most of it is plain-solver only (not the co-sim solvers).
- Tools: `bench/step_time.py` (timing alone on the GPU, ±1–2 %), `bench/eval_network.py` (one-step accuracy against
  converged steps + behaviour checks + stall check, compared against measured noise; frozen rings 2 by default,
  the scenes' rings 1 on request). See CODE.md.
- Network: the default is still the released 2026-12-08. Two two-level networks trained on the solver we run
  (barrier + stick + damping; no DAT, rings 2) are confirmed, without stall: the stiff recipe (4 seeds, best on
  tri_ke 100–300) and the soft recipe (2 seeds, best on the scenes' soft cloth). With the extrapolated start and
  `solver.scale_raise` on top ("the stack") the one-step score matches released K = 15 at K ≈ 9–10.
  In the example scenes (`out/eval/stack-scenes-report.md`) the stack with the soft network is as good or better
  and 1.1–2.2× faster in 9 of 19 plain-solver scenes (can, cup, beams, jelly, swing-stiff, crumple, trampoline,
  twist); not in sphere (a layer keeps sliding), rigid-trampoline (energy through the MuJoCo coupling), squishy-ball,
  teapot-random, nor the six K = 5 scenes.
  Those 9 scenes now run it (`checkpoints/2026-12-23-coarse.pt`, tracked; scene YAML `weights` + `with_weights`).
  The repo lives at the owner's personal account (`xl0/nedo-experiments`).
- The aim behind the network work: K = 8 as good as today's K = 15, worth 1.6–1.7× per step on plain scenes.

## TODO (in priority order)

- [ ] **Decide the default network.** Measure the candidate's step time alone on GPU 1 at the K that matches the
  plain K = 15 error (estimated 0.91–0.95× on "all", slower on soft cloth). Open: the can at K = 15–30 (seed 1);
  seeds 3–4 (stall rate); soft-recipe two-level on the real solver (`train_coarse_1m_solver.yaml`: is the stiff
  recipe needed?); 8-edge coarse nodes (`train_coarse8_stiff_1m_solver.yaml`: cheaper coarse graph). In scenes
  (CODE.md "Stiffer fabric in scenes") it makes tri_ke 100 good at K = 15 and 300 usable, where the released network
  gains energy, over-stretches or tears; step times of those scenes pending (GPU 1). In the example scenes the full
  stack (soft-recipe two-level + extrapolated start + raise) is as good and 1.1–2.2× faster in 9 of 19 (CODE.md "The
  full stack in the scenes"); their YAMLs are a separate commit, needing the network shipped to `checkpoints/`.
  Open before more scenes: sphere's stacked layer that does not rest, rigid-trampoline's energy gain through the
  MuJoCo coupling with the soft network, squishy-ball's flicker with the extrapolated start; the K = 5 scenes gain
  only accuracy.
- [ ] **First step after rest**: the cause is the controller's +1 per iteration (3–5 of a step's iterations spent
  climbing), fixed engine-side by the opt-in secant raise `solver.scale_raise: 6` (CODE.md "Step scale after
  rest"): kick rows ×0.3–0.9 for all three networks (two-level soft kick ×0.05–0.12 at K ≥ 15), "all" ×0.73–0.94,
  rest and stall unchanged. Not the default: one step row per network gets 6–26 % worse beyond noise at K = 5–8
  (a raise that overshoots is not repaired in so few iterations: 5-sheet impact, first touch, 40° slide); nothing
  worse at K ≥ 15. Decide: default on, or per scene at K ≥ 15; or bound the raise where DAT shortened the last move.
- [ ] **Rigid-motion step** (`solver.rigid_step`, built, opt-in; CODE.md "Rigid-motion step"): each body's rigid
  motion solved in closed form every iteration, collider contact and friction in its 6 × 6 matrix; a body
  touching another part, or more than one collider, takes no step. It makes the stiff swing's period right at
  K = 8 for every network (tri_ke 300–3000), free bodies keep their momenta, the slide is exact at K = 5, the
  can and the cup stay put. The stretch peaks of crushed cloth are understood (`out/model/rigid-step-2.md`):
  the collider's inside test (fixed), a body held between colliders (fixed), and a soft sheet resting on its
  contacts under the adaptive start. Left to decide and do:
  - The last of those: `crumple` 8 of 96 runs, `cup` 10 of 40 (one thrown), `can` 1 of 72, adaptive start;
    with the scenes' own settings `crumple` and `cup` 0 of 96 / 64, `can` 1 of 48. The step and the network
    undo each other in a nearly free rigid motion of a held body (the cup turning in its ring). Not solved.
  - A contact's few vertices move the whole body (soft cloth closing a contact × 1.1–4, garments × 1.2–1.6 at
    low K). Keeping what a vertex's contacts answer out of the body's force cures both and the cup, at the
    price of half the gain on sliding cloth at K ≤ 8 and a can that rests worse: tried, not kept; decide.
  - Which scenes get it (+9–14 % per step). `swing-stiff`: period right at K = 10, less damped. `can`: rests
    15–90× quieter, 1 run of 48 with a stretched edge. Elsewhere no gain or not clean; nowhere fewer iterations.
  - Cost: the move could ride in the network's first and last kernels (one launch less, the fused path only).
  - Bodies in mutual contact (stacks, a sheet under a ball) get nothing: a coupled solve over them would be
    the next step if stacks matter (solving each against the others where they are overshoots).
  - The stiff swing is still less damped than converged (sway +19–24 % at tri_ke 3000): the next-softest modes
    (uniform strain, long shear waves) are not rigid and have no closed form.
  - Not checked: garments with attachments, BDF2, the viewer's grab, `solver.tolerance` with it.
- [ ] **What the network still gets wrong**, any architecture: the stiff swing (energy gain to K = 60); K = 5 (can,
  slide); tri_ke 1000–3000 (free cloth: its rigid motion, above; in contact no coarse oracle reaches it; a
  third network level, ~16 edges, was built and dropped: it does not learn the solve); stiff folds at rest
  plateau at ~1 vertex weight. Depth 2 stalls at the step-scale floor even trained with the barrier, and also
  when trained from scratch with a straight-through floor and episodes started at the floor
  (`train-1m-d2-floorfix*`, slide still zero at K ≥ 8): dropped.
  DAT and the walk in training (`train.dat`) and inference's ring filter in training (`filter_rings: 1`): both
  tried, both negative (CODE.md) — train with barrier + stick + damping, rings 2, no DAT.
  Not built: plasticity and tets in training. Training data of our own.
- [ ] Defect (`solver.barrier_pairs`): a 1 kg plate dropped on a pinned sheet gets a sheet vertex above its
  bottom face in 10 of 150 runs and goes through in 3 (the same before the rigid-step merge); the sheet is
  stretched past 2× there and let go. The test asserts the 0.2 kg plate only.
- [ ] **Contact gaps** (CODE.md "Collider barrier", "Self-contact"): collider edges and corners can be held
  (`solver.barrier_pairs`, opt-in; on in `ballet`, `rigid-trampoline`; thin rod, blade, cube corner, 0.2 kg
  plate pass), but cloth stretched beyond 2× is still let go, so dancers' hands still cut through skirts for moments
  (the cloth around a fast hand does not follow at K = 5: a solver limit, not a contact one). To make it the
  default: `franka` must not stretch more with it (what is left after the fixes: unknown; start from putting cut
  pairs back, and from pairs of two components on one edge); the plate without friction gains energy; step time
  alone on a GPU; then rebuild the eval's states. After that: concave single-mesh colliders, open meshes, pairs in
  the co-sim solvers, a proof for pairs (collider edges in DAT as `JointBody` has).
  Barrier cost (one of its two per-iteration kernels could move into DAT's first). Self-crossings: base config on
  `filter_rings: 1` (the eval's crossings check guards it; the step score runs on 1 with
  `--set solver.filter_rings=1`, rankings as on the frozen rings 2); open: kick (on 2), step time of the switch
  alone on GPU 1, `rest_exclusion_radius` limited to near neighbours. Training on 1
  (`train_coarse_stiff_1m_solver_dat_r1.yaml`) is worse than its rings-2 twin also scored on 1: keep training on 2.
- [ ] **Model validity**: realistic (10–1000× stiffer) fabric: the candidate covers tri_ke ≤ 300 at K = 15 (if it
  becomes the default, stiffen the example scenes; `swing-stiff` exists), beyond that see the rigid-motion
  correction; garments at tri_ke 3000 tear at any K (contact, not looked into); stiff bending and
  plates; per-vertex contact penalty; `lame_shift: false` scenes; float32 absolute positions; unstructured meshes
  for isotropic bending.
- [ ] **Rest**: collider contact under rotation (turntable creep); deep stacks at K = 15; a sheet on a fully pinned
  sheet at K = 15; stick table growth; stick in the co-sim solvers; vertex-aligned stacks tunnel while landing.
- [ ] **Extrapolated start as default**: needs a start that keeps the velocity of modes the solve barely moves
  (or a network trained with it); then co-sim solvers. Per scene today only `beam-mass-ratio` uses it.
- [x] Coarse pre-step (ac9 idea 2): a probed move + turn coarse correction once per step works (×2–4 over the 1M
  network) but adds only ×1.3–2.5 to the two-level candidate and saves 1–3 iterations in contact, less than its
  rebuild and per-step cost: not built (out/ext/ac9-experiments.md). Revisit only with cheap Hessian blocks and
  for free stiff cloth.
- [x] DAT on every 2nd / 3rd / last iteration: no crossings, but garments ×1.1–1.5 worse and ≤ 2 % faster; see
  out/ext/ac9-experiments.md.
- [ ] **Speed**: time on an actual 3080; per-scene dt / K budgets (lower K with the default start not looked at per
  scene); ~1 detection per step remains while bodies move fast; why the walk-ahead tears breakdancing's garment,
  then `DeformableBody` could have it back (5–10 %); breakdancing has no tuned `query_radius`; MuJoCo coupling
  costs 0.8 ms per step (one step per call).
- [ ] **BDF2 as default**: the stiff-membrane energy gain (retrained network), K ≥ 30 for clean rest, mixed scenes
  need tet damping 0.003; co-sim solvers and training.
- [ ] Smaller follow-ups: plasticity in `DeformableBody`, in-plane plasticity if springback is too strong; viewer
  hands-on test by a human, grab on co-sim scenes; articulated / actuated MuJoCo models (robot handling cloth),
  dragging rigid bodies in the viewer, stiff stacks; optimizer groups on upstream's multi-body scenes.
- [ ] Tearing (cut edge on stretch threshold; topology rebuild + graph recapture).
- [ ] Housekeeping once no job uses the old env: make `.venv-sa` the `.venv` here and retire `.cache/wt-trainexp`.

Done (details in CODE.md): elastoplastic bending; viewer; cloth + tets with optimizer groups; MuJoCo coupling;
static friction and damping; resolution-independent bending; BDF2 (opt-in); collider barrier; self-crossing fix on
sphere and ballet; exact speedups (shared group launches, walk-ahead, early exit opt-in); trustworthy timing and
evaluation tools; 1M recipe reproduces the release (recipe variants and 2M closed); two-level network with fused
kernels; training on the solver we run.
