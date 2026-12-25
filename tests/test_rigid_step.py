"""Rigid-motion step (`solver.rigid_step`, `nedo/solver/rigid_step.py`): a rigid displacement is solved in one
step within what the pins leave; a free spinning sheet keeps the momenta and the energy of the converged solve at
8 iterations; graph and eager paths agree; a sheet lying on the ground stays there; parts in contact, and a
body between two colliders, take no step.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_rigid_step.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import model_dynamics as md  # Case: the engine on a bare sheet; Reference: its energy in float64

N = 21  # 0.3 m sheet, 1.5 cm cells
ON = ("solver.rigid_step=true",)


def _sheet(pins=None, velocity=None, gravity=md.TINY_G):
    rest, faces = md.grid(N, N, md.SIDE, md.SIDE, origin=(-md.SIDE / 2, 0, -md.SIDE / 2))
    mask = None
    if pins is not None:
        mask = np.zeros(N * N, dtype=bool)
        mask[pins] = True
    return md.Case(rest, faces, rest, np.zeros_like(rest) if velocity is None else velocity(rest), pins=mask,
                   gravity=gravity)


def _rotation(axis, angle):
    axis = torch.tensor(axis, dtype=torch.float64)
    axis = axis / axis.norm()
    k = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def test_rigid_displacement_in_one_step():
    """The sheet in its rest shape, pulled by inertia alone towards a rigidly displaced copy of itself: one rigid
    step lands on the copy (to the third order of the angle) and predicts a zero gradient there. Free: any
    displacement; one pin: any turn about it; a line of pins: the turn about the line; pins that span a plane:
    no body, nothing moves. (A step is cut to the DAT ball, 2.1 mm here: the displacements stay below.)"""
    angle = 0.002
    cases = {"free": (None, (1.0, 2.0, 0.5), (0.3, -0.2, 0.1)),
             "one pin": ([0], (1.0, 2.0, 0.5), None),
             "line of pins": (list(range(N)), None, None),
             "three pins": ([0, N - 1, N * (N - 1)], (0.0, 1.0, 0.0), None)}
    for name, (pins, axis, shift) in cases.items():
        sim = _sheet(pins).simulation(1, overrides=ON)
        solver, x = sim.solver, sim.state.positions
        rigid = solver.rigid()
        pinned = sim.model.pinned
        pivot = x[pinned][0].double() if pins else x.double().mean(0)
        if axis is None:  # along the pins
            axis = (x[pinned][-1] - x[pinned][0]).tolist()
        target = (x.double() - pivot) @ _rotation(axis, angle).T.to(x.device) + pivot
        if shift is not None:
            target = target + 1e-3 * torch.tensor(shift, dtype=torch.float64, device=x.device)
        target = target.float()
        gradient = solver.energy.gradient(x, target, x, None, cloth_pairs=None)
        moved = rigid(x, gradient)
        if name == "three pins":
            assert rigid.count == 0 and torch.equal(moved, x)
            continue
        assert rigid.count == 1 and rigid.kind.tolist() == [{"free": 0, "one pin": 1, "line of pins": 2}[name]]
        free = ~pinned
        assert float((target - x)[free].abs().max()) > 2e-4  # the displacement asked for
        error = float((moved - target)[free].abs().max())
        assert error < 5e-7, (name, error)
        assert torch.equal(moved[pinned], x[pinned])
        # the predicted gradient, as a displacement under inertia alone
        left = gradient[free] * sim.model.config.dt ** 2 / sim.model.vertex_mass[free, None]
        assert float(left.abs().max()) < 5e-7, (name, float(left.abs().max()))


def _spin(rest):
    return np.array([0.5, 0.2, 0.3]) + 10.0 * np.stack((rest[:, 2], 0 * rest[:, 0], -rest[:, 0]), 1)


def test_spinning_sheet_momentum_and_energy():
    """A free sheet spinning in its plane at 10 rad/s while it travels, 1 s at 8 iterations. With the rigid step
    its angular momentum decays as implicit Euler's does for a rigid body (to 0.775; without, 0.77-0.80), its
    linear momentum stays (without: off by 60-110 mm/s), and its energy never rises."""
    case = _sheet(velocity=_spin)
    xs, vs = case.engine(8, 300, overrides=ON)
    reference = case.reference()
    mass = reference.mass.numpy()
    spin = md._spin(mass, (xs, vs))[0]
    expected = md._euler_rigid_spin(10.0, md.DT, 300)[0]
    assert abs(spin[-1] / spin[0] - expected) < 0.004, (spin[-1] / spin[0], expected)
    drift = np.linalg.norm(md.centre(mass, vs[-1]) - np.array([0.5, 0.2, 0.3]))
    assert drift < 5e-3, drift
    energy = reference.energy(xs, vs)
    rises, largest = md.energy_rises(energy, energy[0])
    assert rises == 0, (rises, largest)


def test_graph_matches_eager():
    """The captured step graph and the eager path take the same steps, which differ from the steps without the
    option: two steps of one iteration each (the end-of-step projection in both) and one step of 8 iterations,
    to the solver's repeat noise (two graph runs differ by 0.6 um after one step of 8 iterations, 60 um after
    10 steps; without the option 3 and 270)."""
    case = _sheet(velocity=_spin)
    for K, steps, bound in ((1, 2, 2e-6), (8, 1, 5e-6)):
        runs = {name: case.engine(K, steps, overrides=overrides)[0][-1]
                for name, overrides in (("graph", ON), ("eager", (*ON, "solver.cuda_graph=false")), ("off", ()))}
        apart = np.abs(runs["graph"] - runs["eager"]).max()  # measured 0-0.3 and 0.6 um
        assert apart < bound, (K, apart)
        assert np.abs(runs["graph"] - runs["off"]).max() > 1e-4, K  # 0.12-1.4 mm


def test_sheet_on_the_ground_stays():
    """A free sheet laid on the ground (a collider): its contacts hold it, in the rigid step's matrix too. With
    inertia alone as the matrix a resting body is thrown about (a cup at rest left at 11-14 m/s)."""
    from infer import Simulation, load_plan_and_scene

    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", torch.device("cuda"), [
        "scene.balls=[]", "scene.resolution=21", "scene.sheet_height=0.004", "solver.iterations=8", *ON])
    sim = Simulation(plan, config, scene, md.WEIGHTS)
    assert sim.solver.rigid().count == 1
    sim.advance(300)
    y = sim.state.positions[:, 1]
    assert 0.0 < float(y.min()) and float(y.max()) < 0.003, (float(y.min()), float(y.max()))
    speed = float(sim.state.velocity.norm(dim=1).max())
    assert speed < 1e-3, speed
    anchor = sim.solver.rigid().anchor  # the ground holds every vertex along its normal, and by friction across
    assert float(anchor[:, 1, 1].min()) > 0.0 and float(anchor[:, 0, 0].min()) > 0.0


def test_body_between_colliders_takes_no_step():
    """A body in contact with more than one collider takes no rigid step: the sheet on the ground does (every
    vertex in contact with collider 0), and no longer once one of its vertices is in contact with a second.
    (With the step, one vertex pressed by a wall moved the whole of `crumple`'s sheet, the network put it back,
    and the two went on for as many iterations as there were: edges at 2-6 rest lengths in 12 of 32 runs.)"""
    from infer import Simulation, load_plan_and_scene

    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", torch.device("cuda"), [
        "scene.balls=[]", "scene.resolution=21", "scene.sheet_height=0.004", "solver.iterations=8", *ON])
    sim = Simulation(plan, config, scene, md.WEIGHTS)
    sim.advance(60)
    rigid, x = sim.solver.rigid(), sim.state.positions
    push = torch.zeros_like(x)
    push[:, 0] = 1e-4
    assert torch.equal(rigid.colliders, torch.zeros_like(rigid.colliders))
    assert float((rigid(x, push.clone()) - x).norm(dim=1).max()) > 1e-6
    rigid.colliders[7, 1] = 1.0
    assert torch.equal(rigid(x, push.clone()), x)
    free = _sheet().simulation(1, overrides=ON)  # no collider: (1e9, -1) after a gradient
    free.advance(1)
    assert free.solver.rigid().colliders[:, 1].max() < 0.0


def test_parts_in_contact_take_no_step():
    """Two sheets 1.5 mm apart (inside the contact radius): each is a body under the other's load (`pairs`), so
    neither takes a rigid step; a mesh of one part keeps no `pairs`."""
    rest, faces = md.grid(N, N, md.SIDE, md.SIDE, origin=(-md.SIDE / 2, 0, -md.SIDE / 2))
    both = np.concatenate((rest, rest + np.array([0.0, 0.0015, 0.0])))
    case = md.Case(both, np.concatenate((faces, faces + len(rest))), both, np.zeros_like(both), gravity=md.TINY_G)
    sim = case.simulation(8, overrides=ON)
    rigid = sim.solver.rigid()
    assert rigid.count == 2 and int(rigid.part.max()) == 1
    sim.advance(1)
    assert float(sim.state.velocity.norm(dim=1).max()) < 0.5  # they part gently
    for body in range(2):  # the loads of the step's last gradient
        assert float(rigid.pairs[rigid.body == body].sum()) > 0.0, body
    x, force = sim.state.positions, torch.randn_like(sim.state.positions)
    assert torch.equal(rigid(x, force.clone()), x)
    rigid.pairs.zero_()
    assert float((rigid(x, force.clone()) - x).norm(dim=1).max()) > 1e-6
    assert _sheet().simulation(1, overrides=ON).solver.rigid().pairs.numel() == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
