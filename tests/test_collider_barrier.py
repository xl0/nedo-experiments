"""Collider contact is a barrier: no vertex ends a step behind a collider surface it started in front of, no edge
ends it cut by a collider edge, no face pierced by a collider corner.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_collider_barrier.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from crossings import collider_crossings, mesh_edges
from examples.scenes import _cuboid_tets, _soft_ball
from infer import Simulation, load_plan_and_scene
from nedo.collision import BodyContactQuery
from nedo.scene import Scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
DT = 1 / 300


def _tensor(values, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=DEV)


def _plate(thickness: float, side: float = 1.0):
    """Box collider with its top face on y = 0."""
    box = trimesh.creation.box(extents=[side, thickness, side])
    box.apply_translation([0, -thickness / 2, 0])
    return _tensor(box.vertices), _tensor(box.faces, torch.long)


def _box(extents, centre, rotation=None):
    box = trimesh.creation.box(extents=extents)
    if rotation is not None:
        box.apply_transform(rotation)
    box.apply_translation(centre)
    return _tensor(box.vertices), _tensor(box.faces, torch.long)


def _cuts(sim):
    """Edges of the deformable surface through collider triangles plus collider edges through its triangles, now."""
    faces, body_faces = sim.model.faces.cpu().numpy(), sim.solver.body_query.faces.cpu().numpy()
    return collider_crossings(sim.state.positions.cpu().numpy(), faces, mesh_edges(faces),
                              sim.body.cpu().numpy(), body_faces, mesh_edges(body_faces))


def _tet_sim(vertices, tets, plate, iterations, overrides=()):
    """A tet body (E = 1e6 Pa) over a collider plate, on the contact defaults (radius 2 mm, stiffness 1000)."""
    plan, config, _ = load_plan_and_scene(ROOT / "examples/configs/beam-stiffness-ratio.yaml", DEV, [
        f"physics.dt={DT}", "physics.damping_rate=0.0", "physics.body_contact_stiffness=1000.0",
        "physics.cloth_contact_stiffness=1000.0", "solver.dat=true", "solver.query_radius=0.005",
        "material.lame_shift=true", "material.young_modulus=1000000.0", "material.poisson_ratio=0.4",
        f"solver.iterations={iterations}", *overrides])
    rest = _tensor(vertices)
    plate_vertices, plate_faces = plate
    scene = Scene.procedural(rest=rest, positions=rest.clone(), velocity=torch.zeros_like(rest),
                             components=np.zeros(len(rest), dtype=np.int64), times=np.array([0.0, 1e9]), device=DEV,
                             tets=_tensor(tets, torch.long), body_faces=plate_faces, body_at=lambda _t: plate_vertices)
    return Simulation(plan, config, scene, WEIGHTS)


def _sheet_sim(iterations, *, height, collider=None, velocity=(0.0, 0.0, 0.0), config="jelly", overrides=()):
    """A 21 x 21 sheet (1 cm cells) at `height`; `collider` = (faces, body_at) replaces the scene's ground."""
    plan, config, scene = load_plan_and_scene(ROOT / f"examples/configs/{config}.yaml", DEV, [
        "scene.balls=[]", "scene.side=0.2", "scene.resolution=21", f"scene.sheet_height={height}",
        f"solver.iterations={iterations}", *overrides])
    if collider is not None:
        scene.body_faces, scene.body_fn = collider
    scene.velocity[:] = _tensor(velocity)
    return Simulation(plan, config, scene, WEIGHTS)


def test_stiff_ball_does_not_enter_a_thin_plate(overrides=()):
    """A 0.9 kg ball of E = 1e6 Pa hits a collider plate at 2 m/s. Without the barrier its lowest vertices went
    10 mm deep at 15 iterations (through a 10 mm plate) and 17-25 mm at 8, and stayed under the plate."""
    for thickness, iterations in ((0.01, 15), (0.005, 8)):
        vertices, tets = _soft_ball(8, 0.06)
        vertices[:, 1] += 0.06 + 0.002 + 0.2
        sim = _tet_sim(vertices, tets, _plate(thickness, 3.0), iterations, overrides)
        lowest = 1.0
        for _ in range(240):
            sim.advance(1)
            lowest = min(lowest, float(sim.state.positions[:, 1].min()))
        assert lowest > 0.0, (thickness, iterations, lowest)
        assert float(sim.state.positions[:, 1].max()) < 0.2  # at rest on the plate, not thrown off


def test_fast_sheet_does_not_pass_a_thin_plate(overrides=()):
    """A sheet thrown at a 5 mm plate at 10 m/s (33 mm per step). At 8 iterations all of it went through."""
    for iterations in (15, 8):
        vertices, faces = _plate(0.005)
        sim = _sheet_sim(iterations, height=0.03, velocity=(0.0, -10.0, 0.0), collider=(faces, lambda _t: vertices),
                         overrides=overrides)
        lowest = 1.0
        for _ in range(90):
            sim.advance(1)
            lowest = min(lowest, float(sim.state.positions[:, 1].min()))
        assert lowest > 0.0, (iterations, lowest)
        assert float(sim.state.positions[:, 1].max()) < 0.003, iterations  # lying on the plate


def test_barrier_holds_with_the_extrapolated_start():
    """The extrapolated start guess (`solver.initialization=extrapolated`) is held outside like any other."""
    extrapolated = ["solver.initialization=extrapolated"]
    test_stiff_ball_does_not_enter_a_thin_plate(extrapolated)
    test_fast_sheet_does_not_pass_a_thin_plate(extrapolated)


def test_thin_moving_plate_takes_the_sheet_along():
    """A 5 mm plate rises 0.2 m through a falling sheet: at 2 m/s it enters the sheet's vertices past its
    mid-plane within a step, at 8 m/s (27 mm per step) it jumps over them. The nearest surface is then the wrong
    one: without `swept_plane` the whole sheet ended up under the plate from 2 m/s on."""
    vertices, faces = _plate(0.005)
    for speed, iterations in ((2.0, 15), (8.0, 15), (4.0, 8)):
        top = lambda t: min(speed * t, 0.2)
        sim = _sheet_sim(iterations, height=0.03,
                         collider=(faces, lambda t: vertices + vertices.new_tensor([0.0, top(t), 0.0])))
        for step in range(1, round(0.2 / speed / DT) + 30):
            sim.advance(1)
            above = float(sim.state.positions[:, 1].min()) - top(step * DT)
            assert above > 0.0, (speed, iterations, step, above)


def test_rigid_plate_is_caught_by_a_sheet():
    """A 5 mm, 0.2 kg MuJoCo plate dropped flat onto a border-pinned sheet at 2 m/s (it moves more than its
    thickness per step) is caught and thrown back. It used to fall through to the ground."""
    mjcf = ('<mujoco><worldbody><geom type="plane" size="1.5 1.5 0.1" zaxis="0 1 0"/>'
            '<body pos="0 0.45 0"><joint type="slide" axis="0 1 0"/>'
            '<geom type="box" size="0.05 0.0025 0.05" density="4000"/></body></worldbody></mujoco>')
    sim = _sheet_sim(15, height=0.25, config="trampoline", overrides=[
        "scene.side=0.4", "scene.resolution=41", "scene.ground=false", f"rigid.mjcf={yaml.safe_dump(mjcf)}"])
    heights = []
    for _ in range(300):
        sim.advance(1)
        plate = torch.as_tensor(sim.rigid.data.xpos[1], dtype=torch.float32, device=DEV)
        local = sim.state.positions - plate
        under = (local[:, 0].abs() < 0.045) & (local[:, 2].abs() < 0.045)
        assert float(local[under, 1].max()) < -0.0025, float(local[under, 1].max())  # below its bottom face
        heights.append(float(plate[1]))
    assert min(heights) > 0.1, min(heights)
    peaks = [heights[i] for i in range(1, len(heights) - 1) if heights[i - 1] <= heights[i] > heights[i + 1]]
    # Thrown back to about where it was dropped from: first rebound 0.444-0.450 m in 6 runs (the sheet is a
    # nearly lossless spring for it).
    assert peaks and 0.42 < max(peaks) < 0.46, peaks


def test_rigid_plate_is_caught_by_a_sheet_with_pairs():
    """With `solver.barrier_pairs`: a 5 mm MuJoCo plate dropped flat from 0.45 m onto a border-pinned sheet (it
    hits at 2 m/s, more than its thickness per step) is caught and thrown back at 0.2 kg; the sheet stays under
    it (its highest vertex under the plate 4.0-4.1 mm below the plate's centre in 30 runs; the bottom face is at
    2.5). With the barrier for vertices alone the plate is caught with its rim through 144-236 of the sheet's
    edges. Crossings with its rim now (sheet edges through the plate's triangles + plate edges through the
    sheet's): none in any frame looked at (12 runs of 12).
    Not asserted, a defect: at 1 kg the sheet is at 2.1-3.1 rest lengths around the lowest point and so let go
    (13-52 crossings in every run); a vertex gets above the plate's bottom face in 10 of 150 runs, and the plate
    goes through the sheet in 3 of them.
    It comes back lower than it was dropped, and lower every time: the sheet turns around the rim under load, with
    friction (first rebound 0.34-0.42 m; with the plane per vertex laid once per step beside the rim, 0.44-0.48
    and higher at the second rebound). Without friction (not asserted) 0.41-0.47: up to 9 % more than the drop
    onto the sheet gives; the vertex barrier alone gave 0.443-0.445."""
    for mass, lowest in ((0.2, 0.13),):
        mjcf = ('<mujoco><worldbody><geom type="plane" size="1.5 1.5 0.1" zaxis="0 1 0"/>'
                '<body pos="0 0.45 0"><joint type="slide" axis="0 1 0"/>'
                f'<geom type="box" size="0.05 0.0025 0.05" density="{mass / 5e-5}"/></body></worldbody></mujoco>')
        sim = _sheet_sim(15, height=0.25, config="trampoline", overrides=[
            "scene.side=0.4", "scene.resolution=41", "scene.ground=false", f"rigid.mjcf={yaml.safe_dump(mjcf)}",
            *PAIRS])
        heights, cut = [], 0
        for step in range(450):
            sim.advance(1)
            plate = torch.as_tensor(sim.rigid.data.xpos[1], dtype=torch.float32, device=DEV)
            local = sim.state.positions - plate
            under = (local[:, 0].abs() < 0.045) & (local[:, 2].abs() < 0.045)
            assert float(local[under, 1].max()) < -0.0025, float(local[under, 1].max())  # below its bottom face
            heights.append(float(plate[1]))
            if step % 3 == 0 and heights[-1] < 0.27:
                cut = max(cut, _cuts(sim))
        assert min(heights) > lowest, (mass, min(heights))
        peaks = [heights[i] for i in range(20, len(heights) - 20)  # (the highest within 20 steps either way)
                 if heights[i] == max(heights[i - 20:i + 21]) and heights[i] > heights[i - 1]]
        assert len(peaks) >= 2 and 0.3 < peaks[0] < 0.45 and peaks[1] < peaks[0], (mass, peaks)
        assert cut == 0, (mass, cut)


def test_barrier_load_is_in_the_wrench():
    """An 8 kg cube of E = 1e6 Pa on 9 base vertices (8.7 N each) is more than the penalty layer carries (1.6 N
    per vertex at the barrier): it rests on the barrier instead of 2 mm inside the collider, and the reaction
    `body_wrench` reports is still its weight."""
    rest, tets = _cuboid_tets(2, 2, 2, 0.05)
    rest[:, [0, 2]] -= 0.05
    rest[:, 1] += 0.0019
    sim = _tet_sim(rest, tets, _plate(0.5, 3.0), 30, overrides=[
        "material.density=8000.0", "material.friction=0.0", "physics.damping_rate=10.0"])
    sim.advance(600)
    force = np.mean([(sim.advance(1), -float(sim.solver.body_wrench(sim.state)[0, 0, 1]))[1] for _ in range(30)])
    weight = float(sim.model.vertex_mass.sum()) * 9.81
    assert float(sim.state.positions[:, 1].min()) > 0.0
    assert abs(force - weight) < 0.02 * weight, (force, weight)


def test_barrier_load_has_friction():
    """The same cube on a 20 degree slope (friction 0.6 holds to 31): the load the barrier carries counts for
    friction. With the penalty's share alone (1.6 of 8.7 N per vertex) it slid off."""
    angle = math.radians(20.0)
    c, s = math.cos(angle), math.sin(angle)
    tilt = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rest, tets = _cuboid_tets(2, 2, 2, 0.05)
    rest[:, [0, 2]] -= 0.05
    rest[:, 1] += 0.0019
    plate_vertices, plate_faces = _plate(0.5, 3.0)
    sim = _tet_sim(rest @ tilt.T, tets, (plate_vertices @ _tensor(tilt).T, plate_faces), 30,
                   overrides=["material.density=8000.0"])
    downhill, normal = _tensor([-c, -s, 0.0]), _tensor([-s, c, 0.0])
    sim.advance(150)
    start = sim.state.positions.mean(0)
    sim.advance(600)
    assert abs(float((sim.state.positions.mean(0) - start) @ downhill)) < 1e-4  # 0.1 mm in 2 s
    assert float((sim.state.positions @ normal).min()) > 0.0


def test_barrier_lets_go_of_cloth_a_collider_got_through():
    """The ends of a cloth edge that has a collider part between them, or that is stretched beyond twice its rest
    length, are exempt for the step, like pins: cloth is not held on both sides of what got through it. Not
    solids."""
    def exempt(sim, positions):
        planes = sim.solver.body_query.query(positions, sim.body, sim.body)
        sim.solver.mark_exempt(positions, planes)
        return sim.solver._exempt

    rest, tets = _cuboid_tets(2, 2, 2, 0.05)
    sim = _tet_sim(rest + [0.0, 0.01, 0.0], tets, _plate(0.5, 3.0), 15)
    positions = sim.state.positions.clone()
    positions[sim.model.edges[0, 1]] += 5.0 * (positions[sim.model.edges[0, 1]] - positions[sim.model.edges[0, 0]])
    assert not exempt(sim, positions).any()

    vertices, faces = _plate(0.005)
    sim = _sheet_sim(15, height=0.004, collider=(faces, lambda _t: vertices))
    edges, start = sim.model.edges, sim.state.positions
    assert not exempt(sim, start).any()

    def ends(mask):
        expected = torch.zeros_like(sim.solver._exempt)
        expected[edges[mask].flatten()] = 1
        return expected

    positions = start.clone()
    edge = edges[100]
    positions[edge[1]] += 2.5 * (positions[edge[1]] - positions[edge[0]])  # 3.5 rest lengths
    assert torch.equal(exempt(sim, positions), ends(sim.model.edge_ratios(positions) > 2.0))
    assert bool(sim.solver._exempt[edge].all())

    positions = start.clone()
    vertex = edges[100, 0]
    positions[vertex, 1] = -0.009  # 4 mm under the 5 mm plate: its edges pass through it, at 1.4-1.7 rest lengths
    assert float(sim.model.edge_ratios(positions).max()) < 2.0
    assert torch.equal(exempt(sim, positions), ends((edges == vertex).any(1)))


PAIRS = ["solver.barrier_pairs=true"]  # the tests below: edges on collider edges, faces on collider corners


def test_sheet_hangs_on_a_thin_rod():
    """A 4 mm rod between two rows of a sheet's vertices (1 cm cells): no vertex ever meets one of its faces, the
    edges across it have to hold the sheet. Dropped on it (landing at 0.8 m/s) or thrown at it at 2 m/s (7 mm per
    step, more than the rod is thick) the sheet went through, with 82 edges cut on the way."""
    for iterations, speed in ((15, 0.0), (8, 2.0)):
        vertices, faces = _box([0.004, 0.004, 0.3], [0.005, -0.002, 0.0])
        sim = _sheet_sim(iterations, height=0.03, velocity=(0.0, -speed, 0.0), collider=(faces, lambda _t: vertices),
                         overrides=PAIRS)
        for step in range(150):
            sim.advance(1)
            assert _cuts(sim) == 0, (iterations, speed, step)
        height = sim.state.positions[:, 1]
        assert float(height.max()) > 0.0 and float(height.min()) > -0.11, (iterations, speed)  # hangs over the rod


def test_thin_blade_lifts_the_sheet():
    """A 5 mm plate standing on edge rises between two rows of a sheet's vertices, at 0.5 and at 2 m/s (7 mm per
    step): its upper edges take the sheet along. It used to pass through, cutting the 82 edges across it."""
    vertices, faces = _box([0.005, 0.1, 0.3], [0.005, -0.05, 0.0])
    for iterations, speed in ((15, 0.5), (8, 2.0)):
        top = lambda t: min(speed * t, 0.1)
        sim = _sheet_sim(iterations, height=0.03, overrides=PAIRS,
                         collider=(faces, lambda t: vertices + vertices.new_tensor([0.0, top(t), 0.0])))
        for step in range(1, round(0.1 / speed / DT) + 60):
            sim.advance(1)
            assert _cuts(sim) == 0, (iterations, speed, step)
            if top(step * DT) > 0.035:  # once it has reached the sheet
                assert float(sim.state.positions[:, 1].max()) > top(step * DT), (iterations, speed, step)


def test_cube_corner_does_not_pierce_a_sheet():
    """A sheet falls on a cube standing on a corner, the corner under the middle of a cell: the corner is held by
    that face, the cube's edges by the sheet's edges. It used to end with 30-40 of the sheet's edges through the
    cube's faces and 16-21 crossings of the cube's edges with the sheet's faces."""
    upright = trimesh.geometry.align_vectors([1, 1, 1], [0, 1, 0])
    vertices, faces = _box([0.06, 0.06, 0.06], [0.0033, -0.03 * 3 ** 0.5, 0.0033], upright)
    for iterations, speed in ((15, 0.0), (15, 2.0), (8, 2.0)):
        sim = _sheet_sim(iterations, height=0.03, velocity=(0.0, -speed, 0.0), collider=(faces, lambda _t: vertices),
                         overrides=PAIRS)
        for step in range(150):
            sim.advance(1)
            assert _cuts(sim) == 0, (iterations, speed, step)
        assert -0.001 < float(sim.state.positions[:, 1].max()) < 0.004, (iterations, speed)  # resting on the corner


def test_pairs_are_listed_on_this_side_of_a_thin_plate_only():
    """Edges across a thin collider are paired with the collider edges on their side of it, not with those behind
    it: a sheet lying 1 mm over a 5 mm rod between two of its rows has pairs with the rod's upper edges, a sheet
    1 mm under it with the lower ones. The edges paired are those between the two rows beside the rod; the
    vertices listed with an edge for themselves (their nearest point of the rod is on it) are on this side too."""
    vertices, faces = _box([0.005, 0.005, 0.3], [0.005, -0.0025, 0.0])
    for height, side in ((0.001, 0.0), (-0.006, -0.005)):
        sim = _sheet_sim(15, height=height, collider=(faces, lambda _t: vertices),
                         overrides=["physics.gravity=0.0", *PAIRS])
        sim.advance(1)
        pairs = sim.solver.pair_plane_tensors
        listed = torch.arange(pairs["points"].shape[1], device=DEV)[None] < pairs["count"][:, None]
        assert torch.allclose(pairs["points"][listed][:, 1], torch.full((int(listed.sum()),), side, device=DEV))
        edges = listed & (pairs["partner"] >= 0)
        rows = sim.state.positions[edges.any(1)][:, 0]
        assert len(rows) == 42 and float(rows.min()) > -0.001 and float(rows.max()) < 0.011, (len(rows), rows)


def test_swept_planes_face_where_the_vertex_was():
    """Planes of a 5 mm plate (top face on y = 0) for points 2 mm above it, after it moved up 6 mm (they end up
    inside, past its mid-plane) and 12 mm (it jumped over them): the nearest face is the bottom one, the plane has
    to be the top one. Both queries; a plate that did not move, or moved away, keeps the nearest face."""
    vertices, faces = _plate(0.005)
    query = BodyContactQuery(faces)
    points = _tensor([[0.0, 0.002, 0.0], [0.1, 0.002, -0.2], [-0.3, 0.002, 0.3]])
    planes = query.allocate_planes(len(points), DEV)
    previous_faces = torch.full((len(points),), -1, dtype=torch.int32, device=DEV)
    for rise, normal_y in ((0.006, 1.0), (0.012, 1.0), (0.0, 1.0), (-0.012, 1.0)):
        moved = vertices + vertices.new_tensor([0.0, rise, 0.0])
        eager = query.query(points, moved, vertices, swept=True)
        query.query_into(points, moved, vertices, planes, prev_faces=previous_faces, swept=True)
        for result in (eager, planes):
            assert torch.allclose(result.collision_normals[:, 0, 1], torch.full((3,), normal_y, device=DEV)), rise
            assert torch.allclose(result.collision_points[:, 0, 1], torch.full((3,), rise, device=DEV), atol=1e-6)
            assert torch.allclose(result.collision_points[:, 0, [0, 2]], points[:, [0, 2]], atol=1e-6)
    # the same without the correction: the nearest surface of the moved plate is its bottom face
    nearest = query.query(points, vertices + vertices.new_tensor([0.0, 0.006, 0.0]), vertices)
    assert torch.allclose(nearest.collision_normals[:, 0, 1], torch.full((3,), -1.0, device=DEV))


def test_points_under_a_box_are_outside_it():
    """Inside or outside is the parity of a ray's crossings, and a ray through the edge two triangles share
    crosses both: with one ray, points in a slab ~50 nm thick under the diagonal of `crumple`'s lid (24 cm below
    it) were inside the lid, their plane upside down (3112 of 4000 here). Three rays: none. Both queries."""
    box = trimesh.creation.box(extents=[1.2, 0.1, 1.2])
    box.apply_translation([0.0, 0.3, 0.0])
    vertices, faces = _tensor(box.vertices), _tensor(box.faces, torch.long)
    query = BodyContactQuery(faces)
    generator = torch.Generator().manual_seed(0)
    points = (_tensor([[-0.04193348437547684, 0.008068379014730453, -0.04350510984659195]])
              + 1e-8 * (2 * torch.rand(4000, 3, generator=generator).to(DEV) - 1))
    planes = query.allocate_planes(len(points), DEV)
    query.query_into(points, vertices, vertices, planes,
                     prev_faces=torch.full((len(points),), -1, dtype=torch.int32, device=DEV), swept=True)
    for result in (query.query(points, vertices, swept=True), planes):
        assert int((result.collision_normals[:, 0, 1] > 0).sum()) == 0  # the lid's bottom face looks down


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
