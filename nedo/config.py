from dataclasses import dataclass, field
import os
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4
    # > 0: a coarse level (`nn.network.CoarseLevel`) on nodes this many mesh edges apart (4: clusters of ~16-20
    # vertices; larger than the mesh: one node per connected part). PyTorch path only (no fused kernels, so no
    # optimizer groups).
    coarse: int = 0


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # legacy hinge energy 0.5 * edge_ke * rest_length * angle^2: stiffness ~ mesh size
    # Bending rigidity D [N m]. Set: hinge energy 0.5 * D * L^2 / A * angle^2 (L rest edge length, A rest area of
    # the edge's two triangles), i.e. 0.5 * D * curvature^2 per area with the vertices on a cylinder; independent
    # of mesh size. Effective (beam) rigidity, from the mesh: criss-cross grid (examples/scenes.py::_sheet) 0.8 D
    # along its axes, 1.0 D along the diagonals; one-diagonal grid 0.67-2 D with bend-twist coupling. edge_ke is
    # then unused. None: legacy edge_ke weights, bit for bit (what the released network was trained on).
    bend_stiffness: float | None = None
    friction: float = 0.6
    cloth_friction: float | None = None
    # Kelvin-Voigt relaxation times [s] of the membrane and of bending: stress = stiffness (strain + time * rate).
    # The solver sees the stiffness scaled by (1 + time / dt): harmless for bending, but membrane damping slows
    # convergence (a sheet sliding on a slope at 15 iterations: 91 % of the right acceleration at 0, 73 % at 0.003).
    damping: float = 0.0
    bend_damping: float = 0.0
    # Initial bending yield; None = elastic. With bend_stiffness: curvature k_y [1/m]; a hinge yields at the angle
    # k_y * A / L (its angle on a cylinder of curvature k_y across the edge), i.e. at the moment D * k_y per length
    # (on the criss-cross grid first yield is at D * k_y along axes and diagonals). Without bend_stiffness: yield
    # angle [rad] of every hinge (resolution dependent).
    bend_yield: float | None = None
    bend_hardening: float = 0.0  # linear isotropic hardening coefficient H (dimensionless)
    bend_rest_shape: bool = False  # rest dihedral angles from the rest mesh instead of flat


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True
    # Kelvin-Voigt relaxation time [s]: viscous stress = linear stiffness (mu, lam) * time * Green-strain rate,
    # capped at a strain change of 0.3 per step (`nedo/energy/tet.py`); gradient path only. 0 = undamped.
    damping: float = 0.0

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01  # slip speed [m/s] below which friction is smoothed
    # Static friction: friction acts on the slip accumulated since a contact last stuck (kept within
    # friction_eps * dt) instead of on the slip of one step, so loaded contacts can hold still. Against colliders
    # a stored slip per vertex; cloth on cloth a stick point per contact pair in material coordinates (so it holds
    # in moving and rotating frames and in stacks of any depth). Plain solver only.
    friction_stick: bool = False
    # Time integrator: "euler" (implicit Euler, first order, damps oscillations by ~1 - exp(-4 pi^2 f dt) per
    # period) or "bdf2" (second order, BDF2 with an implicit-Euler first step; plain solver only, not training).
    integrator: str = "euler"

    def __post_init__(self):
        if self.integrator not in ("euler", "bdf2"):
            raise ValueError(f"Unknown integrator: {self.integrator!r}")


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    # > 0: a step stops iterating once the network's update is below this [m] everywhere, unless some part of the
    # mesh saw its gradient jump since the previous step (IterationGraph `_accept`). 0 = always all iterations.
    # Captured-graph path of the plain solver only.
    tolerance: float = 0.0
    cuda_graph: bool = True
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    # > 0: when the network's step-scale controller asks for all it can raise per iteration (+1 e-fold, on every
    # axis), the raise is what the secant along the last move measures, up to this many e-folds
    # (`nn.network.secant_raise`): the first step after rest no longer spends its iterations climbing.
    # 0 = the network's own +1. Opt-in (6 is what was evaluated): single landing / sliding cases get worse at K <= 8.
    scale_raise: float = 0.0
    # Rigid-motion step (`solver/rigid_step.py`): every iteration, before the network's move, each connected part
    # of the mesh that touches no other part takes the Newton step of its rigid motion (inertia plus the stiffness
    # of what holds it from outside: collider contact, friction, attachments; within what its pins leave); a time
    # step's last update leaves no rigid motion in the bodies nothing holds, and the start guess turns a body by a
    # proper rotation. Opt-in: it costs per step, and garments and soft cloth closing a contact solve worse with
    # it (CODE.md, "Rigid-motion step"). Plain solver only.
    rigid_step: bool = False
    # The collider barrier also holds cloth edges off sharp collider edges and faces off pointed corners
    # (`collision.body.edge_planes`): parts thinner than a cell no longer get between vertices. Opt-in, per scene:
    # it changes the physics wherever cloth lies on a sharp collider edge (the evaluation's states were built
    # without it). Plain solver only.
    barrier_pairs: bool = False
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None
    collision_backend: str = "grid"

    def __post_init__(self):
        if self.collision_backend not in ("grid", "counting"):
            raise ValueError(f"Unknown collision backend: {self.collision_backend!r}")
        if self.initialization not in ("inertial", "adaptive", "gravity", "extrapolated"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))


@dataclass(frozen=True)
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in sections.items()})


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


def inference_weights(checkpoint):
    network = {key: value.detach().cpu() for key, value in checkpoint["network"].items()}
    return {"network": network, "config": {"network": checkpoint["config"]["network"]}}


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
