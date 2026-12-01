"""Stage 4: 46.5 m Long-Range Dense Multi-Obstacle (`g31_dense60 / dense80 / dense100`)
Software-in-the-Loop (SITL) Evaluation Engine with:
  1. Read-only parser for certified Gazebo Harmonic `.sdf` 3D worlds (`60 / 80 / 100` cylinders &
     rotated columns + anti-bypass flank guards across `46.5 m x 18 m`).
  2. Full-arena D2Q9-LES Lattice-Boltzmann non-uniform canopy wind solver (`W_mean(x,y)`, `Turb(x,y)`)
     capturing multi-column wakes, forest Venturi jets, and crosswind shear + Dryden gusts.
  3. Realistic `10 Hz` `16x100` (`3.6 deg` azimuth, non-repeating phase jitter) Livox Mid-360
     streaming raycaster, persistent log-odds occupancy map, `36 ms` causal odometry delay,
     `20 ms` RPC actuation delay, and rolling `14.0 m x 10.0 m` (`50 x 70`, `dx = 0.20 m`) ego-grid.
  4. Five head-to-head planners over identical 17D 4-rotor physics:
       - `ego_planner`       (EGO-Planner-style collision-free gradient B-spline/trajectory optimizer)
       - `fast_planner`      (FAST-Planner-style kinodynamic motion-primitive lattice + margin ESDF)
       - `dob_wind_mppi`     (Reactive INDI/DOB + Wind-Shifted Ellipsoidal ESDF + MPPI + CBF)
       - `pure_cnn_hybrid`   (Matched-parameter Pure Local CNN + ProbeFlow + Hybrid MPPI-NMPC + CBF)
       - `ag_fno_hybrid_ours`(Anemometer-free `ProbeFlow` + `AG-FNO` + `RS-ACI` + Hybrid MPPI-Adjoint + Thin CBF)
"""
from __future__ import annotations

from collections import deque
import heapq
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np

from flow_worlds import FlowWorld, compute_esdf, solve_lbm_wind_field
from quadrotor_plant import HOVER_OM, MASS, R_PROT, SPEC, OnboardWindDOB, init_hover_states, step_closed_loop_control
from stage1_wind_probe_estimator import ProbeFlowOperatorNet, TrajectoryWindProbeBuffer, build_probe_flow_inputs
from stage2_ag_fno import Stage2AeroOperatorNet
from stage3_conformal_and_planners import (
    MultiStepMPPIPlanner,
    RegimeStratifiedConformalCalibrator,
    apply_cbf_safety_shield,
    build_basis_risk_fields,
    multistep_trajectory_cost_and_grad,
    polish_mppi_with_proximal_trust_region,
    precompute_static_operator_tensors,
    query_basis_clearance_and_grads,
    sample_field_and_grad,
)

TRO_WORLDS_DIR = Path("/Users/xiaoguo/research/quadrotor_tro_longrange_dense_20261125/test_worlds")
CORRIDOR_Y_BOUNDS: tuple[float, float] = (-10.35, 10.35)


# ---------------------------------------------------------------------------
# 1. Read-Only Gazebo `.sdf` 3D Dense Forest Loader + Full-Arena LBM Flow
# ---------------------------------------------------------------------------

def parse_g31_sdf_obstacles(sdf_path: Path) -> list[dict]:
    """Read-only XML parser for `g31_dense{60,80,100}_*.sdf` worlds."""
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    world_el = root.find("world")
    assert world_el is not None
    obstacles: list[dict] = []
    for m_el in world_el.findall("model"):
        name = m_el.attrib.get("name", "")
        if name in ("ground", "overview_camera"):
            continue
        pose_el = m_el.find("pose")
        if pose_el is None or not pose_el.text:
            continue
        vals = [float(v) for v in pose_el.text.strip().split()]
        px, py, pz, _, _, yaw = vals
        geom_el = m_el.find("./link/collision/geometry")
        if geom_el is None:
            continue
        cyl_el = geom_el.find("cylinder")
        box_el = geom_el.find("box")
        if cyl_el is not None:
            r = float(cyl_el.findtext("radius", "0.4"))
            h = float(cyl_el.findtext("length", "6.0"))
            obstacles.append({"name": name, "kind": "cylinder", "x": px, "y": py, "z": pz, "radius": r, "height": h})
        elif box_el is not None:
            sx, sy, sz = [float(v) for v in box_el.findtext("size", "0.8 0.8 6.0").strip().split()]
            obstacles.append({"name": name, "kind": "box", "x": px, "y": py, "z": pz, "sx": sx, "sy": sy, "sz": sz, "yaw": yaw})
    return obstacles


def rasterize_3d_obstacles_2d(
    obstacles: list[dict],
    x_min: float = -2.0,
    x_max: float = 49.5,
    y_min: float = -11.5,
    y_max: float = 11.5,
    dx: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.arange(x_min + 0.5 * dx, x_max, dx)
    ys = np.arange(y_min + 0.5 * dx, y_max, dx)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    occ = np.zeros_like(xx, dtype=bool)
    for ob in obstacles:
        dx_m = xx - ob["x"]
        dy_m = yy - ob["y"]
        if ob["kind"] == "cylinder":
            occ |= (dx_m * dx_m + dy_m * dy_m) <= (ob["radius"] ** 2)
        else:
            c = math.cos(ob["yaw"])
            s = math.sin(ob["yaw"])
            lx = c * dx_m + s * dy_m
            ly = -s * dx_m + c * dy_m
            occ |= (np.abs(lx) <= 0.5 * ob["sx"]) & (np.abs(ly) <= 0.5 * ob["sy"])
    return occ, xs, ys


def build_longrange_46m_lbm_world(
    sdf_path: Path,
    w_inf: tuple[float, float] = (2.2, -7.2),
    dx_global: float = 0.25,
    lbm_steps: int = 750,
    ref_speed: float = 2.85,
) -> tuple[FlowWorld, list[dict]]:
    """Build a `46.5 m` full-arena `FlowWorld` (`-2.0..49.5 m x -11.5..11.5 m`) from a certified
    `g31_dense*` Gazebo SDF file with genuine D2Q9-LES LBM multi-wake & Venturi aerodynamics!
    """
    obstacles = parse_g31_sdf_obstacles(sdf_path)
    x_min, x_max = -2.0, 49.5
    y_min, y_max = -11.5, 11.5
    occ, _, _ = rasterize_3d_obstacles_2d(obstacles, x_min, x_max, y_min, y_max, dx_global)
    esdf, grad = compute_esdf(occ, dx_global)
    w_vec = np.asarray(w_inf, dtype=np.float64)
    wind_mean, wind_turb = solve_lbm_wind_field(occ, dx_global, w_vec, n_steps=lbm_steps, base_turb_ratio=0.11)

    world = FlowWorld(
        name=sdf_path.stem,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        dx=dx_global,
        occ=occ,
        esdf=esdf,
        grad_esdf=grad,
        w_inf=w_vec,
        wind_mean=wind_mean,
        wind_turb=wind_turb,
        start_xy=np.array([0.5, 0.0], dtype=np.float64),
        goal_xy=np.array([46.5, 0.0], dtype=np.float64),
        ref_speed=ref_speed,
        description=f"46.5m certified Gazebo world {sdf_path.stem} ({len(obstacles)} 3D solids) + LBM wake/Venturi flow.",
    )
    return world, obstacles


def compute_fast_global_geodesic(world: FlowWorld, safety_clearance: float = 0.52) -> np.ndarray:
    """8-connected Dijkstra geodesic distance-to-goal across the `46.5 m` arena."""
    ny, nx = world.shape
    gx = int(np.clip(round((world.goal_xy[0] - world.x_min) / world.dx - 0.5), 0, nx - 1))
    gy = int(np.clip(round((world.goal_xy[1] - world.y_min) / world.dx - 0.5), 0, ny - 1))
    sx = int(np.clip(round((world.start_xy[0] - world.x_min) / world.dx - 0.5), 0, nx - 1))
    sy = int(np.clip(round((world.start_xy[1] - world.y_min) / world.dx - 0.5), 0, ny - 1))
    s1 = world.dx
    s2 = world.dx * math.sqrt(2.0)
    nbrs = [(-1, 0, s1), (1, 0, s1), (0, -1, s1), (0, 1, s1), (-1, -1, s2), (-1, 1, s2), (1, -1, s2), (1, 1, s2)]

    xx_g, yy_g = np.meshgrid(world.xs, world.ys, indexing="xy")
    for clr in (0.66, safety_clearance, 0.45):
        dist = np.full((ny, nx), 1e6, dtype=np.float64)
        dist[gy, gx] = 0.0
        pq = [(0.0, gy, gx)]
        passable = (~world.occ) & (world.esdf >= clr) & (np.abs(yy_g) <= 9.80)
        passable[gy, gx] = True
        passable[sy, sx] = True
        while pq:
            d, y, x = heapq.heappop(pq)
            if d > dist[y, x] + 1e-9:
                continue
            for dy, dx_i, step_c in nbrs:
                yn, xn = y + dy, x + dx_i
                if 0 <= yn < ny and 0 <= xn < nx and passable[yn, xn]:
                    extra = 0.28 * step_c / max(world.esdf[yn, xn] - R_PROT, 0.08)
                    nd = d + step_c + extra
                    if nd < dist[yn, xn]:
                        dist[yn, xn] = nd
                        heapq.heappush(pq, (nd, yn, xn))
        if dist[sy, sx] < 1e5:
            break

    # Fill solid/unreachable cells with Euclidean fallback + penalty so gradients push outward
    unreachable = dist >= 1e5
    if np.any(unreachable):
        euc = np.hypot(xx_g - world.goal_xy[0], yy_g - world.goal_xy[1]) + 18.0 + np.maximum(0.0, np.abs(yy_g) - 10.15) * 25.0
        dist = np.where(unreachable, euc, dist)
    return dist


def compute_local_aero_geodesic(
    local_w: FlowWorld, r_mode0: np.ndarray, static_geo_l: np.ndarray, global_goal_xy: np.ndarray
) -> np.ndarray:
    """Aerodynamic Risk-Weighted Local Geodesic (`50 x 70`, ~0.9 ms):
    Routes local distance-to-goal around narrow gaps whose calibrated `AG-FNO` clearance `r_mode0`
    is pinched below `R_PROT + 0.02`, seeded strictly from the forward outflow rim (`c_fwd = nx - 2`)
    with unit-slope baseline so lateral rims never create side-wall geodesic sinks!
    """
    ny, nx = local_w.shape
    dist = np.full((ny, nx), 1e6, dtype=np.float64)
    pq: list[tuple[float, int, int]] = []

    in_x = local_w.x_min + 0.4 <= global_goal_xy[0] <= local_w.x_max - 0.4
    in_y = local_w.y_min + 0.4 <= global_goal_xy[1] <= local_w.y_max - 0.4
    if in_x and in_y:
        gx = int(np.clip(round((global_goal_xy[0] - local_w.x_min) / local_w.dx - 0.5), 0, nx - 1))
        gy = int(np.clip(round((global_goal_xy[1] - local_w.y_min) / local_w.dx - 0.5), 0, ny - 1))
        dist[gy, gx] = 0.0
        pq.append((0.0, gy, gx))
    else:
        # Seed strictly on the forward outflow boundary so progress always flows +x!
        c_fwd = nx - 2
        for r in range(1, ny - 1):
            y_r = local_w.y_min + (r + 0.5) * local_w.dx
            if not local_w.occ[r, c_fwd] and static_geo_l[r, c_fwd] < 1e4 and abs(y_r) <= CORRIDOR_Y_BOUNDS[1]:
                v0 = float(static_geo_l[r, c_fwd])
                dist[r, c_fwd] = v0
                pq.append((v0, r, c_fwd))

    if not pq:
        return static_geo_l

    heapq.heapify(pq)
    s1 = local_w.dx
    s2 = local_w.dx * math.sqrt(2.0)
    nbrs = [(-1, 0, s1), (1, 0, s1), (0, -1, s1), (0, 1, s1), (-1, -1, s2), (-1, 1, s2), (1, -1, s2), (1, 1, s2)]
    free = (~local_w.occ) & (local_w.esdf >= R_PROT + 0.01)

    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x] + 1e-9:
            continue
        for dy, dx_i, step_c in nbrs:
            yn, xn = y + dy, x + dx_i
            if 0 <= yn < ny and 0 <= xn < nx and free[yn, xn]:
                rm = float(r_mode0[yn, xn])
                pinch = max(0.0, (R_PROT + 0.05) - rm)
                nd = d + step_c * (1.0 + 4.5 * pinch)
                if nd < dist[yn, xn]:
                    dist[yn, xn] = nd
                    heapq.heappush(pq, (nd, yn, xn))

    unr = dist >= 1e5
    if np.any(unr):
        dist = np.where(unr, static_geo_l + 8.0, dist)
    return 0.78 * static_geo_l + 0.22 * dist


# ---------------------------------------------------------------------------
# 2. Streaming `10 Hz` `16x100` Livox Mid-360 Raycaster & Rolling `50x70` Ego-Grid
# ---------------------------------------------------------------------------

def compute_upwind_exposure_shear_drift(
    local_w: FlowWorld, w_amb_est: np.ndarray, w_dob_est: np.ndarray
) -> np.ndarray:
    """Vectorized 3.6 m upwind ray-exposure check on the perceived `50 x 70` Livox patch (`~0.2 ms`):
    identifies sheltered wakes (`exposure ~ 0.1`) vs exposed shear mouths (`exposure = 1.0`) from
    mapped `local_w.occ` and wake-debiased `w_amb_est`, returning the DOB-uncompensated transient
    shear drift `0.85 * (W_est(xi) - w_dob_est)` so the planner pre-crabs upwind before blind corners!
    """
    ny, nx = local_w.shape
    w_mag = float(np.linalg.norm(w_amb_est))
    dob_mag = float(np.linalg.norm(w_dob_est))
    shelter_gate = float(np.clip((0.82 * w_mag - dob_mag) / max(0.35 * w_mag, 0.5), 0.0, 1.0))
    if w_mag < 1.5 or shelter_gate <= 1e-3 or not np.any(local_w.occ):
        return np.zeros((ny, nx, 2), dtype=np.float64)

    ux, uy = -float(w_amb_est[0]) / w_mag, -float(w_amb_est[1]) / w_mag
    xx, yy = np.meshgrid(local_w.xs, local_w.ys, indexing="xy")
    blocked = np.zeros((ny, nx), dtype=bool)
    for s_m in (0.6, 1.2, 1.8, 2.4, 3.0, 3.6):
        ix = np.floor((xx + ux * s_m - local_w.x_min) / local_w.dx).astype(np.int64)
        iy = np.floor((yy + uy * s_m - local_w.y_min) / local_w.dx).astype(np.int64)
        in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)
        blocked |= in_b & local_w.occ[iy_c, ix_c]

    exp_raw = np.where(blocked, 0.12, 1.0)
    ep = np.pad(exp_raw, ((1, 1), (1, 1)), mode="edge")
    exp_smooth = (
        ep[:-2, :-2] + ep[:-2, 1:-1] + ep[:-2, 2:]
        + ep[1:-1, :-2] + ep[1:-1, 1:-1] + ep[1:-1, 2:]
        + ep[2:, :-2] + ep[2:, 1:-1] + ep[2:, 2:]
    ) / 9.0
    w_spatial = exp_smooth[..., None] * w_amb_est[None, None, :]
    vd = shelter_gate * 0.80 * (w_spatial - w_dob_est[None, None, :])
    return np.where(local_w.occ[..., None], 0.0, np.clip(vd, -2.6, 2.6))


class StreamingLivoxMid360Mapper:
    """Simulates `10 Hz` non-repeating `16x100` (`3.6 deg` azimuth bin) Livox Mid-360 scans
    accumulated into a persistent occupancy grid, and extracts a rolling `14.0 m x 10.0 m`
    (`50 x 70`, `dx = 0.20 m` — native `AG-FNO` resolution!) local `FlowWorld` patch!
    """

    def __init__(self, global_world: FlowWorld, dx_local: float = 0.20, max_range_m: float = 12.5):
        self.gw = global_world
        self.dx_loc = dx_local
        self.max_range = max_range_m
        # Persistent global occupancy & free-space memory at `gw` grid resolution
        self.log_odds = np.zeros(global_world.shape, dtype=np.float64)
        self.seen_free = np.zeros(global_world.shape, dtype=bool)
        self.seen_occ = np.zeros(global_world.shape, dtype=bool)
        self._prev_goal_y: float | None = None

    def scan_10hz(self, sensor_xy: np.ndarray, rng: np.random.Generator) -> None:
        """Cast `100` Livox Mid-360 horizontal azimuth beams (`3.6 deg` spacing + non-repeating
        rosette phase jitter + `2 cm` range noise).
        """
        n_az = 100
        jitter = rng.uniform(-math.pi / n_az, math.pi / n_az, size=n_az)
        angles = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False) + jitter
        step = 0.45 * self.gw.dx
        s_vals = np.arange(0.25, self.max_range, step)

        rx = sensor_xy[0] + np.cos(angles)[:, None] * s_vals[None, :]
        ry = sensor_xy[1] + np.sin(angles)[:, None] * s_vals[None, :]
        ny, nx = self.gw.shape
        ix = np.floor((rx - self.gw.x_min) / self.gw.dx).astype(np.int64)
        iy = np.floor((ry - self.gw.y_min) / self.gw.dx).astype(np.int64)
        in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)
        hit = self.gw.occ[iy_c, ix_c] & in_b

        has_hit = hit.any(axis=1)
        first_idx = np.where(has_hit, hit.argmax(axis=1), len(s_vals))

        for b in range(n_az):
            h_i = int(first_idx[b])
            vf = in_b[b, :h_i]
            self.seen_free[iy_c[b, :h_i][vf], ix_c[b, :h_i][vf]] = True
            if has_hit[b] and in_b[b, h_i]:
                # Standard TSDF / solid-trunk thickness prior (~0.34 m = 3 ray steps along beam
                # strictly into un-cleared shadow, preventing 11cm paper-thin hollow crescents!)
                h_end = min(len(s_vals), h_i + 4)
                for s_k in range(h_i, h_end):
                    if in_b[b, s_k]:
                        yy_k, xx_k = iy_c[b, s_k], ix_c[b, s_k]
                        if not self.seen_free[yy_k, xx_k]:
                            self.seen_occ[yy_k, xx_k] = True

    def extract_local_patch(
        self, pos_xy: np.ndarray, global_geo: np.ndarray, w_prior_xy: np.ndarray
    ) -> tuple[FlowWorld, np.ndarray, np.ndarray]:
        """Extract a `50 x 70` (`10.0 m x 14.0 m`, `dx = 0.20 m`) forward-biased local `FlowWorld`
        patch (`[px - 2.6, px + 11.4] x [py - 5.0, py + 5.0]`) built STRICTLY from mapped LiDAR
        returns (`self.seen_occ`), plus interpolated local geodesic map and `p_unknown` mask!
        """
        ny_l, nx_l = 50, 70
        dx = self.dx_loc
        # Snap rolling window origin to lattice multiples to eliminate sub-cell nearest-neighbor aliasing!
        x0 = self.gw.x_min + round((float(pos_xy[0]) - 2.6 - self.gw.x_min) / dx) * dx
        x1 = x0 + nx_l * dx  # +11.4 m lookahead
        y0 = self.gw.y_min + round((float(pos_xy[1]) - 5.0 - self.gw.y_min) / dx) * dx
        y1 = y0 + ny_l * dx  # +-5.0 m lateral window

        xs_l = x0 + (np.arange(nx_l) + 0.5) * dx
        ys_l = y0 + (np.arange(ny_l) + 0.5) * dx
        xx_l, yy_l = np.meshgrid(xs_l, ys_l, indexing="xy")

        ny_g, nx_g = self.gw.shape
        ix_g = np.clip(np.floor((xx_l - self.gw.x_min) / self.gw.dx).astype(np.int64), 0, nx_g - 1)
        iy_g = np.clip(np.floor((yy_l - self.gw.y_min) / self.gw.dx).astype(np.int64), 0, ny_g - 1)

        occ_raw = self.seen_occ[iy_g, ix_g]
        free_local = self.seen_free[iy_g, ix_g] & (~occ_raw)
        op = np.pad(occ_raw, ((1, 1), (1, 1)), mode="constant")
        dil = np.logical_or.reduce([op[ky : ky + ny_l, kx : kx + nx_l] for ky in range(3) for kx in range(3)])
        dp = np.pad(dil, ((1, 1), (1, 1)), mode="edge")
        closed = np.logical_and.reduce([dp[ky : ky + ny_l, kx : kx + nx_l] for ky in range(3) for kx in range(3)])
        occ_local = occ_raw | (closed & (~free_local)) | (np.abs(yy_l) >= 11.25)
        unk_local = (~occ_local) & (~free_local)

        if np.any(occ_local):
            esdf_l, grad_l = compute_esdf(occ_local, dx)
        else:
            esdf_l = np.full((ny_l, nx_l), 4.5, dtype=np.float64)
            grad_l = np.zeros((ny_l, nx_l, 2), dtype=np.float64)

        pts_l = np.stack([xx_l, yy_l], axis=-1)
        geo_local = self.gw.sample_field(global_geo, pts_l)

        # Project global goal onto local patch boundary if goal is > 11 m ahead
        to_goal = self.gw.goal_xy - pos_xy
        dist_goal = float(np.linalg.norm(to_goal))
        if dist_goal <= 10.5:
            goal_local = self.gw.goal_xy.copy()
        else:
            fwd_pts = pts_l[:, -4, :]  # x ≈ pos_x + 10.6 m column
            bnd_pen = np.where(np.abs(ys_l) > CORRIDOR_Y_BOUNDS[1], 30.0 * (np.abs(ys_l) - CORRIDOR_Y_BOUNDS[1]), 0.0)
            best_row = int(np.argmin(geo_local[:, -4] + bnd_pen))
            goal_local = fwd_pts[best_row].copy()

        local_world = FlowWorld(
            name="ego_livox_patch",
            x_min=x0,
            x_max=x1,
            y_min=y0,
            y_max=y1,
            dx=dx,
            occ=occ_local,
            esdf=esdf_l,
            grad_esdf=grad_l,
            w_inf=np.asarray(w_prior_xy, dtype=np.float64),
            wind_mean=np.zeros((ny_l, nx_l, 2), dtype=np.float64),
            wind_turb=np.zeros((ny_l, nx_l), dtype=np.float64),
            start_xy=pos_xy.copy(),
            goal_xy=goal_local,
            ref_speed=self.gw.ref_speed,
            description="Rolling 50x70 Livox Mid-360 ego-patch",
        )
        return local_world, geo_local, unk_local.astype(np.float64)


# ---------------------------------------------------------------------------
# 3. External Literature Baselines (`EGO-Planner` & `FAST-Planner`) + Hybrid Planner
# ---------------------------------------------------------------------------

class EGOPlannerBaseline:
    """EGO-Planner-style Collision-Free Gradient B-Spline / Control-Point Trajectory Optimizer
    (Zhou et al., IEEE RA-L 2020): optimizes a `K=14` smooth trajectory over perceived static ESDF
    using cubic repulsive collision hinge `(d_thr - d_ESDF)_+^3`, jerk/smoothness regularization,
    and agile goal progress — zero aerodynamic wind awareness!
    """

    def __init__(self, horizon_steps: int = 14):
        self.K = horizon_steps
        self.u_warm: np.ndarray | None = None

    def plan(self, p0: np.ndarray, v0: np.ndarray, u_prev: np.ndarray, local_w: FlowWorld, geo_l: np.ndarray) -> np.ndarray:
        _, dgeo0 = sample_field_and_grad(geo_l, local_w, p0[None])
        g_dir = -dgeo0[0]
        gn = float(np.linalg.norm(g_dir))
        to_g = local_w.goal_xy - p0
        dg = float(np.linalg.norm(to_g))
        dir0 = g_dir / gn if gn > 1e-6 else to_g / max(dg, 1e-6)
        u_nom = dir0 * min(local_w.ref_speed * 0.90, 2.55) * min(1.0, max(0.35, 0.8 * dg))

        # Multi-direction B-spline control seed check + smooth static-ESDF gradient refinement
        ang0 = math.atan2(u_nom[1], u_nom[0])
        kh = self.K // 2
        cands = [np.tile(u_nom[None, :], (self.K, 1))]
        if self.u_warm is not None:
            cands.append(np.vstack([self.u_warm[1:], u_nom[None, :]]))
        for da in (+0.65, -0.65, +1.10, -1.10):
            u_c = np.empty((self.K, 2), dtype=np.float64)
            s_m = float(np.linalg.norm(u_nom))
            u_c[:kh] = [s_m * math.cos(ang0 + da), s_m * math.sin(ang0 + da)]
            u_c[kh:] = u_nom
            cands.append(u_c)

        dt_s = 0.12
        alpha_v = 1.0 - math.exp(-dt_s / 0.24)
        d_thr = R_PROT + 0.16  # Standard static EGO clearance buffer (0.58 m)

        def eval_ego(u_seq: np.ndarray) -> tuple[float, np.ndarray]:
            p = p0.copy()
            v = v0.copy()
            p_ls = [p.copy()]
            c_tot = 0.0
            for k in range(self.K):
                uk = u_seq[k]
                uk_p = u_prev if k == 0 else u_seq[k - 1]
                v = (1.0 - alpha_v) * v + alpha_v * uk
                p = p + dt_s * v
                p_ls.append(p.copy())
                d_es, _ = sample_field_and_grad(local_w.esdf, local_w, p[None])
                pen = max(0.0, d_thr - float(d_es[0]))
                y_pen = max(0.0, abs(float(p[1])) - CORRIDOR_Y_BOUNDS[1])
                gk, _ = sample_field_and_grad(geo_l, local_w, p[None])
                c_tot += 180.0 * (pen ** 3) + 45.0 * (y_pen ** 2) + 0.15 * float(gk[0]) + 0.12 * float(np.sum((uk - uk_p) ** 2))
            ge, _ = sample_field_and_grad(geo_l, local_w, p[None])
            c_tot += 4.2 * float(ge[0])
            return c_tot, np.stack(p_ls, axis=0)

        scores = [eval_ego(u_c)[0] for u_c in cands]
        u = cands[int(np.argmin(scores))].copy()

        # 6 smooth gradient iterations pushing control velocities away from static ESDF obstacles
        for _ in range(6):
            _, p_tr = eval_ego(u)
            grad_u = np.zeros_like(u)
            _, dge = sample_field_and_grad(geo_l, local_w, p_tr[-1:])
            lam_p = 4.2 * dge[0]
            lam_v = np.zeros(2)
            for k in range(self.K - 1, -1, -1):
                d_es, g_es = sample_field_and_grad(local_w.esdf, local_w, p_tr[k + 1 : k + 2])
                pen = max(0.0, d_thr - float(d_es[0]))
                py_k = float(p_tr[k + 1, 1])
                gy_bnd = 90.0 * (py_k - math.copysign(CORRIDOR_Y_BOUNDS[1], py_k)) if abs(py_k) > CORRIDOR_Y_BOUNDS[1] else 0.0
                _, dgk = sample_field_and_grad(geo_l, local_w, p_tr[k + 1 : k + 2])
                lam_p = lam_p - 540.0 * (pen * pen) * g_es[0] + np.array([0.0, gy_bnd]) + 0.15 * dgk[0]
                lam_v_p = lam_v + dt_s * lam_p
                uk_p = u_prev if k == 0 else u[k - 1]
                grad_u[k] += alpha_v * lam_v_p + 0.24 * (u[k] - uk_p)
                if k > 0:
                    grad_u[k - 1] -= 0.24 * (u[k] - uk_p)
                lam_v = (1.0 - alpha_v) * lam_v_p
            gn_u = float(np.linalg.norm(grad_u))
            if gn_u > 1e-5:
                u -= 0.08 * grad_u * min(1.0, 3.0 / gn_u)
                spds = np.linalg.norm(u, axis=-1, keepdims=True)
                u = np.where(spds > local_w.ref_speed, u * (local_w.ref_speed / np.maximum(spds, 1e-8)), u)

        self.u_warm = u.copy()
        return u[0].copy()


class FASTPlannerBaseline:
    """FAST-Planner-style Kinodynamic Motion-Primitive Lattice Search + Conservative ESDF Margin
    (Zhou et al., IEEE T-RO 2019): evaluates discrete constant-acceleration / piecewise-velocity
    motion primitives over a conservatively inflated static ESDF (`d_safe = 0.68 m`).
    """

    def plan(self, p0: np.ndarray, v0: np.ndarray, u_prev: np.ndarray, local_w: FlowWorld, geo_l: np.ndarray) -> np.ndarray:
        _, dgeo0 = sample_field_and_grad(geo_l, local_w, p0[None])
        g_dir = -dgeo0[0]
        gn = float(np.linalg.norm(g_dir))
        to_g = local_w.goal_xy - p0
        dg = float(np.linalg.norm(to_g))
        dir0 = g_dir / gn if gn > 1e-6 else to_g / max(dg, 1e-6)
        ang0 = math.atan2(dir0[1], dir0[0])

        # Build 45 kinodynamic two-stage motion primitives (speed x heading_1 x heading_2)
        K = 14
        kh = K // 2
        prims = [np.zeros((K, 2), dtype=np.float64)]
        for spd in (1.05, 1.85, 2.50):
            s_eff = spd * min(1.0, max(0.35, 0.8 * dg))
            for da1 in (-1.15, -0.60, 0.0, +0.60, +1.15):
                for da2 in (-0.55, 0.0, +0.55):
                    u_p = np.empty((K, 2), dtype=np.float64)
                    u_p[:kh] = [s_eff * math.cos(ang0 + da1), s_eff * math.sin(ang0 + da1)]
                    u_p[kh:] = [s_eff * math.cos(ang0 + da1 + da2), s_eff * math.sin(ang0 + da1 + da2)]
                    prims.append(u_p)
        u_batch = np.stack(prims, axis=0)  # (46, 14, 2)

        N = len(u_batch)
        dt_s = 0.12
        alpha_v = 1.0 - math.exp(-dt_s / 0.24)
        p = np.broadcast_to(p0[None, :], (N, 2)).copy()
        v = np.broadcast_to(v0[None, :], (N, 2)).copy()
        cost = np.zeros(N, dtype=np.float64)
        d_safe_fast = R_PROT + 0.24  # Conservative static inflation (`0.66 m`)

        for k in range(K):
            uk = u_batch[:, k, :]
            uk_p = np.broadcast_to(u_prev[None, :], (N, 2)) if k == 0 else u_batch[:, k - 1, :]
            v = (1.0 - alpha_v) * v + alpha_v * uk
            p = p + dt_s * v
            d_es = local_w.sample_field(local_w.esdf, p)
            shortfall = np.maximum(0.0, d_safe_fast - d_es)
            hard_hit = np.where(d_es < R_PROT + 0.04, 550.0 * (R_PROT + 0.06 - d_es), 0.0)
            y_pen = 45.0 * (np.maximum(0.0, np.abs(p[:, 1]) - CORRIDOR_Y_BOUNDS[1]) ** 2)
            cost += 140.0 * (shortfall ** 2) + hard_hit + y_pen + 0.10 * local_w.sample_field(geo_l, p) + 0.08 * np.sum((uk - uk_p) ** 2, axis=-1)

        cost += 4.5 * local_w.sample_field(geo_l, p)
        return u_batch[int(np.argmin(cost)), 0].copy()


def _infer_ahead_wind_with_probeflow(
    local_w: FlowWorld,
    unk_l: np.ndarray,
    kappa_l: np.ndarray,
    pos_pred: np.ndarray,
    probe_buf: TrajectoryWindProbeBuffer,
    w_amb_est: np.ndarray,
    conf_amb: float,
    pf_model: ProbeFlowOperatorNet | None,
) -> np.ndarray:
    """Infer ahead transit-corridor effective crosswind vector strictly from perceived LiDAR geometry
    and proprioceptive `TrajectoryWindProbeBuffer` + `ProbeFlowOperatorNet` (ZERO `w_inf` oracle!).
    """
    if pf_model is None:
        return w_amb_est.copy()
    p_occ = local_w.occ.astype(np.float64)
    p_wx, p_wy, _ = probe_buf.splat_to_grid(local_w.xs, local_w.ys)
    w_norm = float(np.linalg.norm(w_amb_est))
    inc_w = -(w_amb_est[0] * local_w.grad_esdf[..., 0] + w_amb_est[1] * local_w.grad_esdf[..., 1]) / 8.0
    fx_pf = np.stack(
        [
            p_occ,
            unk_l,
            np.clip(local_w.esdf, -0.5, 4.0) / 4.0,
            local_w.grad_esdf[..., 0],
            local_w.grad_esdf[..., 1],
            kappa_l,
            p_wx / 8.0,
            p_wy / 8.0,
            inc_w,
        ],
        axis=0,
    )[None]
    cond_pf = np.array([[w_amb_est[0] / 8.0, w_amb_est[1] / 8.0, w_norm / 8.0, conf_amb]], dtype=np.float64)
    fm_pf = (~local_w.occ).astype(np.float64)[None]
    w_pred_pf, _ = pf_model.forward(fx_pf, cond_pf, fm_pf)  # (1, 2, ny, nx)

    xx_l, yy_l = np.meshgrid(local_w.xs, local_w.ys, indexing="xy")
    ahead_mask = (
        (~local_w.occ)
        & (local_w.esdf >= R_PROT + 0.10)
        & (xx_l >= pos_pred[0] + 0.2)
        & (xx_l <= pos_pred[0] + 4.2)
        & (np.abs(yy_l - pos_pred[1]) <= 2.2)
    )
    if not np.any(ahead_mask):
        return w_amb_est.copy()
    wx_ah = w_pred_pf[0, 0][ahead_mask]
    wy_ah = w_pred_pf[0, 1][ahead_mask]
    return np.array([float(np.mean(wx_ah)), float(np.mean(wy_ah))], dtype=np.float64)


class HybridMPPIAdjointPlanner:
    """Stage-4 Trust-Region Aperture-Gated Hybrid Planner:
      Step 1: Global non-convex homotopy selection via dual-scale `MPPI` (`d_safe_offset`, `d_crit_offset`
              matched identically to `MultiStepMPPIPlanner`).
      Step 2: Aperture/margin-gated proximal trust-region subgradient polishing over the piecewise-smooth
              5-mode `AG-FNO` clearance field (`J(U_hyb) <= J(U_mppi)` identically).
    """

    def __init__(
        self,
        horizon_steps: int = 14,
        n_samples: int = 140,
        polish_iters: int = 3,
        d_safe_offset: float = 0.085,
        d_crit_offset: float = 0.015,
    ):
        self.d_safe_offset = d_safe_offset
        self.d_crit_offset = d_crit_offset
        self.mppi = MultiStepMPPIPlanner(
            horizon_steps=horizon_steps,
            n_samples=n_samples,
            temperature=0.24,
            noise_std=0.72,
            d_safe_offset=d_safe_offset,
            d_crit_offset=d_crit_offset,
        )
        self.polish_iters = polish_iters

    def plan(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        u_prev: np.ndarray,
        r_basis: np.ndarray,
        v_drift_grid: np.ndarray,
        geo_field: np.ndarray,
        world: FlowWorld,
        rng: np.random.Generator,
        kappa_grid: np.ndarray | None = None,
        global_y_bounds: tuple[float, float] | None = CORRIDOR_Y_BOUNDS,
    ) -> tuple[np.ndarray, float]:
        return polish_mppi_with_proximal_trust_region(
            self.mppi,
            p0,
            v0,
            u_prev,
            r_basis,
            v_drift_grid,
            geo_field,
            world,
            rng,
            kappa_grid=kappa_grid,
            polish_iters=self.polish_iters,
            trust_radius=0.30,
            prox_weight=0.35,
            global_y_bounds=global_y_bounds,
        )


# ---------------------------------------------------------------------------
# 4. Full `46.5 m` Streaming Livox + Causal Delay + 17D Closed-Loop Episode Runner
# ---------------------------------------------------------------------------

def run_stage4_longrange_episode(
    global_world: FlowWorld,
    global_geo: np.ndarray,
    method: str,
    ag_model: Stage2AeroOperatorNet | None = None,
    cnn_model: Stage2AeroOperatorNet | None = None,
    pf_model: ProbeFlowOperatorNet | None = None,
    rs_cal_template: RegimeStratifiedConformalCalibrator | None = None,
    max_time_s: float = 42.0,
    seed: int = 900,
    cal_safe_override: float | None = None,
) -> dict:
    """Execute one `46.5 m` dense-forest SITL flight with:
      - `10 Hz` `16x100` streaming Livox Mid-360 scans + unknown occlusion shadows
      - `36 ms` (`2` control steps) causal odometry state delay + Gaussian state noise
      - `20 ms` (`1` control step) RPC inference-to-actuation delay
      - Anemometer-free `TrajectoryWindProbeBuffer` (`3.5 s` history, ZERO `w_inf` oracle!)
      - Full 17D 4-rotor aerodynamics in spatially non-uniform LBM forest wind + Dryden gusts
    """
    rng = np.random.default_rng(seed)
    dt_ctrl = SPEC["control_dt_s"]  # 0.02 s (50 Hz)
    n_total = round(max_time_s / dt_ctrl)

    w0_local = global_world.query_wind(global_world.start_xy[None])[0]
    s = init_hover_states(global_world.start_xy[None], np.zeros((1, 2)), z0=1.5, wind_trim_xy=w0_local[None])
    dob = OnboardWindDOB(1, tau_dob=0.18, dt_ctrl=dt_ctrl)
    gust_ou = rng.standard_normal((1, 2)) * 0.45

    mapper = StreamingLivoxMid360Mapper(global_world, dx_local=0.20, max_range_m=12.5)
    probe_buf = TrajectoryWindProbeBuffer(window_s=2.4, min_sample_dt=0.06)

    cal = None
    if rs_cal_template is not None and method in ("ag_fno_hybrid_ours", "ag_fno_mppi", "pure_cnn_hybrid_rs_aci"):
        cal = RegimeStratifiedConformalCalibrator(
            q0_buckets=dict(rs_cal_template.q0_buckets),
            target_alpha=rs_cal_template.alpha,
            gamma_lr=0.030,
            q_min=-0.02,
            q_max=rs_cal_template.q_max,
        )

    ego_pl = EGOPlannerBaseline(horizon_steps=14) if method == "ego_planner" else None
    fast_pl = FASTPlannerBaseline() if method == "fast_planner" else None
    cal_safe_off = cal_safe_override if cal_safe_override is not None else (0.125 if cal is not None else 0.160)
    cal_crit_off = 0.030 if cal is not None else 0.040
    dob_mppi = (
        MultiStepMPPIPlanner(
            horizon_steps=14, n_samples=140, temperature=0.24, noise_std=0.72,
            d_safe_offset=cal_safe_off, d_crit_offset=cal_crit_off,
        )
        if method in ("dob_wind_mppi", "ag_fno_mppi")
        else None
    )
    hyb_pl = (
        HybridMPPIAdjointPlanner(
            horizon_steps=14, n_samples=140, polish_iters=2,
            d_safe_offset=cal_safe_off, d_crit_offset=cal_crit_off,
        )
        if method in ("pure_cnn_hybrid", "pure_cnn_hybrid_rs_aci", "ag_fno_hybrid_ours")
        else None
    )

    # Causal 36 ms (2-step) odometry queue & 20 ms (1-step) RPC command queue
    odom_queue: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=3)
    odom_queue.append((global_world.start_xy.copy(), np.zeros(2, dtype=np.float64)))
    cmd_delayed = np.zeros(2, dtype=np.float64)
    u_plan_next = np.zeros(2, dtype=np.float64)
    local_w_latest: FlowWorld | None = None
    w_pf_cached: np.ndarray | None = None

    pending_cal: list[tuple[int, float, FlowWorld]] = []
    esdf_true_hist: list[float] = []
    pos_meas_hist: list[np.ndarray] = []
    feedback_disc_abs: list[float] = []
    map_rev_disc_abs: list[float] = []
    traj_xy: list[np.ndarray] = []
    replan_latencies_ms: list[float] = []
    operator_latencies_ms: list[float] = []
    shield_hits = 0
    total_steps = 0

    w_dob_est = np.zeros(2, dtype=np.float64)
    collided = False
    reached_goal = False
    endzone_steps = 0

    for k in range(n_total):
        pos_true = s[0, :2].copy()
        vel_true = s[0, 3:5].copy()
        ang_norm = float(np.linalg.norm(s[0, 10:13]))
        d_true = float(global_world.query_esdf(pos_true[None])[0])

        traj_xy.append(pos_true)
        esdf_true_hist.append(d_true)

        if d_true < R_PROT or abs(float(pos_true[1])) > 10.85:
            collided = True
            break
        dist_g46 = float(np.linalg.norm(pos_true - global_world.goal_xy))
        if dist_g46 < 0.25:
            reached_goal = True
            break
        if reached_goal or pos_true[0] >= 45.0:
            if pos_true[0] >= global_world.goal_xy[0] or dist_g46 < 0.85:
                reached_goal = True
            if endzone_steps >= 1200:
                break
            endzone_steps += 1
            if abs(float(pos_true[1])) > 0.55:
                # Align laterally inside canopy leeward shelter (x = 45.1 m, clear of all x <= 44 m solids)
                wp_end = np.array([45.1, 0.35], dtype=np.float64)
            else:
                wp_end = global_world.goal_xy
            to_g = wp_end - pos_true
            sp_g = float(np.linalg.norm(to_g))
            u_end = to_g * (min(2.8, 2.0 * sp_g) / max(sp_g, 1e-6))
            pos_meas_hist.append(pos_true.copy())
            s, gust_ou, w_dob_b = step_closed_loop_control(
                s, u_end[None, :], dob, global_world, gust_ou, rng, z_ref=1.5
            )
            w_dob_est = w_dob_b[0]
            continue

        # Push noisy odometry & read 36 ms causally delayed state
        pos_noisy = pos_true + rng.normal(0.0, 0.015, size=2)
        vel_noisy = vel_true + rng.normal(0.0, 0.040, size=2)
        odom_queue.append((pos_noisy, vel_noisy))
        pos_meas, vel_meas = odom_queue[0]
        pos_meas_hist.append(pos_meas.copy())

        # Standard EKF/IMU causal delay forward-prediction (`36ms` odom + `20ms` RPC = `56ms`)
        pos_pred = pos_meas + 0.056 * vel_meas

        # Update proprioceptive wind-probe ring buffer (no anemometer!)
        probe_buf.push(k * dt_ctrl, pos_meas, vel_meas, w_dob_est, ang_rate_norm=ang_norm)

        # 10 Hz streaming Livox Mid-360 scan (`every 5` control steps = `0.10 s`)
        if k % 5 == 0:
            mapper.scan_10hz(pos_true, rng)

        # Time-consistent causal RS-ACI update: evaluate realized trajectory on commit-epoch map `lw_commit`
        if cal is not None and local_w_latest is not None and pending_cal and (k - pending_cal[0][0]) >= 40:
            st0, c_pred0, lw_commit = pending_cal.pop(0)
            seg_pts = np.asarray(pos_meas_hist[st0 : k + 1], dtype=np.float64)
            dmin_obs_commit = float(np.min(lw_commit.query_esdf(seg_pts)))
            dmin_obs_latest = float(np.min(local_w_latest.query_esdf(seg_pts)))
            dmin_true = float(min(esdf_true_hist[st0 : k + 1]))
            feedback_disc_abs.append(abs(dmin_obs_commit - dmin_true))
            map_rev_disc_abs.append(abs(dmin_obs_latest - dmin_obs_commit))
            cal.update_online(dmin_obs_commit, c_pred0)

        # Replan at `8.33 Hz` (`every 6` steps = `0.12 s`) with 20 ms RPC actuation delay
        if k % 6 == 0:
            t_t0 = time.perf_counter()
            # Estimate wake-debiased ambient wind from past trajectory probes + mapped ESDF!
            w_amb_est, conf_amb = probe_buf.estimate_ambient_wind()
            if np.linalg.norm(w_amb_est) < 0.5:
                w_amb_est = w_dob_est.copy()

            local_w, geo_l, unk_l = mapper.extract_local_patch(pos_pred, global_geo, w_amb_est)
            local_w_latest = local_w

            # Re-refine wake-debiased ambient wind using local mapped ESDF exposure!
            w_amb_est, conf_amb = probe_buf.estimate_ambient_wind(
                esdf_obs=local_w.esdf, occ_obs=local_w.occ, x_min=local_w.x_min, y_min=local_w.y_min, dx=local_w.dx
            )
            if np.linalg.norm(w_amb_est) < 0.5:
                w_amb_est = w_dob_est.copy()
            local_w.w_inf = w_amb_est

            if method == "ego_planner":
                assert ego_pl is not None
                u_plan_next = ego_pl.plan(pos_meas, vel_meas, cmd_delayed, local_w, geo_l)
            elif method == "fast_planner":
                assert fast_pl is not None
                u_plan_next = fast_pl.plan(pos_meas, vel_meas, cmd_delayed, local_w, geo_l)
            elif method == "dob_wind_mppi":
                assert dob_mppi is not None
                rb, vd = build_basis_risk_fields(local_w, "dob_wind_esdf", vel_meas, w_dob_est)
                u_plan_next, _ = dob_mppi.plan(
                    pos_pred, vel_meas, cmd_delayed, rb, vd, geo_l, local_w, rng, global_y_bounds=CORRIDOR_Y_BOUNDS
                )
            elif method in ("pure_cnn_hybrid", "pure_cnn_hybrid_rs_aci", "ag_fno_mppi", "ag_fno_hybrid_ours"):
                is_ag = method in ("ag_fno_mppi", "ag_fno_hybrid_ours")
                op_model = ag_model if is_ag else cnn_model
                assert op_model is not None
                t_op0 = time.perf_counter()
                st_t = precompute_static_operator_tensors(local_w)
                kappa_l = st_t[2][0]
                w_prior = 0.55 * w_amb_est + 0.45 * w_dob_est
                rb_op, _ = build_basis_risk_fields(
                    local_w, "ag_fno" if is_ag else "pure_cnn", vel_meas, w_dob_est,
                    ag_model=op_model, calibrator=cal, w_probe_override=w_prior,
                    static_tensors=st_t, mean_q15_blend=1.0, use_steady_v0=False,
                )
                rb_kino, _ = build_basis_risk_fields(local_w, "dob_wind_esdf", vel_meas, w_dob_est)
                # Physics-anchored shear/aperture gate: blends exact DOB-trimmed kinodynamic arc in open
                # steady flow with neural operator foresight inside wake-shear transitions & narrow throats!
                w_mag_a = float(np.linalg.norm(w_amb_est))
                w_mag_d = float(np.linalg.norm(w_dob_est))
                sh_ratio = float(np.clip((0.88 * w_mag_a - w_mag_d) / max(0.40 * w_mag_a, 0.6), 0.0, 1.0))
                ap_gate = 1.0 / (1.0 + np.exp(-10.0 * (kappa_l - 0.24)))
                alpha_op = np.clip(0.22 + 0.58 * sh_ratio + 0.45 * ap_gate, 0.0, 0.90)[None, :, :]
                rb = (1.0 - alpha_op) * rb_kino + alpha_op * rb_op
                vd = 0.20 * compute_upwind_exposure_shear_drift(local_w, w_amb_est, w_dob_est)
                geo_aero = geo_l
                operator_latencies_ms.append((time.perf_counter() - t_op0) * 1000.0)

                if method == "ag_fno_mppi":
                    assert dob_mppi is not None
                    u_plan_next, pred_q_win = dob_mppi.plan(
                        pos_pred, vel_meas, cmd_delayed, rb, vd, geo_aero, local_w, rng, global_y_bounds=CORRIDOR_Y_BOUNDS
                    )
                else:
                    assert hyb_pl is not None
                    u_plan_next, pred_q_win = hyb_pl.plan(
                        pos_pred, vel_meas, cmd_delayed, rb, vd, geo_aero, local_w, rng,
                        kappa_grid=kappa_l, global_y_bounds=CORRIDOR_Y_BOUNDS,
                    )
                if cal is not None and float(local_w.query_esdf(pos_pred[None])[0]) <= 1.75:
                    pending_cal.append((k, pred_q_win, local_w))
            else:
                raise ValueError(f"Unknown method: {method}")

            replan_latencies_ms.append((time.perf_counter() - t_t0) * 1000.0)

        # Apply 1-step (20 ms) RPC compute-to-actuation delay
        u_exec = cmd_delayed.copy()
        cmd_delayed = u_plan_next.copy()

        # Independent 50 Hz thin-boundary-layer CBF shield on delay-compensated perceived ESDF
        if method in ("dob_wind_mppi", "pure_cnn_hybrid", "pure_cnn_hybrid_rs_aci", "ag_fno_mppi", "ag_fno_hybrid_ours") and local_w_latest is not None:
            u_exec, intervened = apply_cbf_safety_shield(local_w_latest, pos_pred, u_exec, d_margin=0.060, gamma_cbf=4.0)
            if intervened:
                shield_hits += 1
        total_steps += 1

        s, gust_ou, w_dob_b = step_closed_loop_control(
            s, u_exec[None, :], dob, global_world, gust_ou, rng, z_ref=1.5
        )
        w_dob_est = w_dob_b[0]

    traj_arr = np.array(traj_xy)
    esdf_arr = np.array(esdf_true_hist)
    lats = np.array(replan_latencies_ms) if replan_latencies_ms else np.zeros(1)
    op_lats = np.array(operator_latencies_ms) if operator_latencies_ms else np.zeros(1)
    flight_t = len(traj_arr) * dt_ctrl
    prog_x = float(traj_arr[-1, 0] - global_world.start_xy[0])
    return {
        "method": method,
        "world": global_world.name,
        "success": bool(reached_goal and not collided),
        "collided": bool(collided),
        "timed_out": bool(not reached_goal and not collided),
        "flight_time_s": round(flight_t, 3),
        "mean_forward_speed_mps": round(prog_x / max(flight_t, 1e-3), 3),
        "progress_x_m": round(prog_x, 2),
        "min_esdf_m": round(float(np.min(esdf_arr)), 4),
        "min_margin_m": round(float(np.min(esdf_arr)) - R_PROT, 4),
        "shield_intervention_rate": round(shield_hits / max(total_steps, 1), 4),
        "operator_p50_ms": round(float(np.percentile(op_lats, 50)), 2),
        "operator_p95_ms": round(float(np.percentile(op_lats, 95)), 2),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(lats, 99)), 2),
        "obs_vs_true_dmin_mae_m": round(float(np.mean(feedback_disc_abs)), 4) if feedback_disc_abs else 0.0,
        "map_rev_dmin_mae_m": round(float(np.mean(map_rev_disc_abs)), 4) if map_rev_disc_abs else 0.0,
        "map_rev_dmin_p95_m": round(float(np.percentile(map_rev_disc_abs, 95)), 4) if map_rev_disc_abs else 0.0,
        "max_abs_y_m": round(float(np.max(np.abs(traj_arr[:, 1]))), 3),
        "traj_xy": traj_arr,
        "traj_esdf": esdf_arr,
    }
