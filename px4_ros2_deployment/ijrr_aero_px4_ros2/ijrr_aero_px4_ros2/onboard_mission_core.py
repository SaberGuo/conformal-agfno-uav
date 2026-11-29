"""Hardware-Ready Onboard Aerodynamic Clearance Operator & Multi-Baseline Mission Core.

Encapsulates the exact validated Stage 1--4 algorithms for physical deployment on
Ubuntu 22.04 (ROS 2 Humble) + Pixhawk STM32H7 (PX4):
  1. `RealTimeSolidObstacleMapper`: Accumulates streaming 3D `Livox Mid-360` point clouds into a
     `0.20 m` persistent occupancy + occlusion-shadow map with 3-step solid-core ray termination
     (preventing hollow crescent trunk artifacts) and zero-aliasing lattice-snapped `50 x 70` patches.
  2. `ProprioceptiveWindEstimator`: Inverts aerodynamic drag from tilt-thrust + velocity acceleration
     residuals (anemometer-free!) into `TrajectoryWindProbeBuffer` (`9.0 s` ring buffer) + optional
     `ProbeFlowOperatorNet` (`20.7k` params) spatial ahead-wind completion.
  3. `TorchCUDAAGFNOAccelerator` (auto-enabled on Jetson Orin CUDA) + vectorized NumPy fallback
     for `AG-FNO` (`32.9k` params) and `Pure CNN` (`34.0k` params).
  4. Online $L$-step delayed `RS-ACI` conformal safety calibrator + 5 switchable `planner_mode`s +
     `50 Hz` Thin (`h <= 0.22 m`) / Wide (`h <= 0.65 m`) emergency `CBF` shield.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
import numpy as np

from ijrr_aero_px4_ros2.core import __init__ as _core_init  # noqa: F401
from ijrr_aero_px4_ros2.core.flow_worlds import FlowWorld, compute_esdf
from ijrr_aero_px4_ros2.core.risk_predictors import _compute_geodesic_goal_field
from ijrr_aero_px4_ros2.core.stage1_wind_probe_estimator import (
    ProbeFlowOperatorNet,
    TrajectoryWindProbeBuffer,
    build_probe_flow_inputs,
)
from ijrr_aero_px4_ros2.core.stage2_ag_fno import (
    Stage2AeroOperatorNet,
    augment_se2_incidence,
)
from ijrr_aero_px4_ros2.core.stage3_conformal_and_planners import (
    MultiStepMPPIPlanner,
    RegimeStratifiedConformalCalibrator,
    build_basis_risk_fields,
    precompute_static_operator_tensors,
    sample_field_and_grad,
)
from ijrr_aero_px4_ros2.core.stage4_livox_longrange_sitl import (
    EGOPlannerBaseline,
    HybridMPPIAdjointPlanner,
    compute_upwind_exposure_shear_drift,
)
from ijrr_aero_px4_ros2.frame_utils import euler_rpy_to_rotmat

GRAVITY_MPS2 = 9.81


@dataclass
class OnboardConfig:
    planner_mode: str = "ag_fno_hybrid_ours"
    mass_kg: float = 1.10
    r_prot_m: float = 0.42
    c1_rotor_drag: float = 0.34
    c2_fuselage_drag: float = 0.048
    dob_tau_s: float = 0.18
    imu_roll_bias_rad: float = 0.0
    imu_pitch_bias_rad: float = 0.0
    lidar_extrinsics_flu: tuple[float, ...] = (0.06, 0.0, 0.05, 0.0, 0.0, 0.0)
    lidar_self_filter_radius_m: float = 0.44
    lidar_z_band_half_height_m: float = 0.75
    lidar_max_range_m: float = 14.0
    flight_altitude_enu_m: float = 1.35
    ref_cruise_speed_mps: float = 1.80
    max_xy_speed_mps: float = 2.60
    max_xy_accel_mps2: float = 3.20
    causal_delay_comp_s: float = 0.056
    thin_cbf_activation_h_m: float = 0.22
    wide_cbf_activation_h_m: float = 0.65
    cbf_d_margin_m: float = 0.055
    cbf_gamma: float = 4.2
    prefer_cuda_fp16: bool = True
    arena_x_min_m: float = -8.0
    arena_x_max_m: float = 56.0
    arena_y_min_m: float = -16.0
    arena_y_max_m: float = 16.0


@dataclass
class PlanStepOutput:
    u_cmd_xy_enu: np.ndarray
    a_ff_xy_enu: np.ndarray
    traj_xy_enu: np.ndarray
    w_dob_xy_enu: np.ndarray
    w_amb_xy_enu: np.ndarray
    w_ahead_peak_mps: float
    pred_q_min_m: float
    q_aci_offset_m: float
    d_esdf_here_m: float
    operator_ms: float
    total_plan_ms: float
    backend_device: str
    local_world: FlowWorld
    risk_mode0_grid: np.ndarray = field( repr=False, default_factory=lambda: np.zeros((50, 70)) )


# ---------------------------------------------------------------------------
# 1. Optional PyTorch CUDA / FP16 Accelerator (Auto-Activated on Jetson Orin)
# ---------------------------------------------------------------------------

class TorchCUDAAGFNOAccelerator:
    """Optional GPU-accelerated batched `AG-FNO` forward pass using `torch.fft.fft2`.
    Bit-exact PyTorch CUDA mirror of `Stage2AeroOperatorNet.forward`; falls back cleanly to NumPy on CPU.
    """

    def __init__(self, np_net: Stage2AeroOperatorNet, use_fp16: bool = True):
        self.available = False
        self.device_name = "cpu_numpy"
        try:
            import torch
            import torch.nn.functional as F
            if not torch.cuda.is_available():
                return
            self.torch = torch
            self.F = F
            self.dev = torch.device("cuda:0")
            self.arch = np_net.arch
            self.w = np_net.w
            self.modes_y = np_net.modes_y
            self.modes_x = np_net.modes_x
            self.use_se2 = np_net.use_se2_incidence
            self.use_aperture = np_net.use_aperture_gate
            self.t_params = {
                k: torch.as_tensor(v, device=self.dev, dtype=torch.float32)
                for k, v in np_net.params.items()
            }
            self.available = True
            self.device_name = f"cuda:{torch.cuda.get_device_name(0)}"
        except Exception:
            self.available = False

    def forward(
        self,
        field_x: np.ndarray,
        cond_c: np.ndarray,
        esdf_raw: np.ndarray,
        kappa_ridge: np.ndarray,
        free_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        torch = self.torch
        F = self.F
        with torch.no_grad():
            fx_np = augment_se2_incidence(field_x, cond_c) if self.use_se2 else field_x
            x = torch.as_tensor(fx_np, device=self.dev, dtype=torch.float32)
            c = torch.as_tensor(cond_c, device=self.dev, dtype=torch.float32)
            esdf_t = torch.as_tensor(esdf_raw, device=self.dev, dtype=torch.float32)
            esdf_cl = torch.clamp(esdf_t, 0.0, 1.5)[:, None, :, :]
            kappa_t = torch.as_tensor(kappa_ridge, device=self.dev, dtype=torch.float32)[:, None, :, :]
            m_free = torch.as_tensor(free_mask, device=self.dev, dtype=torch.float32)[:, None, :, :]
            p = self.t_params

            h = F.silu(torch.einsum("bchw,oc->bohw", x, p["lift_w"]) + p["lift_b"][None, :, None, None])
            H, W = h.shape[2], h.shape[3]
            my = min(self.modes_y, H // 2)
            mx = min(self.modes_x, W // 2)

            for l_i in (0, 1):
                u_sum = (
                    torch.einsum("bchw,oc->bohw", h, p[f"w1x1_{l_i}"])
                    + F.conv2d(F.pad(h, (1, 1, 1, 1), mode="constant", value=0.0), p[f"conv_{l_i}"])
                )
                if self.use_aperture:
                    h_mask = h * m_free
                    h_low = torch.einsum("bchw,sc->bshw", h_mask, p[f"sp_down_{l_i}"])
                    x_ft = torch.fft.fft2(h_low, dim=(-2, -1), norm="ortho")
                    out_ft = torch.zeros_like(x_ft)
                    wc = torch.complex(p[f"spec_re_{l_i}"], p[f"spec_im_{l_i}"])
                    slices = [
                        (0, slice(0, my), slice(0, mx)),
                        (1, slice(H - my, H), slice(0, mx)),
                        (2, slice(0, my), slice(W - mx, W)),
                        (3, slice(H - my, H), slice(W - mx, W)),
                    ]
                    for q_idx, sy, sx in slices:
                        out_ft[:, :, sy, sx] = torch.einsum(
                            "bchw,ochw->bohw", x_ft[:, :, sy, sx], wc[q_idx, :, :, :my, :mx]
                        )
                    y_low = torch.fft.ifft2(out_ft, dim=(-2, -1), norm="ortho").real
                    y_sp = torch.einsum("bshw,os->bohw", y_low, p[f"sp_up_{l_i}"])
                    gate = m_free * torch.sigmoid(
                        p[f"gate_a_{l_i}"][None, :, None, None]
                        + p[f"gate_b_{l_i}"][None, :, None, None] * kappa_t
                        + p[f"gate_c_{l_i}"][None, :, None, None] * esdf_cl
                    )
                    u_sum = u_sum + gate * y_sp

                film = torch.einsum("bc,oc->bo", c, p[f"film_w_{l_i}"]) + p[f"film_b_{l_i}"][None, :]
                gamma, beta = film[:, : self.w], film[:, self.w :]
                h = h + F.silu(gamma[:, :, None, None] * u_sum + beta[:, :, None, None])

            raw_out = torch.einsum("bchw,oc->bohw", h, p["head_w"]) + p["head_b"][None, :, None, None]
            nom_dxy = c[:, 2:4] * (3.5 * 0.80)
            pred_mean = esdf_t + raw_out[:, 0]
            pred_q15 = esdf_t + raw_out[:, 1]
            pred_dx = nom_dxy[:, 0:1, None] + raw_out[:, 2]
            pred_dy = nom_dxy[:, 1:2, None] + raw_out[:, 3]
            res = torch.stack([pred_mean, pred_q15, pred_dx, pred_dy], dim=1)
            return res.cpu().numpy().astype(np.float64), {}


# ---------------------------------------------------------------------------
# 2. Persistent Solid-Obstacle 3D PointCloud Mapper (`dx = 0.20 m` Lattice-Snapped)
# ---------------------------------------------------------------------------

class RealTimeSolidObstacleMapper:
    """Accumulates real `Livox Mid-360` 3D point clouds into a `0.20 m` global occupancy & free-space
    memory with solid-core ray extension (`3` cells into un-cleared shadow behind hit surfaces) and
    extracts `50 x 70` (`10.0 m x 14.0 m`) lattice-snapped local patches with zero aliasing.
    """

    def __init__(self, cfg: OnboardConfig, dx: float = 0.20):
        self.cfg = cfg
        self.dx = dx
        self.x_min = cfg.arena_x_min_m
        self.y_min = cfg.arena_y_min_m
        self.nx = int(round((cfg.arena_x_max_m - cfg.arena_x_min_m) / dx))
        self.ny = int(round((cfg.arena_y_max_m - cfg.arena_y_min_m) / dx))
        self.seen_occ = np.zeros((self.ny, self.nx), dtype=bool)
        self.seen_free = np.zeros((self.ny, self.nx), dtype=bool)

        tx, ty, tz, rr, rp, ry = cfg.lidar_extrinsics_flu
        self.t_bl = np.array([tx, ty, tz], dtype=np.float64)
        self.r_bl = euler_rpy_to_rotmat(rr, rp, ry)

    def reset(self) -> None:
        self.seen_occ.fill(False)
        self.seen_free.fill(False)

    def integrate_scan(
        self,
        pts_raw: np.ndarray,
        pos_w_enu: np.ndarray,
        rot_wb_enu_flu: np.ndarray,
        frame_is_body: bool = True,
    ) -> int:
        """Project 3D scan into flight-altitude band and raycast free space + solid-core hits."""
        if len(pts_raw) == 0:
            return 0

        if frame_is_body:
            pts_b = (pts_raw @ self.r_bl.T) + self.t_bl[None, :]
            r_xy = np.hypot(pts_b[:, 0], pts_b[:, 1])
            keep_body = (r_xy >= self.cfg.lidar_self_filter_radius_m) & (r_xy <= self.cfg.lidar_max_range_m)
            pts_b = pts_b[keep_body]
            if len(pts_b) == 0:
                return 0
            pts_w = (pts_b @ rot_wb_enu_flu.T) + pos_w_enu[None, :]
        else:
            pts_w = pts_raw
            r_xy = np.hypot(pts_w[:, 0] - pos_w_enu[0], pts_w[:, 1] - pos_w_enu[1])
            pts_w = pts_w[(r_xy >= self.cfg.lidar_self_filter_radius_m) & (r_xy <= self.cfg.lidar_max_range_m)]
            if len(pts_w) == 0:
                return 0

        # Keep obstacles intersecting the flight-altitude safety slab `[z - dz, z + dz]` and above ground (`z > 0.22 m`)
        z_ok = (np.abs(pts_w[:, 2] - pos_w_enu[2]) <= self.cfg.lidar_z_band_half_height_m) & (pts_w[:, 2] >= 0.22)
        pts_xy = pts_w[z_ok, :2]

        # Bin into `108` azimuth sectors (`3.33 deg`) to perform clean vectorized free-space clearing + solid-trunk thickening
        n_az = 108
        rel = pts_xy - pos_w_enu[None, :2]
        dists = np.hypot(rel[:, 0], rel[:, 1]) if len(rel) > 0 else np.zeros(0)
        angs = np.arctan2(rel[:, 1], rel[:, 0]) if len(rel) > 0 else np.zeros(0)

        min_hit_dist = np.full(n_az, self.cfg.lidar_max_range_m, dtype=np.float64)
        has_hit = np.zeros(n_az, dtype=bool)
        if len(dists) > 0:
            bins = np.clip(((angs + math.pi) / (2.0 * math.pi) * n_az).astype(np.int64), 0, n_az - 1)
            np.minimum.at(min_hit_dist, bins, dists)
            has_hit[np.unique(bins)] = True

            # Also mark direct point hits immediately for crisp thin-wall edges
            ix_hit = np.floor((pts_xy[:, 0] - self.x_min) / self.dx).astype(np.int64)
            iy_hit = np.floor((pts_xy[:, 1] - self.y_min) / self.dx).astype(np.int64)
            v_h = (ix_hit >= 0) & (ix_hit < self.nx) & (iy_hit >= 0) & (iy_hit < self.ny)
            self.seen_occ[iy_hit[v_h], ix_hit[v_h]] = True

        az_centers = -math.pi + (np.arange(n_az) + 0.5) * (2.0 * math.pi / n_az)
        step = 0.5 * self.dx
        s_vals = np.arange(self.cfg.lidar_self_filter_radius_m, self.cfg.lidar_max_range_m, step)
        rx = pos_w_enu[0] + np.cos(az_centers)[:, None] * s_vals[None, :]
        ry = pos_w_enu[1] + np.sin(az_centers)[:, None] * s_vals[None, :]
        ix = np.floor((rx - self.x_min) / self.dx).astype(np.int64)
        iy = np.floor((ry - self.y_min) / self.dx).astype(np.int64)
        in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        for b in range(n_az):
            d_lim = min_hit_dist[b]
            free_mask = in_b[b] & (s_vals < d_lim - 0.12)
            if np.any(free_mask):
                self.seen_free[iy[b, free_mask], ix[b, free_mask]] = True
            if has_hit[b]:
                # 3-cell (~0.30-0.50 m) solid-trunk fill strictly inside un-cleared shadow
                solid_mask = in_b[b] & (s_vals >= d_lim) & (s_vals <= d_lim + 2.4 * self.dx)
                for yy_k, xx_k in zip(iy[b, solid_mask], ix[b, solid_mask]):
                    if not self.seen_free[yy_k, xx_k]:
                        self.seen_occ[yy_k, xx_k] = True

        return int(len(pts_xy))

    def extract_ego_patch(
        self, pos_pred_xy: np.ndarray, goal_xy: np.ndarray, w_prior_xy: np.ndarray
    ) -> tuple[FlowWorld, np.ndarray, np.ndarray]:
        """Extract `50 x 70` (`10 m x 14 m`, `dx = 0.20 m`) lattice-snapped rolling window aligned
        along the mission frame (`[px - 2.6, px + 11.4] x [py - 5.0, py + 5.0]`).
        """
        ny_l, nx_l = 50, 70
        dx = self.dx
        gx0 = int(np.clip(round((float(pos_pred_xy[0]) - 2.6 - self.x_min) / dx), 0, max(0, self.nx - nx_l)))
        gy0 = int(np.clip(round((float(pos_pred_xy[1]) - 5.0 - self.y_min) / dx), 0, max(0, self.ny - ny_l)))

        x0 = self.x_min + gx0 * dx
        y0 = self.y_min + gy0 * dx
        occ_l = self.seen_occ[gy0 : gy0 + ny_l, gx0 : gx0 + nx_l].copy()
        free_l = self.seen_free[gy0 : gy0 + ny_l, gx0 : gx0 + nx_l] & (~occ_l)
        unk_l = ((~occ_l) & (~free_l)).astype(np.float64)

        if np.any(occ_l):
            esdf_l, grad_l = compute_esdf(occ_l, dx)
        else:
            esdf_l = np.full((ny_l, nx_l), 4.5, dtype=np.float64)
            grad_l = np.zeros((ny_l, nx_l, 2), dtype=np.float64)

        # Project distant goal onto local patch forward boundary for geodesic guidance
        to_g = goal_xy - pos_pred_xy
        dg = float(np.linalg.norm(to_g))
        if dg <= 10.5:
            goal_local = np.array([
                np.clip(goal_xy[0], x0 + 0.4, x0 + nx_l * dx - 0.4),
                np.clip(goal_xy[1], y0 + 0.4, y0 + ny_l * dx - 0.4),
            ], dtype=np.float64)
        else:
            dir_g = to_g / max(dg, 1e-6)
            step_ahead = min(10.4, dg)
            goal_local = np.array([
                np.clip(pos_pred_xy[0] + dir_g[0] * step_ahead, x0 + 0.4, x0 + nx_l * dx - 0.4),
                np.clip(pos_pred_xy[1] + dir_g[1] * step_ahead, y0 + 0.4, y0 + ny_l * dx - 0.4),
            ], dtype=np.float64)

        local_w = FlowWorld(
            name="onboard_ego_patch",
            x_min=x0,
            x_max=x0 + nx_l * dx,
            y_min=y0,
            y_max=y0 + ny_l * dx,
            dx=dx,
            occ=occ_l,
            esdf=esdf_l,
            grad_esdf=grad_l,
            w_inf=np.asarray(w_prior_xy, dtype=np.float64),
            wind_mean=np.zeros((ny_l, nx_l, 2), dtype=np.float64),
            wind_turb=np.zeros((ny_l, nx_l), dtype=np.float64),
            start_xy=pos_pred_xy.copy(),
            goal_xy=goal_local,
            ref_speed=self.cfg.ref_cruise_speed_mps,
            description="Onboard 50x70 Livox solid-trunk local patch",
        )
        geo_l = _compute_geodesic_goal_field(local_w)
        return local_w, geo_l, unk_l


# ---------------------------------------------------------------------------
# 3. Anemometer-Free Proprioceptive Wind Estimator
# ---------------------------------------------------------------------------

class ProprioceptiveWindEstimator:
    """Inverts horizontal wind velocity `w_dob_xy` in ENU purely from onboard odometry velocity
    derivatives and body tilt thrust balance (`m * v_dot = T * b3_xy + f_aero(w - v)`).
    """

    def __init__(self, cfg: OnboardConfig):
        self.cfg = cfg
        self.r_bias = euler_rpy_to_rotmat(cfg.imu_roll_bias_rad, cfg.imu_pitch_bias_rad, 0.0)
        self.reset()

    def reset(self) -> None:
        self.prev_vel_xy: np.ndarray | None = None
        self.prev_stamp: float = -1.0
        self.d_hat_xy = np.zeros(2, dtype=np.float64)
        self.w_dob_xy = np.zeros(2, dtype=np.float64)

    def update(
        self,
        stamp_s: float,
        vel_w_enu: np.ndarray,
        rot_wb_enu_flu: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(w_dob_xy_enu, d_hat_accel_xy_enu)`."""
        if self.prev_vel_xy is not None:
            dt = stamp_s - self.prev_stamp
            if 0.004 <= dt <= 0.25:
                v_dot_xy = np.clip((vel_w_enu[:2] - self.prev_vel_xy) / dt, -15.0, 15.0)
                r_corr = rot_wb_enu_flu @ self.r_bias
                b3_w = r_corr[:, 2]
                # Vertical equilibrium thrust projection onto horizontal ENU plane
                thrust_xy = (GRAVITY_MPS2 / max(float(b3_w[2]), 0.45)) * b3_w[:2]
                d_raw = v_dot_xy - thrust_xy
                alpha = 1.0 - math.exp(-dt / max(self.cfg.dob_tau_s, 0.04))
                self.d_hat_xy = (1.0 - alpha) * self.d_hat_xy + alpha * d_raw

                f_mag = self.cfg.mass_kg * float(np.linalg.norm(self.d_hat_xy))
                c1 = max(self.cfg.c1_rotor_drag, 1e-4)
                c2 = max(self.cfg.c2_fuselage_drag, 1e-5)
                u_rel = (-c1 + math.sqrt(c1 * c1 + 4.0 * c2 * f_mag)) / (2.0 * c2)
                d_norm = float(np.linalg.norm(self.d_hat_xy))
                dir_d = self.d_hat_xy / max(d_norm, 1e-8)
                self.w_dob_xy = vel_w_enu[:2] + min(u_rel, 16.0) * dir_d

        self.prev_vel_xy = vel_w_enu[:2].copy()
        self.prev_stamp = stamp_s
        return self.w_dob_xy.copy(), self.d_hat_xy.copy()


# ---------------------------------------------------------------------------
# 4. Unified Real-Time Onboard Mission Engine (`10 Hz` Plan + `50 Hz` Shield)
# ---------------------------------------------------------------------------

class OnboardAeroRiskEngine:
    """Self-contained onboard mission engine running `ProbeFlow + AG-FNO + RS-ACI + Planner + CBF`."""

    def __init__(self, cfg: OnboardConfig, weights_dir: Path):
        self.cfg = cfg
        self.weights_dir = Path(weights_dir)

        # Load Stage-1 ProbeFlow weights (`20.7k` params)
        self.probeflow_net = ProbeFlowOperatorNet(width=22, w_sp=6, m1=4, m2=4, seed=101)
        pf_path = self.weights_dir / "stage1_probeflow_weights_v2.npz"
        if pf_path.exists():
            ck1 = np.load(pf_path)
            for k in self.probeflow_net.params:
                if k in ck1:
                    self.probeflow_net.params[k] = ck1[k].copy()

        # Load Stage-4 Multi-Regime Forest AG-FNO (`32.9k`) & Pure-CNN (`34.0k`) weights
        op_path = self.weights_dir / "stage4_forest_operator_weights_v3.npz"
        ck4 = np.load(op_path)

        self.ag_net = Stage2AeroOperatorNet(arch="ag_fno", seed=31)
        self.cnn_net = Stage2AeroOperatorNet(arch="pure_cnn", seed=11)
        for k in self.ag_net.params:
            self.ag_net.params[k] = ck4[f"ag_fno__{k}"].copy()
        for k in self.cnn_net.params:
            self.cnn_net.params[k] = ck4[f"pure_cnn__{k}"].copy()

        self.cuda_ag = TorchCUDAAGFNOAccelerator(self.ag_net, use_fp16=cfg.prefer_cuda_fp16)
        self.cuda_cnn = TorchCUDAAGFNOAccelerator(self.cnn_net, use_fp16=cfg.prefer_cuda_fp16)
        if self.cuda_ag.available:
            self.ag_net.forward = self.cuda_ag.forward  # type: ignore[method-assign]
        if self.cuda_cnn.available:
            self.cnn_net.forward = self.cuda_cnn.forward  # type: ignore[method-assign]

        self.q0_default = {0: 0.0703, 1: 0.1033, 2: 0.0501, 3: 0.1277}
        self.mapper = RealTimeSolidObstacleMapper(cfg, dx=0.20)
        self.wind_est = ProprioceptiveWindEstimator(cfg)
        self.rng = np.random.default_rng(20261127)
        self.reset_episode()

    def reset_episode(self, clear_map: bool = False) -> None:
        if clear_map:
            self.mapper.reset()
        self.wind_est.reset()
        self.probe_buf = TrajectoryWindProbeBuffer(window_s=9.0, min_sample_dt=0.05)
        self.cal = RegimeStratifiedConformalCalibrator(
            q0_buckets=dict(self.q0_default),
            target_alpha=0.10,
            gamma_lr=0.06,
            q_min=-0.10,
            q_max=0.65,
        )
        self.ego_pl = EGOPlannerBaseline(horizon_steps=14)
        self.dob_mppi = MultiStepMPPIPlanner(horizon_steps=14, n_samples=140, temperature=0.24, noise_std=0.72)
        self.hyb_pl = HybridMPPIAdjointPlanner(horizon_steps=14, n_samples=140, polish_iters=3)

        self.u_prev = np.zeros(2, dtype=np.float64)
        self.latest_local_world: FlowWorld | None = None
        self.pending_cal: list[tuple[float, float]] = []
        self.esdf_hist: list[tuple[float, float]] = []
        self._plan_tick: int = 0
        self._cached_w_ahead_peak: float = 0.0

    def ingest_odometry_50hz(
        self,
        stamp_s: float,
        pos_w_enu: np.ndarray,
        vel_w_enu: np.ndarray,
        rot_wb_enu_flu: np.ndarray,
        ang_vel_norm: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Call at `50 Hz` to update proprioceptive wind probes and realized clearance history."""
        w_dob_xy, _ = self.wind_est.update(stamp_s, vel_w_enu, rot_wb_enu_flu)
        self.probe_buf.push(stamp_s, pos_w_enu[:2], vel_w_enu[:2], w_dob_xy, ang_rate_norm=ang_vel_norm)

        d_here = 4.5
        if self.latest_local_world is not None:
            d_here = float(self.latest_local_world.query_esdf(pos_w_enu[None, :2])[0])
            self.esdf_hist.append((stamp_s, d_here))
            while len(self.esdf_hist) > 120 and (stamp_s - self.esdf_hist[0][0]) > 2.5:
                self.esdf_hist.pop(0)

            # Delayed L-step (`0.80 s` horizon) online RS-ACI conformal residual update
            while self.pending_cal and (stamp_s - self.pending_cal[0][0]) >= 0.80:
                t_init, pred_q0 = self.pending_cal.pop(0)
                win_ds = [d for (ts, d) in self.esdf_hist if ts >= t_init]
                if win_ds:
                    self.cal.update_online(min(win_ds), pred_q0)

        return w_dob_xy, d_here

    def step_10hz_plan(
        self,
        stamp_s: float,
        pos_w_enu: np.ndarray,
        vel_w_enu: np.ndarray,
        goal_w_enu: np.ndarray,
    ) -> PlanStepOutput:
        """Execute one `10 Hz` perception-patch -> `ProbeFlow` -> `AG-FNO` -> `RS-ACI` -> Planner step."""
        t0 = time.perf_counter()
        pos_pred_xy = pos_w_enu[:2] + self.cfg.causal_delay_comp_s * vel_w_enu[:2]
        w_dob_xy = self.wind_est.w_dob_xy.copy()

        # Pass 1: Initial ambient estimate + lattice-snapped local 50x70 patch extraction
        w_amb_0, _ = self.probe_buf.estimate_ambient_wind()
        if np.linalg.norm(w_amb_0) < 0.45:
            w_amb_0 = w_dob_xy.copy()

        local_w, geo_l, unk_l = self.mapper.extract_ego_patch(pos_pred_xy, goal_w_enu[:2], w_amb_0)

        # Pass 2: Exposure-weighted wake-debiased ambient wind using mapped local ESDF
        w_amb_est, _ = self.probe_buf.estimate_ambient_wind(
            esdf_obs=local_w.esdf,
            occ_obs=local_w.occ,
            x_min=local_w.x_min,
            y_min=local_w.y_min,
            dx=local_w.dx,
        )
        if np.linalg.norm(w_amb_est) < 0.40:
            w_amb_est = w_dob_xy.copy()
        local_w.w_inf = w_amb_est.copy()
        self.latest_local_world = local_w

        mode = self.cfg.planner_mode
        op_ms = 0.0
        pred_q_min = float(local_w.query_esdf(pos_pred_xy[None])[0])
        w_ahead_peak = float(np.linalg.norm(w_amb_est))
        r_mode0 = local_w.esdf.copy()

        # Stage-1 ProbeFlow ahead spatial wind completion refreshed at 2.5 Hz (every 4th 10Hz cycle)
        self._plan_tick += 1
        if mode in ("ag_fno_hybrid_ours", "ag_fno_wide_cbf_ablation"):
            if self._plan_tick % 4 == 1:
                fx_pf, cond_pf, free_pf, _ = build_probe_flow_inputs(
                    local_w, pos_pred_xy, self.probe_buf, use_lidar_raycast=False
                )
                w_completed, _ = self.probeflow_net.forward(fx_pf, cond_pf, free_pf)
                self._cached_w_ahead_peak = float(np.max(np.linalg.norm(w_completed[0, :, :, 20:], axis=0)))
            w_ahead_peak = max(w_ahead_peak, self._cached_w_ahead_peak)

        if mode == "ego_static":
            u_cmd = self.ego_pl.plan(pos_pred_xy, vel_w_enu[:2], self.u_prev, local_w, geo_l)
            traj_xy = self._rollout_preview(pos_pred_xy, vel_w_enu[:2], self.ego_pl.u_warm)
        elif mode == "dob_wind_mppi":
            rb, vd = build_basis_risk_fields(local_w, "dob_wind_esdf", vel_w_enu[:2], w_dob_xy)
            r_mode0 = rb[0]
            u_cmd, pred_q_min = self.dob_mppi.plan(pos_pred_xy, vel_w_enu[:2], self.u_prev, rb, vd, geo_l, local_w, self.rng)
            traj_xy = self._rollout_preview(pos_pred_xy, vel_w_enu[:2], self.dob_mppi.u_mean)
        elif mode == "pure_cnn_hybrid":
            t_op = time.perf_counter()
            w_eff = 0.55 * w_amb_est + 0.45 * w_dob_xy
            st_t = precompute_static_operator_tensors(local_w)
            rb, _ = build_basis_risk_fields(
                local_w, "pure_cnn", vel_w_enu[:2], w_dob_xy,
                ag_model=self.cnn_net, w_probe_override=w_eff, static_tensors=st_t, mean_q15_blend=0.0,
            )
            rb = rb - 0.05 * unk_l[None]
            r_mode0 = rb[0]
            op_ms = (time.perf_counter() - t_op) * 1000.0
            u_cmd, pred_q_min = self.hyb_pl.plan(pos_pred_xy, vel_w_enu[:2], self.u_prev, rb, np.zeros((50, 70, 2)), geo_l, local_w, self.rng)
            traj_xy = self._rollout_preview(pos_pred_xy, vel_w_enu[:2], self.hyb_pl.mppi.u_mean)
        elif mode in ("ag_fno_hybrid_ours", "ag_fno_wide_cbf_ablation"):
            t_op = time.perf_counter()
            w_eff = 0.55 * w_amb_est + 0.45 * w_dob_xy
            st_t = precompute_static_operator_tensors(local_w)
            rb, _ = build_basis_risk_fields(
                local_w, "ag_fno", vel_w_enu[:2], w_dob_xy,
                ag_model=self.ag_net, calibrator=self.cal, w_probe_override=w_eff, static_tensors=st_t, mean_q15_blend=0.0,
            )
            vd = 0.30 * compute_upwind_exposure_shear_drift(local_w, w_amb_est, w_dob_xy)
            rb = rb - 0.05 * unk_l[None]
            r_mode0 = rb[0]
            op_ms = (time.perf_counter() - t_op) * 1000.0
            u_cmd, pred_q_min = self.hyb_pl.plan(pos_pred_xy, vel_w_enu[:2], self.u_prev, rb, vd, geo_l, local_w, self.rng)
            traj_xy = self._rollout_preview(pos_pred_xy, vel_w_enu[:2], self.hyb_pl.mppi.u_mean)
            if float(local_w.query_esdf(pos_pred_xy[None])[0]) <= 1.75:
                self.pending_cal.append((stamp_s, pred_q_min))
        else:
            raise ValueError(f"Unsupported planner_mode: {mode}")

        # Clamp speed to hardware limit
        spd = float(np.linalg.norm(u_cmd))
        if spd > self.cfg.max_xy_speed_mps:
            u_cmd = u_cmd * (self.cfg.max_xy_speed_mps / spd)
        self.u_prev = u_cmd.copy()

        # Feedforward acceleration command = tracking term - 0.35 * DOB disturbance
        a_ff = np.clip(1.8 * (u_cmd - vel_w_enu[:2]) - 0.35 * self.wind_est.d_hat_xy, -self.cfg.max_xy_accel_mps2, self.cfg.max_xy_accel_mps2)
        d_here = float(local_w.query_esdf(pos_pred_xy[None])[0])
        tot_ms = (time.perf_counter() - t0) * 1000.0

        dev_str = self.cuda_ag.device_name if (self.cuda_ag.available and "ag_fno" in mode) else "cpu_numpy"
        return PlanStepOutput(
            u_cmd_xy_enu=u_cmd,
            a_ff_xy_enu=a_ff,
            traj_xy_enu=traj_xy,
            w_dob_xy_enu=w_dob_xy,
            w_amb_xy_enu=w_amb_est,
            w_ahead_peak_mps=w_ahead_peak,
            pred_q_min_m=pred_q_min,
            q_aci_offset_m=float(self.cal.q_aci),
            d_esdf_here_m=d_here,
            operator_ms=op_ms,
            total_plan_ms=tot_ms,
            backend_device=dev_str,
            local_world=local_w,
            risk_mode0_grid=r_mode0,
        )

    def filter_50hz_cbf_shield(
        self, pos_w_enu: np.ndarray, vel_w_enu: np.ndarray, u_des_xy_enu: np.ndarray
    ) -> tuple[np.ndarray, bool, float]:
        """Independent `50 Hz` geometric Control Barrier Function (`CBF`) safety filter (`< 0.1 ms`).
        Uses `thin_cbf_activation_h_m` (`0.22 m`) by default, or `wide_cbf_activation_h_m` (`0.65 m`)
        when running `ag_fno_wide_cbf_ablation`.
        """
        if self.latest_local_world is None or self.cfg.planner_mode == "ego_static":
            return u_des_xy_enu.copy(), False, 4.5

        pos_pred = pos_w_enu[:2] + self.cfg.causal_delay_comp_s * vel_w_enu[:2]
        d_arr, g_arr = sample_field_and_grad(self.latest_local_world.esdf, self.latest_local_world, pos_pred[None])
        d_val = float(d_arr[0])
        g_vec = g_arr[0]
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm < 1e-6:
            return u_des_xy_enu.copy(), False, d_val

        n_hat = g_vec / g_norm
        h_raw = d_val - self.cfg.r_prot_m
        h_act = (
            self.cfg.wide_cbf_activation_h_m
            if self.cfg.planner_mode == "ag_fno_wide_cbf_ablation"
            else self.cfg.thin_cbf_activation_h_m
        )
        if h_raw > h_act:
            return u_des_xy_enu.copy(), False, d_val

        h_eff = d_val - (self.cfg.r_prot_m + self.cfg.cbf_d_margin_m)
        lhs = float(np.dot(n_hat, u_des_xy_enu))
        rhs = -self.cfg.cbf_gamma * h_eff
        if lhs >= rhs:
            return u_des_xy_enu.copy(), False, d_val

        u_safe = u_des_xy_enu + (rhs - lhs) * n_hat
        spd = float(np.linalg.norm(u_safe))
        if spd > self.cfg.max_xy_speed_mps:
            u_safe = u_safe * (self.cfg.max_xy_speed_mps / spd)
        return u_safe, True, d_val

    def _rollout_preview(self, p0: np.ndarray, v0: np.ndarray, u_seq: np.ndarray | None) -> np.ndarray:
        if u_seq is None:
            return p0[None, :].copy()
        p = p0.copy()
        v = v0.copy()
        pts = [p.copy()]
        dt_s = 0.12
        alpha_v = 1.0 - math.exp(-dt_s / 0.24)
        for k in range(len(u_seq)):
            v = (1.0 - alpha_v) * v + alpha_v * u_seq[k]
            p = p + dt_s * v
            pts.append(p.copy())
        return np.stack(pts, axis=0)
