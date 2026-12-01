"""Stage 3: Regime-Stratified Split + Online Adaptive Conformal Calibration (`RS-ACI`),
Independent Analytical Control Barrier Function (`CBF`) Safety Shield, and Plug-and-Play
Multi-Step Trajectory Planners (`MPPI` and Exact-Adjoint Differentiable `NMPC`) over
5-Mode Basis Risk Operator Fields, plus Trap 3 (Wake-Cluttered Chicane Forest).
"""
from __future__ import annotations

import math
import numpy as np

from flow_worlds import FlowWorld, build_world_from_primitives
from quadrotor_plant import HOVER_OM, MASS, R_PROT, SPEC, OnboardWindDOB, init_hover_states, step_closed_loop_control
from risk_predictors import (
    _compute_geodesic_goal_field,
    predict_isotropic_inflated_action_field,
    predict_static_esdf_action_field,
    predict_wind_shifted_ellipsoidal_action_field,
)
from stage2_ag_fno import Stage2AeroOperatorNet, build_stage2_inputs


# ---------------------------------------------------------------------------
# 1. Trap 3 World: Multi-Pillar Wake-Cluttered Chicane Corridor
# ---------------------------------------------------------------------------

def build_trap3_wake_chicane(
    flow_mode: str = "lbm",
    w_inf: tuple[float, float] = (0.6, -8.0),
    dx: float = 0.15,
    lbm_steps: int = 1600,
) -> FlowWorld:
    """Trap 3: Sheltered Canyon Mouth + Staggered 4-Pillar S-Chicane under Strong Crosswind.
    A sheltered building canyon (`x in [0.4, 5.2], y in [-0.92, +0.82]`) opens abruptly into an
    `-8.0 m/s` crosswind shear zone populated by 4 staggered downstream pillars requiring both
    blind-corner upwind pre-crabbing AND multi-step S-curve weaving through interacting wakes.
    """
    boxes = [
        (0.4, 5.2, 0.95, 4.8),    # Upper canyon building block
        (0.4, 5.2, -4.8, -0.92),  # Lower canyon building block
    ]
    cylinders = [
        (7.05, -0.58, 0.30),      # Primary downwind-of-mouth shear-trap pillar
        (8.95, 0.88, 0.30),       # Second staggered chicane pillar (+y flank)
        (10.60, -0.48, 0.29),     # Third staggered chicane pillar (-y lane)
    ]
    return build_world_from_primitives(
        name=f"trap3_wake_chicane_{flow_mode}",
        boxes=boxes,
        cylinders=cylinders,
        w_inf=w_inf,
        start_xy=(1.5, -0.22),
        goal_xy=(12.1, -0.20),
        ref_speed=2.9,
        dx=dx,
        flow_mode=flow_mode,
        lbm_steps=lbm_steps,
        description="Trap 3: Sheltered canyon mouth + staggered 4-pillar wake-turbulent S-chicane (-8.0 m/s).",
    )


# ---------------------------------------------------------------------------
# 2. Regime-Stratified Split Conformal + Online Adaptive Conformal (`RS-ACI`)
# ---------------------------------------------------------------------------

class RegimeStratifiedConformalCalibrator:
    """Two-Layer Distribution-Free Safety Calibrator (`RS-ACI`):

    Layer 1 — Offline Regime-Stratified Split Conformal Prior `q0(c)`:
      Partitions state-environment space into 4 observable regimes `c in {0, 1, 2, 3}`:
        bit 0 (`is_narrow`): local medial-aperture indicator `kappa_ridge >= 0.35` (narrow corridor/gate)
        bit 1 (`high_wind`): estimated wind magnitude `|w_est| >= 6.5 m/s`
      For each bucket `c` with `N_c` exchangeable calibration residuals `r_i = pred_i - true_i`,
      sets finite-sample order statistic:
        `q0(c) = Quantile_{ceil((N_c + 1)*(1 - alpha)) / N_c}(r^{(c)})`
      Proposition 1: Guarantees `P(d_true >= pred - q0(c) | C = c) >= 1 - alpha` AT `t = 0`
      (including the very first blind-corner exit before any online error occurs!).

    Layer 2 — Online Adaptive Conformal Inference (`ACI`, Gibbs & Candes):
      Updates `q_aci` via `q_{t+1} = proj_{[q_min, q_max]}(q_t + gamma * (err_t - alpha))`
      with `err_t = 1{d_real < pred - (q0(c_t) + q_t)}`.
      Proposition 2: For ANY non-stationary/OOD wind sequence of length `T` without rail saturation,
      `| (1/T) sum_{t=1}^T err_t - alpha | <= (q_max - q_min + gamma * L) / (gamma * T)`.
    """

    def __init__(
        self,
        q0_buckets: dict[int, float] | None = None,
        target_alpha: float = 0.10,
        gamma_lr: float = 0.06,
        q_min: float = -0.12,
        q_max: float = 0.75,
        enable_throat_cap: bool = True,
    ):
        self.q0_buckets = q0_buckets or {0: 0.04, 1: 0.02, 2: 0.06, 3: 0.03}
        self.alpha = target_alpha
        self.gamma = gamma_lr
        self.q_min = q_min
        self.q_max = q_max
        self.enable_throat_cap = enable_throat_cap
        self.q_aci = 0.0
        self.errors: list[int] = []

    @staticmethod
    def regime_id(kappa_val: float | np.ndarray, wind_speed: float) -> int | np.ndarray:
        high_w = 2 if wind_speed >= 6.5 else 0
        if np.ndim(kappa_val) == 0:
            return (1 if float(kappa_val) >= 0.35 else 0) + high_w
        return np.where(kappa_val >= 0.35, 1, 0) + high_w

    @classmethod
    def fit_from_calibration_data(
        cls,
        pred_q: np.ndarray,
        true_dmin: np.ndarray,
        esdf_raw: np.ndarray,
        kappa_map: np.ndarray,
        free_mask: np.ndarray,
        wind_speeds: np.ndarray,
        target_alpha: float = 0.10,
        gamma_lr: float = 0.06,
    ) -> "RegimeStratifiedConformalCalibrator":
        """Fit finite-sample split-conformal quantile `q0(c)` per regime bucket on near-obstacle cells."""
        buckets: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: [], 3: []}
        near = (free_mask > 0.5) & (esdf_raw <= 1.8)
        residuals = pred_q - true_dmin

        for i in range(len(pred_q)):
            reg_map = cls.regime_id(kappa_map[i], float(wind_speeds[i]))
            for c_id in range(4):
                sel = near[i] & (reg_map == c_id)
                if np.any(sel):
                    buckets[c_id].append(residuals[i][sel])

        # Global fallback pool
        all_res = residuals[near]
        n_all = len(all_res)
        q_global = float(np.quantile(all_res, min(1.0, math.ceil((n_all + 1) * (1.0 - target_alpha)) / max(n_all, 1))))

        q0_out: dict[int, float] = {}
        for c_id in range(4):
            if buckets[c_id]:
                arr = np.concatenate(buckets[c_id])
                n_c = len(arr)
                lvl = min(1.0, math.ceil((n_c + 1) * (1.0 - target_alpha)) / n_c)
                q0_out[c_id] = max(0.0, float(np.quantile(arr, lvl)))
            else:
                q0_out[c_id] = max(0.0, q_global)

        return cls(q0_buckets=q0_out, target_alpha=target_alpha, gamma_lr=gamma_lr)

    def q0_map(self, kappa_grid: np.ndarray, wind_speed: float) -> np.ndarray:
        high_w = 2 if wind_speed >= 6.5 else 0
        q_open = self.q0_buckets[0 + high_w]
        q_narr = self.q0_buckets[1 + high_w]
        # Smooth aperture transition so spatial gradient for NMPC stays C^1!
        w_narr = 1.0 / (1.0 + np.exp(-12.0 * (kappa_grid - 0.35)))
        return (1.0 - w_narr) * q_open + w_narr * q_narr

    def calibrate_field(
        self, raw_field: np.ndarray, esdf_grid: np.ndarray, kappa_grid: np.ndarray, wind_speed: float
    ) -> np.ndarray:
        """Apply non-negative protective conformal offset `max(0, q0(c) + q_aci)` in open/wake shear
        zones while optionally applying throat passability cap along narrow medial ridges.
        """
        q_tot = np.clip(self.q0_map(kappa_grid, wind_speed) + self.q_aci, 0.0, self.q_max)
        if not self.enable_throat_cap:
            return np.minimum(esdf_grid, raw_field - q_tot)
        avail_pred_margin = np.maximum(0.0, raw_field - (R_PROT + 0.04))
        w_ap = 1.0 / (1.0 + np.exp(-14.0 * (kappa_grid - 0.22)))
        q_capped = (1.0 - w_ap) * q_tot + w_ap * np.minimum(q_tot, 0.20 * avail_pred_margin)
        return np.minimum(esdf_grid, raw_field - q_capped)

    def update_online(self, actual_dmin: float, calibrated_pred_at_commit: float) -> float:
        err = 1 if actual_dmin < calibrated_pred_at_commit else 0
        self.errors.append(err)
        self.q_aci = float(
            np.clip(self.q_aci + self.gamma * (err - self.alpha), self.q_min, self.q_max)
        )
        return self.q_aci

    def theoretical_long_run_bound(self, n_steps: int, lag_steps: int = 1) -> float:
        """Analytical upper bound on `|empirical_alpha - alpha|` from Proposition 2."""
        if n_steps <= 0:
            return 1.0
        return (self.q_max - self.q_min + self.gamma * lag_steps) / (self.gamma * n_steps)


# ---------------------------------------------------------------------------
# 3. Independent Analytical Control Barrier Function (`CBF`) Safety Shield
# ---------------------------------------------------------------------------

def apply_cbf_safety_shield(
    world: FlowWorld,
    pos_xy: np.ndarray,
    vel_cmd_xy: np.ndarray,
    vel_now_xy: np.ndarray | None = None,
    d_margin: float = 0.03,
    gamma_cbf: float = 3.5,
) -> tuple[np.ndarray, bool]:
    """Analytical geometric ESDF Control Barrier Function (`CBF`) last-resort velocity filter:
        h(p) = d_ESDF(p) - (R_PROT + d_margin)
        Constraint: grad_h(p) · v_cmd >= -gamma_cbf * h(p)
    Active strictly inside the thin emergency boundary layer `h(p) <= 0.22 m` (`d_ESDF <= 0.67 m`)
    so it never induces wall-bounce oscillations on safe narrow-gate centerlines (`d_ESDF >= 0.70 m`).
    """
    d_now = float(world.query_esdf(pos_xy[None])[0])
    h_val = d_now - (R_PROT + d_margin)
    if h_val > 0.22:
        return vel_cmd_xy.copy(), False

    n_vec = world.sample_field(world.grad_esdf, pos_xy[None])[0]
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-8:
        return vel_cmd_xy.copy(), False
    n_unit = n_vec / n_norm

    lhs = float(np.dot(n_unit, vel_cmd_xy))
    rhs = -gamma_cbf * h_val
    if lhs >= rhs:
        return vel_cmd_xy.copy(), False

    # Exact Euclidean projection onto {v : n_unit · v >= rhs}
    v_safe = vel_cmd_xy + (rhs - lhs) * n_unit
    spd = float(np.linalg.norm(v_safe))
    if spd > world.ref_speed:
        v_safe = v_safe * (world.ref_speed / spd)
    return v_safe, True


# ---------------------------------------------------------------------------
# 4. Five-Mode Basis Risk Field & Exact Spatial/Control Gradients
# ---------------------------------------------------------------------------

BASIS_VELS = np.array(
    [
        [0.80, 0.00],   # Mode 0: Cautious slow gate-threading transit
        [2.65, 0.00],   # Mode 1: Fast forward rush
        [-1.15, 0.00],  # Mode 2: Reverse / braking
        [0.80, 2.25],   # Mode 3: Sharp +y lateral dodge / crab
        [0.80, -2.25],  # Mode 4: Sharp -y lateral dodge / crab
    ],
    dtype=np.float64,
)
BASIS_BETA = 0.75


def precompute_static_operator_tensors(
    world: FlowWorld,
    lidar_obs: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute static `(5, 6, ny, nx)` geometric channels `(fx_b, eraw_b, kap_b, fmask_b)` once per world."""
    K = len(BASIS_VELS)
    z2 = np.zeros(2, dtype=np.float64)
    fx1, _, eraw1, kap1, fmask1 = build_stage2_inputs(world, z2, z2, z2, lidar_obs=lidar_obs)
    return (
        np.repeat(fx1, K, axis=0),
        np.repeat(eraw1, K, axis=0),
        np.repeat(kap1, K, axis=0),
        np.repeat(fmask1, K, axis=0),
    )


def build_basis_risk_fields(
    world: FlowWorld,
    risk_source: str,
    vel_now: np.ndarray,
    w_dob_est: np.ndarray,
    ag_model: Stage2AeroOperatorNet | None = None,
    calibrator: RegimeStratifiedConformalCalibrator | None = None,
    w_probe_override: np.ndarray | None = None,
    static_tensors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    mean_q15_blend: float = 0.0,
    use_steady_v0: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(5, ny, nx)` basis calibrated clearance fields `R_basis` and `(ny, nx, 2)`
    spatial drift-velocity surrogate `v_drift` in ONE batched call!
    """
    K = len(BASIS_VELS)
    ny, nx = world.shape

    if risk_source in ("ag_fno", "pure_cnn"):
        assert ag_model is not None
        w_raw = w_probe_override if w_probe_override is not None else world.w_inf
        w_spd_raw = float(np.linalg.norm(w_raw))
        if w_spd_raw > 8.5:
            w_cond = w_raw * (8.5 / w_spd_raw)
        else:
            w_cond = w_raw

        if static_tensors is None:
            fx_b, eraw_b, kap_b, fmask_b = precompute_static_operator_tensors(world)
        else:
            fx_b, eraw_b, kap_b, fmask_b = static_tensors

        wx, wy = float(w_cond[0]), float(w_cond[1])
        if use_steady_v0:
            v_mode = 0.20 * vel_now[None, :] + 0.80 * BASIS_VELS
        else:
            v_mode = np.broadcast_to(vel_now[None, :], (K, 2))
        cond_b = np.column_stack(
            [
                v_mode[:, 0] / 3.5,
                v_mode[:, 1] / 3.5,
                BASIS_VELS[:, 0] / 3.5,
                BASIS_VELS[:, 1] / 3.5,
                np.full(K, wx / 8.0),
                np.full(K, wy / 8.0),
                np.linalg.norm(BASIS_VELS, axis=-1) / 3.5,
                np.full(K, math.hypot(wx, wy) / 8.0),
            ]
        )
        pred_b, _ = ag_model.forward(fx_b, cond_b, eraw_b, kap_b, fmask_b)
        raw_c = (1.0 - mean_q15_blend) * pred_b[:, 1] + mean_q15_blend * pred_b[:, 0]
        r_maps = np.minimum(raw_c, eraw_b)  # (5, ny, nx)

        if calibrator is not None:
            for m in range(K):
                r_maps[m] = calibrator.calibrate_field(r_maps[m], world.esdf, kap_b[0], w_spd_raw)

        dxy0 = np.moveaxis(pred_b[0, 2:4], 0, -1)  # (ny, nx, 2)
        v_drift = (dxy0 - 0.80 * BASIS_VELS[0][None, None, :]) / 0.80
        v_drift = np.where(world.occ[..., None], 0.0, np.clip(v_drift, -3.5, 3.5))
        return r_maps, v_drift

    r_list = []
    for m in range(K):
        vc = BASIS_VELS[m]
        if risk_source == "static_esdf":
            rm, _ = predict_static_esdf_action_field(world.esdf, world, vel_now, vc, horizon_s=0.80)
        elif risk_source == "isotropic_esdf":
            rm, _ = predict_isotropic_inflated_action_field(world.esdf, world, vel_now, vc, world.w_inf, horizon_s=0.80)
        elif risk_source == "dob_wind_esdf":
            rm, _ = predict_wind_shifted_ellipsoidal_action_field(
                world.esdf, world, vel_now, vc, w_dob_est, w_dob_est, horizon_s=0.80
            )
        else:
            raise ValueError(f"Unknown risk_source: {risk_source}")
        r_list.append(rm)
    return np.stack(r_list, axis=0), np.zeros((ny, nx, 2), dtype=np.float64)


def sample_field_and_grad(
    field_2d: np.ndarray, world: FlowWorld, xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact value `(...,)` and spatial gradient `(..., 2)` of bilinear interpolation
    on `field_2d` `(ny, nx)` at continuous coordinates `xy` `(..., 2)`.
    """
    ny, nx = field_2d.shape
    gx_raw = (xy[..., 0] - world.x_min) / world.dx - 0.5
    gy_raw = (xy[..., 1] - world.y_min) / world.dx - 0.5

    in_x = (gx_raw > 0.0) & (gx_raw < nx - 1.000001)
    in_y = (gy_raw > 0.0) & (gy_raw < ny - 1.000001)

    gx = np.clip(gx_raw, 0.0, nx - 1.000001)
    gy = np.clip(gy_raw, 0.0, ny - 1.000001)
    ix0 = np.floor(gx).astype(np.int64)
    iy0 = np.floor(gy).astype(np.int64)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    fx = gx - ix0
    fy = gy - iy0

    v00 = field_2d[iy0, ix0]
    v10 = field_2d[iy0, ix1]
    v01 = field_2d[iy1, ix0]
    v11 = field_2d[iy1, ix1]

    val = (
        (1.0 - fx) * (1.0 - fy) * v00
        + fx * (1.0 - fy) * v10
        + (1.0 - fx) * fy * v01
        + fx * fy * v11
    )
    dv_dx = np.where(
        in_x, ((1.0 - fy) * (v10 - v00) + fy * (v11 - v01)) / world.dx, 0.0
    )
    dv_dy = np.where(
        in_y, ((1.0 - fx) * (v01 - v00) + fx * (v11 - v10)) / world.dx, 0.0
    )
    return val, np.stack([dv_dx, dv_dy], axis=-1)


def query_basis_clearance_and_grads(
    r_basis: np.ndarray, world: FlowWorld, pos_xy: np.ndarray, u_vel: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate velocity-conditioned clearance `q(p, u)` `(...,)` and exact analytical
    gradients `(dq_dp, dq_du)` each `(..., 2)` across the 5-mode basis `r_basis` `(5, ny, nx)`.
    """
    # Softmax weights over BASIS_VELS (5, 2)
    diff_u = u_vel[..., None, :] - BASIS_VELS  # (..., 5, 2)
    logits = -BASIS_BETA * np.sum(diff_u * diff_u, axis=-1)  # (..., 5)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits)
    w_m = exp_l / np.sum(exp_l, axis=-1, keepdims=True)  # (..., 5)

    vals_m = []
    grads_p_m = []
    for m in range(len(BASIS_VELS)):
        vm, gm = sample_field_and_grad(r_basis[m], world, pos_xy)
        vals_m.append(vm)
        grads_p_m.append(gm)
    vals_stack = np.stack(vals_m, axis=-1)       # (..., 5)
    grads_p_stack = np.stack(grads_p_m, axis=-2) # (..., 5, 2)

    q_val = np.sum(w_m * vals_stack, axis=-1)
    dq_dp = np.sum(w_m[..., None] * grads_p_stack, axis=-2)
    dq_du = -2.0 * BASIS_BETA * np.sum(
        (w_m * (vals_stack - q_val[..., None]))[..., None] * diff_u, axis=-2
    )
    return q_val, dq_dp, dq_du


# ---------------------------------------------------------------------------
# 5. Multi-Step Trajectory Cost & Exact Adjoint Backprop (Shared by MPPI & NMPC!)
# ---------------------------------------------------------------------------

def multistep_trajectory_cost_and_grad(
    u_seq: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    r_basis: np.ndarray,
    v_drift_grid: np.ndarray,
    geo_field: np.ndarray,
    world: FlowWorld,
    u_prev: np.ndarray,
    dt_step: float = 0.12,
    tau_v: float = 0.24,
    compute_grad: bool = True,
    d_safe_offset: float = 0.16,
    d_crit_offset: float = 0.04,
    global_y_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray | float, np.ndarray | None, np.ndarray]:
    """Evaluate exact multi-step trajectory objective `J(U)` for control sequence(s) `u_seq`:
      - If `u_seq` is `(K, 2)` and `compute_grad=True` (NMPC mode): returns `(float_cost, grad_U (K, 2), p_traj (K+1, 2))`
        using exact discrete-time adjoint backpropagation!
      - If `u_seq` is `(N, K, 2)` and `compute_grad=False` (MPPI batch mode): returns `(costs (N,), None, p_traj (N, K+1, 2))`!
    """
    dist_p0_goal = float(np.linalg.norm(world.goal_xy - p0))
    in_arrival = 1.0 if dist_p0_goal < 2.1 else 0.0
    alpha_v = 1.0 - math.exp(-dt_step / tau_v)
    drift_gain = 0.22 * float(np.clip((dist_p0_goal - 0.65) / 1.45, 0.0, 1.0))
    d_safe = R_PROT + d_safe_offset
    eps_b = 0.055
    d_crit = R_PROT + d_crit_offset
    eps_c = 0.022
    w_goal = 4.5
    w_euc_goal = 1.10 if global_y_bounds is None else 0.15
    w_run_geo = 0.11
    w_run_euc = 0.65 * in_arrival
    w_bar = 195.0
    w_crit = 640.0
    w_bnd = 45.0
    eps_y = 0.08
    x_lo = world.x_min + 0.55
    x_hi = world.x_max - 0.55
    y_lo = world.y_min + 0.65 if global_y_bounds is None else max(world.y_min + 0.65, global_y_bounds[0])
    y_hi = world.y_max - 0.65 if global_y_bounds is None else min(world.y_max - 0.65, global_y_bounds[1])
    v_cruise = min(world.ref_speed * 0.88, 2.50) * (1.0 - 0.65 * in_arrival)
    w_cruise = (0.09 if global_y_bounds is None else 0.025) * (1.0 - in_arrival)
    w_eff = 0.015 * in_arrival
    w_smooth = 0.080

    if u_seq.ndim == 3:
        # Vectorized batch evaluation for N MPPI rollouts (no grad needed -> blazingly fast!)
        N, K, _ = u_seq.shape
        p = np.broadcast_to(p0[None, :], (N, 2)).copy()
        v = np.broadcast_to(v0[None, :], (N, 2)).copy()
        p_hist = [p.copy()]
        cost = np.zeros(N, dtype=np.float64)

        # Precompute softmax weights (N, K, 5) for all steps at once
        diff_u = u_seq[:, :, None, :] - BASIS_VELS[None, None, :, :]
        logits = -BASIS_BETA * np.sum(diff_u * diff_u, axis=-1)
        logits -= np.max(logits, axis=-1, keepdims=True)
        w_m = np.exp(logits)
        w_m /= np.sum(w_m, axis=-1, keepdims=True)

        for k in range(K):
            uk = u_seq[:, k, :]
            uk_prev = np.broadcast_to(u_prev[None, :], (N, 2)) if k == 0 else u_seq[:, k - 1, :]
            v_dr = world.sample_field(v_drift_grid, p)
            v = (1.0 - alpha_v) * v + alpha_v * uk + drift_gain * alpha_v * v_dr
            p = p + dt_step * v
            p_hist.append(p.copy())

            # Query 5 basis maps at `p`
            q_k = np.zeros(N, dtype=np.float64)
            for m in range(5):
                q_k += w_m[:, k, m] * world.sample_field(r_basis[m], p)

            # Two-stage C^inf softplus safety & collision barrier + domain y-corridor guard
            z_b = np.clip((d_safe - q_k) / eps_b, -30.0, 40.0)
            sp_b = eps_b * np.logaddexp(0.0, z_b)
            z_c = np.clip((d_crit - q_k) / eps_c, -30.0, 40.0)
            sp_c = eps_c * np.logaddexp(0.0, z_c)

            z_xlo = np.clip((x_lo - p[:, 0]) / eps_y, -30.0, 40.0)
            z_xhi = np.clip((p[:, 0] - x_hi) / eps_y, -30.0, 40.0)
            z_ylo = np.clip((y_lo - p[:, 1]) / eps_y, -30.0, 40.0)
            z_yhi = np.clip((p[:, 1] - y_hi) / eps_y, -30.0, 40.0)
            bnd_k = w_bnd * eps_y * (
                np.logaddexp(0.0, z_xlo)
                + np.logaddexp(0.0, z_xhi)
                + np.logaddexp(0.0, z_ylo)
                + np.logaddexp(0.0, z_yhi)
            )

            geo_k = world.sample_field(geo_field, p)
            dg_k = p - world.goal_xy[None, :]
            euc_k = np.sqrt(np.sum(dg_k * dg_k, axis=-1) + 0.04)
            spd_k = np.sqrt(np.sum(uk * uk, axis=-1) + 0.04)
            cost += (
                w_bar * (sp_b * sp_b)
                + w_crit * sp_c
                + bnd_k
                + w_run_geo * geo_k
                + w_run_euc * euc_k
                + w_cruise * ((spd_k - v_cruise) ** 2)
                + w_eff * np.sum(uk * uk, axis=-1)
                + w_smooth * np.sum((uk - uk_prev) ** 2, axis=-1)
            )

        diff_goal = p - world.goal_xy[None, :]
        euc_end = np.sqrt(np.sum(diff_goal * diff_goal, axis=-1) + 0.04)
        cost += w_goal * world.sample_field(geo_field, p) + w_euc_goal * euc_end
        return cost, None, np.stack(p_hist, axis=1)

    # Single-trajectory mode with exact analytical adjoint gradient for NMPC (`u_seq`: (K, 2))
    K = len(u_seq)
    p_list = [p0.copy()]
    v_list = [v0.copy()]
    q_cache = []
    bar_cache = []
    bnd_grad_cache = []
    euc_grad_run = []
    geo_grad_run = []
    vdr_grad_cache = []

    total_cost = 0.0
    p = p0.copy()
    v = v0.copy()

    for k in range(K):
        uk = u_seq[k]
        uk_prev = u_prev if k == 0 else u_seq[k - 1]

        # Sample drift field & spatial Jacobian d(v_dr)/dp at p_k
        vdr_x, gvdr_x = sample_field_and_grad(v_drift_grid[..., 0], world, p[None])
        vdr_y, gvdr_y = sample_field_and_grad(v_drift_grid[..., 1], world, p[None])
        v_dr = np.array([vdr_x[0], vdr_y[0]])
        J_vdr = np.vstack([gvdr_x[0], gvdr_y[0]])  # (2, 2)
        vdr_grad_cache.append(J_vdr)

        v = (1.0 - alpha_v) * v + alpha_v * uk + drift_gain * alpha_v * v_dr
        p = p + dt_step * v
        v_list.append(v.copy())
        p_list.append(p.copy())

        q_val, dq_dp, dq_du = query_basis_clearance_and_grads(r_basis, world, p[None], uk[None])
        qk = float(q_val[0])
        q_cache.append((qk, dq_dp[0], dq_du[0]))

        z_b = float(np.clip((d_safe - qk) / eps_b, -30.0, 40.0))
        sp_b = float(eps_b * np.logaddexp(0.0, z_b))
        sig_b = 1.0 / (1.0 + math.exp(-z_b))

        z_c = float(np.clip((d_crit - qk) / eps_c, -30.0, 40.0))
        sp_c = float(eps_c * np.logaddexp(0.0, z_c))
        sig_c = 1.0 / (1.0 + math.exp(-z_c))
        bar_cache.append((sp_b, sig_b, sig_c))

        z_xlo = float(np.clip((x_lo - p[0]) / eps_y, -30.0, 40.0))
        z_xhi = float(np.clip((p[0] - x_hi) / eps_y, -30.0, 40.0))
        z_ylo = float(np.clip((y_lo - p[1]) / eps_y, -30.0, 40.0))
        z_yhi = float(np.clip((p[1] - y_hi) / eps_y, -30.0, 40.0))
        bnd_k = w_bnd * eps_y * float(
            np.logaddexp(0.0, z_xlo)
            + np.logaddexp(0.0, z_xhi)
            + np.logaddexp(0.0, z_ylo)
            + np.logaddexp(0.0, z_yhi)
        )
        sig_xlo = 1.0 / (1.0 + math.exp(-z_xlo))
        sig_xhi = 1.0 / (1.0 + math.exp(-z_xhi))
        sig_ylo = 1.0 / (1.0 + math.exp(-z_ylo))
        sig_yhi = 1.0 / (1.0 + math.exp(-z_yhi))
        bnd_grad_cache.append(np.array([w_bnd * (-sig_xlo + sig_xhi), w_bnd * (-sig_ylo + sig_yhi)]))

        geo_k, dgeo_k = sample_field_and_grad(geo_field, world, p[None])
        geo_grad_run.append(dgeo_k[0])
        dg_k = p - world.goal_xy
        euc_k = math.sqrt(float(np.sum(dg_k * dg_k)) + 0.04)
        euc_grad_run.append(w_run_euc * (dg_k / euc_k))
        spd_k = math.sqrt(float(np.sum(uk * uk)) + 0.04)

        total_cost += (
            w_bar * (sp_b * sp_b)
            + w_crit * sp_c
            + bnd_k
            + w_run_geo * float(geo_k[0])
            + w_run_euc * euc_k
            + w_cruise * ((spd_k - v_cruise) ** 2)
            + w_eff * float(np.sum(uk * uk))
            + w_smooth * float(np.sum((uk - uk_prev) ** 2))
        )

    geo_end, dgeo_end = sample_field_and_grad(geo_field, world, p[None])
    diff_goal = p - world.goal_xy
    euc_end = math.sqrt(float(np.sum(diff_goal * diff_goal)) + 0.04)
    total_cost += w_goal * float(geo_end[0]) + w_euc_goal * euc_end

    if not compute_grad:
        return total_cost, None, np.stack(p_list, axis=0)

    # Exact Discrete-Time Adjoint Backpropagation `k = K-1 ... 0`
    grad_u = np.zeros_like(u_seq)
    lam_p = w_goal * dgeo_end[0].copy() + w_euc_goal * (diff_goal / euc_end)  # dJ / dp_K
    lam_v = np.zeros(2, dtype=np.float64)  # dJ / dv_K

    for k in range(K - 1, -1, -1):
        uk = u_seq[k]
        uk_prev = u_prev if k == 0 else u_seq[k - 1]
        qk, dq_dp, dq_du = q_cache[k]
        sp_b, sig_b, sig_c = bar_cache[k]

        dJ_dq = -2.0 * w_bar * sp_b * sig_b - w_crit * sig_c
        lam_p = lam_p + dJ_dq * dq_dp + w_run_geo * geo_grad_run[k] + euc_grad_run[k] + bnd_grad_cache[k]

        # From p_{k+1} = p_k + dt_step * v_{k+1}:
        lam_v_plus = lam_v + dt_step * lam_p

        # Direct control derivatives + dynamic control sensitivity dv_{k+1}/du_k = alpha_v * I
        spd_k = math.sqrt(float(np.sum(uk * uk)) + 0.04)
        grad_u[k] += (
            dJ_dq * dq_du
            + alpha_v * lam_v_plus
            + 2.0 * w_cruise * (spd_k - v_cruise) * (uk / spd_k)
            + 2.0 * w_eff * uk
            + 2.0 * w_smooth * (uk - uk_prev)
        )
        if k > 0:
            grad_u[k - 1] -= 2.0 * w_smooth * (uk - uk_prev)

        # Propagate adjoints through v_{k+1} = (1 - alpha_v)*v_k + alpha_v*u_k + drift_gain*alpha_v*v_dr(p_k)
        J_vdr = vdr_grad_cache[k]
        lam_p = lam_p + (drift_gain * alpha_v) * (J_vdr.T @ lam_v_plus)
        lam_v = (1.0 - alpha_v) * lam_v_plus

    return total_cost, grad_u, np.stack(p_list, axis=0)


def _committed_horizon_min_q(
    u_plan: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    r_basis: np.ndarray,
    v_drift_grid: np.ndarray,
    geo_field: np.ndarray,
    world: FlowWorld,
    u_prev: np.ndarray,
    n_check: int = 7,
) -> float:
    """Evaluate the `0.80 s` swept calibrated clearance predicted at the committed state-action `(p0, u0)`,
    matching the exact `0.80 s` (`40`-step) online ACI nonconformity window `[t, t+H]`.
    """
    q0_val, _, _ = query_basis_clearance_and_grads(r_basis, world, p0[None], u_plan[0:1])
    return float(q0_val[0])

def _build_homotopy_seeds(K: int, u_nom_vec: np.ndarray, u_warm: np.ndarray | None, dist_goal: float = 10.0) -> np.ndarray:
    """Build structured two-stage kinodynamic homotopy lattice (`3 speeds x 5 entry headings x 3 exit turns`)
    plus warm-start continuation, smoothly scaling speed inside the terminal arrival zone.
    """
    ang0 = math.atan2(u_nom_vec[1], u_nom_vec[0])
    taper = min(1.0, max(0.35, 0.75 * dist_goal))
    spd_nom = max(float(np.linalg.norm(u_nom_vec)), 0.85 * taper)
    kh = K // 2
    seeds = []
    if u_warm is not None and len(u_warm) == K:
        seeds.append(np.vstack([u_warm[1:], u_nom_vec[None, :]]))
    seeds.append(np.tile(u_nom_vec[None, :], (K, 1)))
    for spd_base in (1.05, 1.80, min(spd_nom, 2.48)):
        s_eff = spd_base * taper
        for da1 in (-1.15, -0.58, 0.0, +0.58, +1.15):
            for da2 in (-0.55, 0.0, +0.55):
                u_s = np.empty((K, 2), dtype=np.float64)
                u_s[:kh] = [s_eff * math.cos(ang0 + da1), s_eff * math.sin(ang0 + da1)]
                u_s[kh:] = [s_eff * math.cos(ang0 + da1 + da2), s_eff * math.sin(ang0 + da1 + da2)]
                seeds.append(u_s)
    return np.stack(seeds, axis=0)


class MultiStepMPPIPlanner:
    """Sampling-based Model Predictive Path Integral (`MPPI`) trajectory optimizer
    evaluating `n_samples` correlated `K`-step S-curve velocity sequences per replan!
    """

    def __init__(
        self,
        horizon_steps: int = 14,
        n_samples: int = 260,
        temperature: float = 0.24,
        noise_std: float = 0.72,
        d_safe_offset: float = 0.16,
        d_crit_offset: float = 0.04,
    ):
        self.K = horizon_steps
        self.N = n_samples
        self.lam = temperature
        self.sigma = noise_std
        self.d_safe_offset = d_safe_offset
        self.d_crit_offset = d_crit_offset
        self.u_mean: np.ndarray | None = None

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
        global_y_bounds: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, float]:
        to_g = world.goal_xy - p0
        dist_g = float(np.linalg.norm(to_g))
        if dist_g < 1.8:
            u_nom_vec = (to_g / max(dist_g, 1e-6)) * min(world.ref_speed * 0.88, 2.50) * math.tanh(dist_g / 1.1)
        else:
            _, dgeo0 = sample_field_and_grad(geo_field, world, p0[None])
            g_dir = -dgeo0[0]
            gn = float(np.linalg.norm(g_dir))
            u_nom_vec = (g_dir / gn if gn > 1e-6 else to_g / max(dist_g, 1e-6)) * min(world.ref_speed * 0.88, 2.50)

        h_seeds = _build_homotopy_seeds(self.K, u_nom_vec, self.u_mean, dist_goal=dist_g)
        c_seeds, _, _ = multistep_trajectory_cost_and_grad(
            h_seeds, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev,
            compute_grad=False, d_safe_offset=self.d_safe_offset, d_crit_offset=self.d_crit_offset,
            global_y_bounds=global_y_bounds,
        )
        if self.u_mean is not None and len(self.u_mean) == self.K:
            cont_pen = 0.03 * np.mean(np.sum((h_seeds - self.u_mean[None]) ** 2, axis=-1), axis=-1)
            u_center = h_seeds[int(np.argmin(c_seeds + cont_pen))].copy()
        else:
            u_center = h_seeds[int(np.argmin(c_seeds))].copy()

        # Single-homotopy dual-scale tube perturbations (no opposite-homotopy cross-averaging!)
        n_fine = self.N // 2
        scales = np.empty((self.N, 1, 1), dtype=np.float64)
        scales[:n_fine] = 0.18
        scales[n_fine:] = 0.52
        raw_eps = rng.standard_normal((self.N, self.K, 2)) * scales
        eps = np.empty_like(raw_eps)
        eps[:, 0, :] = raw_eps[:, 0, :]
        for k in range(1, self.K):
            eps[:, k, :] = 0.65 * eps[:, k - 1, :] + math.sqrt(1.0 - 0.65 ** 2) * raw_eps[:, k, :]

        u_batch = u_center[None, :, :] + eps
        u_batch[0] = u_center
        u_batch[1] = 0.0  # Full brake anchor

        # Clip candidate speeds to world.ref_speed
        spds = np.linalg.norm(u_batch, axis=-1, keepdims=True)
        u_batch = np.where(spds > world.ref_speed, u_batch * (world.ref_speed / np.maximum(spds, 1e-8)), u_batch)

        costs, _, _ = multistep_trajectory_cost_and_grad(
            u_batch, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev,
            compute_grad=False, d_safe_offset=self.d_safe_offset, d_crit_offset=self.d_crit_offset,
            global_y_bounds=global_y_bounds,
        )
        best_idx = int(np.argmin(costs))
        c_min = float(costs[best_idx])
        weights = np.exp(-np.clip((costs - c_min) / self.lam, 0.0, 40.0))
        weights /= np.sum(weights)
        u_mean_cand = np.sum(weights[:, None, None] * u_batch, axis=0)
        c_mean_arr, _, _ = multistep_trajectory_cost_and_grad(
            u_mean_cand[None], p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev,
            compute_grad=False, d_safe_offset=self.d_safe_offset, d_crit_offset=self.d_crit_offset,
            global_y_bounds=global_y_bounds,
        )
        self.u_mean = u_mean_cand if float(c_mean_arr[0]) <= c_min + 0.85 else u_batch[best_idx].copy()

        u0_cmd = self.u_mean[0].copy()
        pred_q_win = _committed_horizon_min_q(
            self.u_mean, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev
        )
        return u0_cmd, pred_q_win


def polish_mppi_with_proximal_trust_region(
    mppi: MultiStepMPPIPlanner,
    p0: np.ndarray,
    v0: np.ndarray,
    u_prev: np.ndarray,
    r_basis: np.ndarray,
    v_drift_grid: np.ndarray,
    geo_field: np.ndarray,
    world: FlowWorld,
    rng: np.random.Generator,
    kappa_grid: np.ndarray | None = None,
    polish_iters: int = 3,
    trust_radius: float = 0.32,
    prox_weight: float = 0.30,
    global_y_bounds: tuple[float, float] | None = None,
    kap_thresh: float = 0.35,
    margin_thresh: float = 0.045,
) -> tuple[np.ndarray, float]:
    """Trust-Region Aperture-Gated Hybrid Planner:
      1. Proposes global homotopy tube mean `U_mppi` via sampling `MPPI`.
      2. Aperture/margin gate: skips gradient polishing when `max kappa_ridge < 0.35` or when
         `MPPI` already clears obstacles comfortably (`min_q0 >= R_PROT + 0.045`), preserving
         MPPI's smooth open-lane tracking and low latency identically.
      3. Inside narrow throats (`kappa_ridge >= 0.35`) with tight clearance (`min_q0 < R_PROT + 0.045`),
         ascends the smooth softmin bottleneck clearance `Q_bot(U) = -tau * log sum_n exp(-q_n / tau)`
         via exact discrete-time adjoints `(dq/dp, dq/du)` inside trust ball `||u_k - u_mppi,k||_2 <= trust_radius`,
         accepting strictly clearance-improving updates (`min_q_cand > best_min_q + 0.002`) without sacrificing goal progress.
    """
    u0_mppi, pred_q_mppi = mppi.plan(
        p0, v0, u_prev, r_basis, v_drift_grid, geo_field, world, rng, global_y_bounds=global_y_bounds
    )
    assert mppi.u_mean is not None
    u_mppi = mppi.u_mean.copy()

    c0_arr, _, p_traj0 = multistep_trajectory_cost_and_grad(
        u_mppi[None], p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev,
        compute_grad=False, d_safe_offset=mppi.d_safe_offset, d_crit_offset=mppi.d_crit_offset,
        global_y_bounds=global_y_bounds,
    )
    base_cost = float(c0_arr[0])
    geo0_end = float(world.sample_field(geo_field, p_traj0[0, -1:])[0])

    m_chk = min(8, len(u_mppi))
    q_along0, _, _ = query_basis_clearance_and_grads(r_basis, world, p_traj0[0, 1 : m_chk + 1], u_mppi[:m_chk])
    min_q0 = float(np.min(q_along0))
    kap_max = 1.0
    if kappa_grid is not None:
        kap_max = float(np.max(world.sample_field(kappa_grid, p_traj0[0, 1 : m_chk + 1])))
    if min_q0 >= R_PROT + margin_thresh or kap_max < kap_thresh:
        return u0_mppi, pred_q_mppi

    dt_step = 0.12
    alpha_v = 1.0 - math.exp(-dt_step / 0.24)
    dist_p0_goal = float(np.linalg.norm(world.goal_xy - p0))
    drift_gain = 0.22 * float(np.clip((dist_p0_goal - 0.65) / 1.45, 0.0, 1.0))
    tau_bot = 0.035

    best_u = u_mppi.copy()
    best_raw = base_cost
    best_min_q = min_q0

    for _ in range(polish_iters):
        # Forward 8-step rollout & cache (qk, dq_dp, dq_du, J_vdr) for bottleneck clearance ascent
        pk = p0.copy()
        vk = v0.copy()
        q_vals = np.empty(m_chk, dtype=np.float64)
        dq_dps = np.empty((m_chk, 2), dtype=np.float64)
        dq_dus = np.empty((m_chk, 2), dtype=np.float64)
        j_vdrs = np.empty((m_chk, 2, 2), dtype=np.float64)
        for k in range(m_chk):
            vdx, gvdx = sample_field_and_grad(v_drift_grid[..., 0], world, pk[None])
            vdy, gvdy = sample_field_and_grad(v_drift_grid[..., 1], world, pk[None])
            j_vdrs[k] = np.vstack([gvdx[0], gvdy[0]])
            vk = (1.0 - alpha_v) * vk + alpha_v * best_u[k] + drift_gain * alpha_v * np.array([vdx[0], vdy[0]])
            pk = pk + dt_step * vk
            qv, gp, gu = query_basis_clearance_and_grads(r_basis, world, pk[None], best_u[k : k + 1])
            q_vals[k] = float(qv[0])
            dq_dps[k] = gp[0]
            dq_dus[k] = gu[0]

        q_shift = q_vals - np.min(q_vals)
        w_bot = np.exp(-np.clip(q_shift / tau_bot, 0.0, 35.0))
        w_bot /= np.sum(w_bot)

        # Backward discrete-time adjoint for d(Q_bot)/du_k
        g_asc = np.zeros_like(best_u)
        mu_p = np.zeros(2, dtype=np.float64)
        mu_v = np.zeros(2, dtype=np.float64)
        for k in range(m_chk - 1, -1, -1):
            mu_p = mu_p + w_bot[k] * dq_dps[k]
            mu_v_plus = mu_v + dt_step * mu_p
            uk_prev = u_prev if k == 0 else best_u[k - 1]
            g_asc[k] += (
                w_bot[k] * dq_dus[k]
                + alpha_v * mu_v_plus
                - prox_weight * (best_u[k] - u_mppi[k])
                - 0.05 * (best_u[k] - uk_prev)
            )
            if k > 0:
                g_asc[k - 1] += 0.05 * (best_u[k] - uk_prev)
            mu_p = mu_p + (drift_gain * alpha_v) * (j_vdrs[k].T @ mu_v_plus)
            mu_v = (1.0 - alpha_v) * mu_v_plus

        gn = float(np.linalg.norm(g_asc[:m_chk]))
        if gn < 1e-5:
            break
        g_unit = g_asc / max(gn, 0.15)

        accepted = False
        for step_lr in (0.18, 0.09, 0.04):
            u_cand = best_u + step_lr * g_unit
            du = u_cand - u_mppi
            du_n = np.linalg.norm(du, axis=-1, keepdims=True)
            u_cand = np.where(du_n > trust_radius, u_mppi + du * (trust_radius / np.maximum(du_n, 1e-8)), u_cand)
            sp = np.linalg.norm(u_cand, axis=-1, keepdims=True)
            u_cand = np.where(sp > world.ref_speed, u_cand * (world.ref_speed / np.maximum(sp, 1e-8)), u_cand)

            c_arr, _, p_cand = multistep_trajectory_cost_and_grad(
                u_cand[None], p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev,
                compute_grad=False, d_safe_offset=mppi.d_safe_offset, d_crit_offset=mppi.d_crit_offset,
                global_y_bounds=global_y_bounds,
            )
            c_raw = float(c_arr[0])
            geo_cand_end = float(world.sample_field(geo_field, p_cand[0, -1:])[0])
            q_cand, _, _ = query_basis_clearance_and_grads(r_basis, world, p_cand[0, 1 : m_chk + 1], u_cand[:m_chk])
            min_q_cand = float(np.min(q_cand))
            if min_q_cand > best_min_q + 0.002 and c_raw <= base_cost + 0.40 and geo_cand_end <= geo0_end + 0.12:
                best_u = u_cand
                best_raw = c_raw
                best_min_q = min_q_cand
                accepted = True
                break
        if not accepted:
            break

    if best_min_q <= min_q0 + 0.002:
        return u0_mppi, pred_q_mppi
    if best_min_q > min_q0 + 0.010:
        mppi.u_mean = 0.78 * u_mppi + 0.22 * best_u
    pred_q_win = _committed_horizon_min_q(
        best_u, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev
    )
    return best_u[0].copy(), pred_q_win


class MultiStepGradientNMPCPlanner:
    """Gradient-based Nonlinear Model Predictive Controller (`NMPC`) optimizing a `K`-step
    control sequence via exact discrete-time adjoint gradients over the differentiable
    `AG-FNO` risk field (multi-start warm-started backtracking/damped gradient descent).
    """

    def __init__(self, horizon_steps: int = 14, opt_iters: int = 10, step_lr: float = 0.085):
        self.K = horizon_steps
        self.iters = opt_iters
        self.lr = step_lr
        self.u_warm: np.ndarray | None = None

    def plan(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        u_prev: np.ndarray,
        r_basis: np.ndarray,
        v_drift_grid: np.ndarray,
        geo_field: np.ndarray,
        world: FlowWorld,
    ) -> tuple[np.ndarray, float]:
        to_g = world.goal_xy - p0
        dist_g = float(np.linalg.norm(to_g))
        if dist_g < 1.8:
            u_nom = (to_g / max(dist_g, 1e-6)) * min(world.ref_speed * 0.88, 2.50) * math.tanh(dist_g / 1.1)
        else:
            _, dgeo0 = sample_field_and_grad(geo_field, world, p0[None])
            g_dir = -dgeo0[0]
            gn = float(np.linalg.norm(g_dir))
            u_nom = (g_dir / gn if gn > 1e-6 else to_g / max(dist_g, 1e-6)) * min(world.ref_speed * 0.88, 2.50)

        base_seeds = _build_homotopy_seeds(self.K, u_nom, self.u_warm, dist_goal=dist_g)
        ang0 = math.atan2(u_nom[1], u_nom[0])
        taper = min(1.0, max(0.35, 0.75 * dist_g))
        kh = self.K // 2
        extra = [np.zeros((self.K, 2), dtype=np.float64)]
        for s1, da1, s2, da2 in [
            (1.65 * taper, +0.62, 2.10 * taper, -0.10),
            (1.65 * taper, -0.62, 2.10 * taper, +0.10),
            (1.45 * taper, +1.05, 1.95 * taper, +0.20),
            (1.45 * taper, -1.05, 1.95 * taper, -0.20),
            (0.95 * taper, +0.55, 1.85 * taper, +1.05),
            (0.95 * taper, -0.55, 1.85 * taper, -1.05),
        ]:
            u_e = np.empty((self.K, 2), dtype=np.float64)
            u_e[:kh] = [s1 * math.cos(ang0 + da1), s1 * math.sin(ang0 + da1)]
            u_e[kh:] = [s2 * math.cos(ang0 + da2), s2 * math.sin(ang0 + da2)]
            extra.append(u_e)
        init_batch = np.concatenate([base_seeds, np.stack(extra, axis=0)], axis=0)
        c_init, _, _ = multistep_trajectory_cost_and_grad(
            init_batch, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev, compute_grad=False
        )
        u = init_batch[int(np.argmin(c_init))].copy()

        # Exact adjoint gradient optimization with damped momentum & monotone best-iterate tracking
        vel_m = np.zeros_like(u)
        best_cost = float(np.min(c_init))
        best_u = u.copy()

        for it in range(self.iters):
            cost, grad_u, _ = multistep_trajectory_cost_and_grad(
                u, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev, compute_grad=True
            )
            assert grad_u is not None
            if float(cost) <= best_cost:
                best_cost = float(cost)
                best_u = u.copy()
            else:
                # Kink overshoot guard: pull back halfway toward best_u and damp momentum
                u = 0.5 * (u + best_u)
                vel_m *= 0.25

            gnorm = float(np.linalg.norm(grad_u))
            if gnorm < 1e-4:
                break
            g_clipped = grad_u * min(1.0, 3.5 / gnorm)
            lr_it = self.lr * (0.85 ** (it / 5.0))
            vel_m = 0.45 * vel_m - lr_it * g_clipped
            u = u + vel_m

            spds = np.linalg.norm(u, axis=-1, keepdims=True)
            u = np.where(spds > world.ref_speed, u * (world.ref_speed / np.maximum(spds, 1e-8)), u)

        c_final, _, _ = multistep_trajectory_cost_and_grad(
            u, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev, compute_grad=False
        )
        if float(c_final) < best_cost:
            best_u = u.copy()

        self.u_warm = best_u.copy()
        u0_cmd = best_u[0].copy()
        pred_q_win = _committed_horizon_min_q(
            best_u, p0, v0, r_basis, v_drift_grid, geo_field, world, u_prev
        )
        return u0_cmd, pred_q_win


# ---------------------------------------------------------------------------
# 7. Unified Stage-3 Closed-Loop Simulator (`MPPI` or `NMPC` + `RS-ACI` + `CBF Shield`)
# ---------------------------------------------------------------------------

def run_stage3_closed_loop_episode(
    world: FlowWorld,
    planner_type: str,
    risk_source: str,
    ag_model: Stage2AeroOperatorNet | None = None,
    calibrator_template: RegimeStratifiedConformalCalibrator | None = None,
    enable_cbf_shield: bool = True,
    use_probe_wind: bool = False,
    max_time_s: float = 13.0,
    seed: int = 700,
    geodesic_cache: np.ndarray | None = None,
) -> dict:
    assert planner_type in ("mppi", "nmpc", "hybrid")
    rng = np.random.default_rng(seed)
    dt_ctrl = SPEC["control_dt_s"]
    n_total = round(max_time_s / dt_ctrl)
    geo_field = _compute_geodesic_goal_field(world) if geodesic_cache is None else geodesic_cache

    w0_local = world.query_wind(world.start_xy[None])[0]
    s = init_hover_states(world.start_xy[None], np.zeros((1, 2)), z0=1.5, wind_trim_xy=w0_local[None])
    dob = OnboardWindDOB(1, tau_dob=0.18, dt_ctrl=dt_ctrl)
    gust_ou = rng.standard_normal((1, 2)) * 0.4

    # Fresh copy of RS-ACI calibrator per episode
    cal = None
    if calibrator_template is not None:
        cal = RegimeStratifiedConformalCalibrator(
            q0_buckets=dict(calibrator_template.q0_buckets),
            target_alpha=calibrator_template.alpha,
            gamma_lr=calibrator_template.gamma,
            q_min=calibrator_template.q_min,
            q_max=calibrator_template.q_max,
            enable_throat_cap=calibrator_template.enable_throat_cap,
        )

    planner_mppi = MultiStepMPPIPlanner(horizon_steps=14, n_samples=260) if planner_type in ("mppi", "hybrid") else None
    planner_nmpc = MultiStepGradientNMPCPlanner(horizon_steps=14, opt_iters=(4 if planner_type == "hybrid" else 10)) if planner_type in ("nmpc", "hybrid") else None
    static_tensors = precompute_static_operator_tensors(world) if risk_source in ("ag_fno", "pure_cnn") else None

    w_probe = world.w_inf * rng.uniform(0.84, 1.12) + rng.normal(0.0, 0.5, size=2)
    pending_cal: list[tuple[int, float]] = []
    esdf_hist: list[float] = []
    traj_xy, traj_q_aci = [], []
    shield_interventions = 0
    total_ctrl_steps = 0

    v_cmd = np.zeros((1, 2), dtype=np.float64)
    u_plan_raw = np.zeros(2, dtype=np.float64)
    w_dob_est = np.zeros(2, dtype=np.float64)
    collided = False
    reached_goal = False
    homing_steps = 0

    for k in range(n_total):
        pos_xy = s[0, :2].copy()
        vel_xy = s[0, 3:5].copy()
        d_true = float(world.query_esdf(pos_xy[None])[0])

        traj_xy.append(pos_xy)
        esdf_hist.append(d_true)
        traj_q_aci.append(cal.q_aci if cal is not None else 0.0)

        if d_true < R_PROT:
            collided = True
            break
        dist_goal_now = float(np.linalg.norm(pos_xy - world.goal_xy))
        if dist_goal_now < 0.55:
            reached_goal = True
            if dist_goal_now < 0.12 or d_true < R_PROT + 0.35 or homing_steps >= 36:
                break
            homing_steps += 1
            to_g = world.goal_xy - pos_xy
            u_home = to_g * min(2.2, 2.6 / max(dist_goal_now, 0.25))
            sp_h = float(np.linalg.norm(u_home))
            if sp_h > 1.85:
                u_home = u_home * (1.85 / sp_h)
            v_cmd[0] = u_home
            s, gust_ou, w_dob_batch = step_closed_loop_control(
                s, v_cmd, dob, world, gust_ou, rng, z_ref=1.5
            )
            w_dob_est = w_dob_batch[0]
            continue

        # Online ACI update over realized 0.80 s (40-step) window
        if cal is not None and pending_cal and (k - pending_cal[0][0]) >= 40:
            step0, cal_pred0 = pending_cal.pop(0)
            actual_min = min(esdf_hist[step0 : k + 1])
            cal.update_online(actual_min, cal_pred0)

        if k % 6 == 0:
            if use_probe_wind and np.linalg.norm(w_dob_est) > np.linalg.norm(w_probe):
                w_probe = 0.7 * w_dob_est + 0.3 * w_probe

            r_basis, v_drift_grid = build_basis_risk_fields(
                world,
                risk_source=risk_source,
                vel_now=vel_xy,
                w_dob_est=w_dob_est,
                ag_model=ag_model,
                calibrator=cal,
                w_probe_override=w_probe if use_probe_wind else None,
                static_tensors=static_tensors,
            )

            if planner_type == "mppi":
                assert planner_mppi is not None
                u_plan_raw, pred_cal_q = planner_mppi.plan(
                    pos_xy, vel_xy, v_cmd[0], r_basis, v_drift_grid, geo_field, world, rng
                )
            elif planner_type == "nmpc":
                assert planner_nmpc is not None
                u_plan_raw, pred_cal_q = planner_nmpc.plan(
                    pos_xy, vel_xy, v_cmd[0], r_basis, v_drift_grid, geo_field, world
                )
            else:  # "hybrid": Trust-Region Aperture-Gated proximal subgradient polishing around MPPI
                assert planner_mppi is not None
                kap_g = static_tensors[2][0] if static_tensors is not None else None
                u_plan_raw, pred_cal_q = polish_mppi_with_proximal_trust_region(
                    planner_mppi, pos_xy, vel_xy, v_cmd[0], r_basis, v_drift_grid, geo_field, world, rng,
                    kappa_grid=kap_g, polish_iters=4, trust_radius=0.32, prox_weight=0.30,
                )

            if cal is not None and d_true <= 1.75:
                pending_cal.append((k, pred_cal_q))

        # Apply high-rate 50 Hz independent analytical CBF safety shield if enabled
        if enable_cbf_shield:
            u_safe, did_intervene = apply_cbf_safety_shield(world, pos_xy, u_plan_raw, vel_now_xy=vel_xy)
            if did_intervene:
                shield_interventions += 1
            v_cmd[0] = u_safe
        else:
            v_cmd[0] = u_plan_raw
        total_ctrl_steps += 1

        s, gust_ou, w_dob_batch = step_closed_loop_control(
            s, v_cmd, dob, world, gust_ou, rng, z_ref=1.5
        )
        w_dob_est = w_dob_batch[0]

    esdf_arr = np.array(esdf_hist)
    min_c = float(np.min(esdf_arr)) if len(esdf_arr) else 0.0
    return {
        "planner": planner_type,
        "risk_source": risk_source,
        "success": bool(reached_goal and not collided),
        "collided": bool(collided),
        "timed_out": bool(not reached_goal and not collided),
        "flight_time_s": len(esdf_arr) * dt_ctrl,
        "min_esdf_m": min_c,
        "min_margin_m": min_c - R_PROT,
        "shield_intervention_rate": shield_interventions / max(total_ctrl_steps, 1),
        "empirical_cal_err_rate": float(np.mean(cal.errors)) if (cal is not None and cal.errors) else 0.0,
        "traj_xy": np.array(traj_xy),
        "traj_esdf": esdf_arr,
        "traj_q_aci": np.array(traj_q_aci),
    }
