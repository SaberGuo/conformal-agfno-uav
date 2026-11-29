"""Ground-truth closed-loop clearance & endpoint oracle, analytical wind-aware ESDF
baselines, action-conditioned Local-Spectral (2D FNO + Local Conv + FiLM) vs.
Pure Local CNN operators with exact analytical gradients, Online Conformal Risk
Calibration, and a unified action-conditioned receding-horizon planner.
"""
from __future__ import annotations

import heapq
import math
import numpy as np

from flow_worlds import FlowWorld, compute_esdf
from quadrotor_plant import (
    HOVER_OM,
    MASS,
    R_PROT,
    SPEC,
    OnboardWindDOB,
    init_hover_states,
    step_closed_loop_control,
)


# ---------------------------------------------------------------------------
# 1. Ground-Truth 17D Closed-Loop Swept-Clearance & Endpoint Rollout Oracle
# ---------------------------------------------------------------------------

def rollout_minimum_clearance_grid(
    world: FlowWorld,
    query_xy: np.ndarray,
    init_vel_xy: np.ndarray,
    cmd_vel_xy: np.ndarray,
    horizon_s: float = 0.80,
    n_mc: int = 5,
    trim_to_local_wind: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Simulate batched 17D rigid-body + 4-rotor + SO(3) + DOB trajectories from `query_xy` (N, 2)
    with initial velocity `init_vel_xy` executing velocity command `cmd_vel_xy` for `horizon_s`.
    Returns ground-truth `mean_dmin`, `q15_dmin`, `coll_prob`, `cvar_viol`, and `mean_dxy` (N, 2).
    """
    query_xy = np.atleast_2d(np.asarray(query_xy, dtype=np.float64))
    N = len(query_xy)
    dt_ctrl = SPEC["control_dt_s"]
    n_steps = round(horizon_s / dt_ctrl)

    init_esdf = world.query_esdf(query_xy)
    inside_start = init_esdf <= 0.0
    free_idx = np.flatnonzero(~inside_start)

    mc_clear = np.repeat(init_esdf[:, None], n_mc, axis=1)
    v0_all = np.broadcast_to(np.asarray(init_vel_xy, dtype=np.float64), (N, 2))
    vcmd_all = np.broadcast_to(np.asarray(cmd_vel_xy, dtype=np.float64), (N, 2))
    mean_dxy = horizon_s * vcmd_all.copy()

    rng = np.random.default_rng(seed)
    chunk_pts = max(1, 8192 // max(n_mc, 1))
    c1 = 4.0 * SPEC["rotor_drag"] * HOVER_OM
    c2 = SPEC["fuselage_cda_half_rho"][0]

    for start_i in range(0, len(free_idx), chunk_pts):
        sub_idx = free_idx[start_i : start_i + chunk_pts]
        xy_rep = np.repeat(query_xy[sub_idx], n_mc, axis=0)
        v0_rep = np.repeat(v0_all[sub_idx], n_mc, axis=0)
        vcmd_rep = np.repeat(vcmd_all[sub_idx], n_mc, axis=0)
        B = len(xy_rep)

        local_w0 = world.query_wind(xy_rep) if trim_to_local_wind else None
        s = init_hover_states(xy_rep, v0_rep, z0=1.5, wind_trim_xy=local_w0)
        dob = OnboardWindDOB(B, tau_dob=0.18, dt_ctrl=dt_ctrl)
        if local_w0 is not None:
            u_rel0 = v0_rep - local_w0
            rel_mag = np.linalg.norm(u_rel0, axis=-1, keepdims=True)
            dob.d_hat[:, :2] = -(c1 * u_rel0 + c2 * rel_mag * u_rel0) / MASS
            dob.prev_v = s[:, 3:6].copy()

        gust_ou = rng.standard_normal((B, 2)) * 0.5
        prev_xy = s[:, :2].copy()
        min_clear = world.query_esdf(prev_xy).copy()

        for _ in range(n_steps):
            s, gust_ou, _ = step_closed_loop_control(
                s, vcmd_rep, dob, world, gust_ou, rng, z_ref=1.5
            )
            cur_xy = s[:, :2]
            c_cur = world.query_esdf(cur_xy)
            seg_len = np.linalg.norm(cur_xy - prev_xy, axis=-1)
            swept_c = np.minimum(min_clear, c_cur - 0.25 * seg_len)
            min_clear = np.minimum(min_clear, swept_c)
            prev_xy = cur_xy.copy()

        mc_clear[sub_idx] = min_clear.reshape(len(sub_idx), n_mc)
        dxy_mc = (s[:, :2] - xy_rep).reshape(len(sub_idx), n_mc, 2)
        mean_dxy[sub_idx] = np.mean(dxy_mc, axis=1)

    mean_dmin = np.mean(mc_clear, axis=1)
    q15_dmin = np.quantile(mc_clear, 0.15, axis=1)
    coll_prob = np.mean(mc_clear < R_PROT, axis=1)
    viol = R_PROT - mc_clear
    q75_viol = np.quantile(viol, 0.75, axis=1, keepdims=True)
    tail_mask = viol >= q75_viol
    cvar_viol = np.sum(viol * tail_mask, axis=1) / np.maximum(np.sum(tail_mask, axis=1), 1)

    return {
        "mean_dmin": mean_dmin,
        "q15_dmin": q15_dmin,
        "coll_prob": coll_prob,
        "cvar_viol": cvar_viol,
        "mean_dxy": mean_dxy,
        "inside_obstacle": inside_start,
    }


# ---------------------------------------------------------------------------
# 2. Analytical Action-Conditioned ESDF & Wind-Shifted Ellipsoidal Baselines
# ---------------------------------------------------------------------------

def _nominal_tracking_arc(
    base_xy: np.ndarray, v0_xy: np.ndarray, vcmd_xy: np.ndarray, tau: float, tau_v: float = 0.26
) -> np.ndarray:
    """First-order closed-loop velocity response trajectory p(tau) in calm air."""
    alpha = tau_v * (1.0 - math.exp(-tau / tau_v))
    disp = vcmd_xy * tau + (v0_xy - vcmd_xy) * alpha
    return base_xy + disp


def predict_static_esdf_action_field(
    esdf_grid: np.ndarray,
    world: FlowWorld,
    v0_xy: np.ndarray,
    vcmd_xy: np.ndarray,
    horizon_s: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 1: Wind-blind kinematic trajectory clearance `(ny, nx)` and endpoint displacement `(ny, nx, 2)`."""
    xx, yy = np.meshgrid(world.xs, world.ys, indexing="xy")
    base_xy = np.stack([xx, yy], axis=-1)
    v0 = np.asarray(v0_xy, dtype=np.float64)
    vc = np.asarray(vcmd_xy, dtype=np.float64)

    d_min = esdf_grid.copy()
    for frac in (0.20, 0.45, 0.72, 1.00):
        q_xy = _nominal_tracking_arc(base_xy, v0[None, None, :], vc[None, None, :], frac * horizon_s)
        d_min = np.minimum(d_min, world.sample_field(esdf_grid, q_xy))
    dxy_end = _nominal_tracking_arc(np.zeros_like(base_xy), v0[None, None, :], vc[None, None, :], horizon_s)
    return d_min, dxy_end


def predict_isotropic_inflated_action_field(
    esdf_grid: np.ndarray,
    world: FlowWorld,
    v0_xy: np.ndarray,
    vcmd_xy: np.ndarray,
    wind_est_xy: np.ndarray,
    horizon_s: float = 0.80,
    iso_gain_s: float = 0.052,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 2: Isotropic robust safety-margin inflation proportional to wind speed."""
    d_min, dxy_end = predict_static_esdf_action_field(esdf_grid, world, v0_xy, vcmd_xy, horizon_s=horizon_s)
    return d_min - iso_gain_s * float(np.linalg.norm(wind_est_xy)), dxy_end


def predict_wind_shifted_ellipsoidal_action_field(
    esdf_grid: np.ndarray,
    world: FlowWorld,
    v0_xy: np.ndarray,
    vcmd_xy: np.ndarray,
    wind_assumed: np.ndarray,
    dob_trimmed_wind: np.ndarray | None = None,
    horizon_s: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 3 (Analytical Wind-Shifted Ellipsoidal ESDF):
    Models transient drift from mismatch between `wind_assumed` and the drone's current
    DOB trim state `dob_trimmed_wind`, plus turbulent gust dispersion along wind!

    - For `dob_wind_esdf` (Reactive DOB): `wind_assumed = w_dob_est` AND `dob_trimmed_wind = w_dob_est`
      (assumes wind ahead equals current local DOB wind — completely blind to an upcoming corner shear!).
    - For `freestream_wind_esdf`: `wind_assumed = w_inf`, `dob_trimmed_wind = w_inf` in open space
      (assumes uniform steady freestream wind everywhere — misses calm-to-shear untrimmed step & Venturi speedup!).
    """
    ny, nx = esdf_grid.shape
    xx, yy = np.meshgrid(world.xs, world.ys, indexing="xy")
    base_xy = np.stack([xx, yy], axis=-1)

    v0 = np.asarray(v0_xy, dtype=np.float64)
    vc = np.asarray(vcmd_xy, dtype=np.float64)
    w = np.broadcast_to(np.asarray(wind_assumed, dtype=np.float64), (ny, nx, 2))
    w_trim = w if dob_trimmed_wind is None else np.broadcast_to(np.asarray(dob_trimmed_wind, dtype=np.float64), (ny, nx, 2))

    # Uncompensated aerodynamic acceleration from velocity change + wind step relative to trim
    c1 = 4.0 * SPEC["rotor_drag"] * HOVER_OM
    c2 = SPEC["fuselage_cda_half_rho"][0]
    u_rel_new = w - vc[None, None, :]
    u_rel_trim = w_trim - v0[None, None, :]
    a_new = (c1 * u_rel_new + c2 * np.linalg.norm(u_rel_new, axis=-1, keepdims=True) * u_rel_new) / MASS
    a_trim = (c1 * u_rel_trim + c2 * np.linalg.norm(u_rel_trim, axis=-1, keepdims=True) * u_rel_trim) / MASS
    da_uncomp = a_new - a_trim  # (ny, nx, 2)

    # Also check tilt saturation excess when |a_new| approaches max_lat_acc_mps2!
    a_req_mag = np.linalg.norm(a_new, axis=-1, keepdims=True)
    sat_excess = np.maximum(0.0, a_req_mag - 0.82 * SPEC["max_lat_acc_mps2"]) * (
        a_new / np.maximum(a_req_mag, 1e-8)
    )

    tau_lag = 0.25
    w_mag = np.linalg.norm(w, axis=-1)
    d_min = esdf_grid.copy()
    dxy_end = np.zeros_like(base_xy)

    for frac in (0.20, 0.45, 0.72, 1.00):
        tau = frac * horizon_s
        nom_xy = _nominal_tracking_arc(base_xy, v0[None, None, :], vc[None, None, :], tau)
        tau_tr = min(tau, tau_lag)
        drift_xy = 0.5 * da_uncomp * (tau_tr * (2.0 * tau - tau_tr)) + 0.5 * sat_excess * (tau ** 2)
        gust_margin = 0.020 * w_mag * math.sqrt(tau)
        q_xy = nom_xy + drift_xy
        d_min = np.minimum(d_min, world.sample_field(esdf_grid, q_xy) - gust_margin)
        if frac == 1.00:
            dxy_end = q_xy - base_xy

    return d_min, dxy_end


# Backwards-compatible wrappers for Experiment 1 static/single-velocity calls
def predict_static_esdf_clearance(
    esdf_grid: np.ndarray, world: FlowWorld, vel_xy: np.ndarray, horizon_s: float = 0.90
) -> np.ndarray:
    d, _ = predict_static_esdf_action_field(
        esdf_grid, world, vel_xy, np.zeros(2), horizon_s=horizon_s
    )
    return d


def predict_isotropic_inflated_clearance(
    esdf_grid: np.ndarray,
    world: FlowWorld,
    vel_xy: np.ndarray,
    wind_est_xy: np.ndarray,
    horizon_s: float = 0.90,
    iso_gain_s: float = 0.052,
) -> np.ndarray:
    d, _ = predict_isotropic_inflated_action_field(
        esdf_grid, world, vel_xy, np.zeros(2), wind_est_xy, horizon_s=horizon_s, iso_gain_s=iso_gain_s
    )
    return d


def predict_wind_shifted_ellipsoidal_clearance(
    esdf_grid: np.ndarray,
    world: FlowWorld,
    vel_xy: np.ndarray,
    wind_field_or_vec: np.ndarray,
    horizon_s: float = 0.90,
) -> np.ndarray:
    d, _ = predict_wind_shifted_ellipsoidal_action_field(
        esdf_grid, world, vel_xy, np.zeros(2), wind_field_or_vec, horizon_s=horizon_s
    )
    return d


# ---------------------------------------------------------------------------
# 3. Exact-Gradient NumPy Neural Operators: PureLocalCNN vs. LocalSpectralFNO
# ---------------------------------------------------------------------------

def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    y = x * sig
    grad = sig * (1.0 + x * (1.0 - sig))
    return y, grad


def _conv2d_3x3_forward(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    B, Cin, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    Cout = weight.shape[0]
    y = np.zeros((B, Cout, H, W), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            sl = xp[:, :, ky : ky + H, kx : kx + W]
            y += np.einsum("bchw,oc->bohw", sl, weight[:, :, ky, kx], optimize=True)
    return y


def _conv2d_3x3_backward(
    dy: np.ndarray, x: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    B, Cin, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    dyp = np.pad(dy, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    dw = np.zeros_like(weight)
    dx = np.zeros_like(x)
    for ky in range(3):
        for kx in range(3):
            sl = xp[:, :, ky : ky + H, kx : kx + W]
            dw[:, :, ky, kx] = np.einsum("bohw,bchw->oc", dy, sl, optimize=True)
            dysl = dyp[:, :, 2 - ky : 2 - ky + H, 2 - kx : 2 - kx + W]
            dx += np.einsum("bohw,oc->bchw", dysl, weight[:, :, ky, kx], optimize=True)
    return dx, dw


def _spectral2d_forward(
    x: np.ndarray, w_re: np.ndarray, w_im: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    B, Cin, H, W = x.shape
    _, Cout, _, my, mx = w_re.shape
    my_eff = min(my, H // 2)
    mx_eff = min(mx, W // 2)

    x_ft = np.fft.fft2(x, axes=(-2, -1), norm="ortho")
    out_ft = np.zeros((B, Cout, H, W), dtype=np.complex128)
    wc = w_re + 1j * w_im

    slices = [
        (0, slice(0, my_eff), slice(0, mx_eff)),
        (1, slice(H - my_eff, H), slice(0, mx_eff)),
        (2, slice(0, my_eff), slice(W - mx_eff, W)),
        (3, slice(H - my_eff, H), slice(W - mx_eff, W)),
    ]
    for q_idx, sy, sx in slices:
        wq = wc[q_idx, :, :, :my_eff, :mx_eff]
        out_ft[:, :, sy, sx] = np.einsum(
            "bchw,ochw->bohw", x_ft[:, :, sy, sx], wq, optimize=True
        )

    y = np.fft.ifft2(out_ft, axes=(-2, -1), norm="ortho").real
    return y, x_ft


def _spectral2d_backward(
    dy: np.ndarray, x_ft: np.ndarray, w_re: np.ndarray, w_im: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, Cout, H, W = dy.shape
    _, _, Cin, my, mx = w_re.shape
    my_eff = min(my, H // 2)
    mx_eff = min(mx, W // 2)

    dy_ft = np.fft.fft2(dy, axes=(-2, -1), norm="ortho")
    wc = w_re + 1j * w_im
    dx_ft = np.zeros((B, Cin, H, W), dtype=np.complex128)
    dw_c = np.zeros_like(wc)

    slices = [
        (0, slice(0, my_eff), slice(0, mx_eff)),
        (1, slice(H - my_eff, H), slice(0, mx_eff)),
        (2, slice(0, my_eff), slice(W - mx_eff, W)),
        (3, slice(H - my_eff, H), slice(W - mx_eff, W)),
    ]
    for q_idx, sy, sx in slices:
        g_sub = dy_ft[:, :, sy, sx]
        x_sub = x_ft[:, :, sy, sx]
        dw_c[q_idx, :, :, :my_eff, :mx_eff] = np.einsum(
            "bohw,bchw->ochw", g_sub, np.conj(x_sub), optimize=True
        )
        dx_ft[:, :, sy, sx] = np.einsum(
            "bohw,ochw->bchw", g_sub, np.conj(wc[q_idx, :, :, :my_eff, :mx_eff]), optimize=True
        )

    dx = np.fft.ifft2(dx_ft, axes=(-2, -1), norm="ortho").real
    return dx, dw_c.real, dw_c.imag


class AeroRiskOperatorNet:
    """Action-conditioned Local-Spectral (`local_fno`) vs. Pure Local (`pure_cnn`) risk & reachability operator.

    Inputs:
      field_x: (B, 5, H, W) = [occ, p_unknown, esdf_clipped, grad_x, grad_y]
      cond_c:  (B, 8)       = [v0x/4, v0y/4, vcmdx/4, vcmdy/4, wx/8, wy/8, |vcmd|/4, |w|/8]
      esdf_raw:(B, H, W)
      nom_dxy: (B, 2)       = nominal calm displacement `0.80 * vcmd_xy` (or zeros if omitted)
    Outputs:
      pred:    (B, 4, H, W) = [mean_dmin, q15_dmin, dxy_x, dxy_y]
    """

    def __init__(
        self,
        arch: str = "local_fno",
        c_in: int = 5,
        c_cond: int = 8,
        width: int = 8,
        modes_y: int = 5,
        modes_x: int = 6,
        cnn_width: int | None = None,
        seed: int = 0,
    ):
        assert arch in ("local_fno", "pure_cnn")
        self.arch = arch
        self.c_in = c_in
        self.c_cond = c_cond
        self.width = width
        self.modes_y = modes_y
        self.modes_x = modes_x

        rng = np.random.default_rng(seed)
        w = width if arch == "local_fno" else (cnn_width if cnn_width is not None else 40)
        self.w = w

        self.params: dict[str, np.ndarray] = {
            "lift_w": rng.normal(0.0, 1.0 / math.sqrt(c_in), (w, c_in)),
            "lift_b": np.zeros(w, dtype=np.float64),
        }
        for l in range(2):
            self.params[f"w1x1_{l}"] = rng.normal(0.0, 1.0 / math.sqrt(w), (w, w))
            self.params[f"conv_{l}"] = rng.normal(0.0, 1.0 / math.sqrt(9 * w), (w, w, 3, 3))
            self.params[f"film_w_{l}"] = rng.normal(0.0, 0.15 / math.sqrt(c_cond), (2 * w, c_cond))
            self.params[f"film_b_{l}"] = np.concatenate([np.ones(w), np.zeros(w)])
            if arch == "local_fno":
                scale_sp = 0.35 / math.sqrt(w * modes_y * modes_x)
                self.params[f"spec_re_{l}"] = rng.normal(0.0, scale_sp, (4, w, w, modes_y, modes_x))
                self.params[f"spec_im_{l}"] = rng.normal(0.0, scale_sp, (4, w, w, modes_y, modes_x))

        self.params["head_w"] = rng.normal(0.0, 0.05 / math.sqrt(w), (4, w))
        self.params["head_b"] = np.zeros(4, dtype=np.float64)

        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def num_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(
        self,
        field_x: np.ndarray,
        cond_c: np.ndarray,
        esdf_raw: np.ndarray,
        nom_dxy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        p = self.params
        cache: dict = {"field_x": field_x, "cond_c": cond_c}

        v0 = np.einsum("bchw,oc->bohw", field_x, p["lift_w"], optimize=True) + p["lift_b"][None, :, None, None]
        h, g_lift = _silu(v0)
        cache["g_lift"] = g_lift
        cache["h_in_0"] = h

        for l in range(2):
            h_in = h
            y_lin = np.einsum("bchw,oc->bohw", h_in, p[f"w1x1_{l}"], optimize=True)
            y_loc = _conv2d_3x3_forward(h_in, p[f"conv_{l}"])
            if self.arch == "local_fno":
                y_sp, x_ft = _spectral2d_forward(h_in, p[f"spec_re_{l}"], p[f"spec_im_{l}"])
                cache[f"x_ft_{l}"] = x_ft
                u_sum = y_lin + y_loc + y_sp
            else:
                u_sum = y_lin + y_loc

            film = cond_c @ p[f"film_w_{l}"].T + p[f"film_b_{l}"][None, :]
            gamma, beta = film[:, : self.w], film[:, self.w :]
            z = gamma[:, :, None, None] * u_sum + beta[:, :, None, None]
            act, g_act = _silu(z)
            h = h_in + act

            cache[f"u_sum_{l}"] = u_sum
            cache[f"gamma_{l}"] = gamma
            cache[f"g_act_{l}"] = g_act
            if l == 0:
                cache["h_in_1"] = h

        cache["h_final"] = h
        raw_out = np.einsum("bchw,oc->bohw", h, p["head_w"], optimize=True) + p["head_b"][None, :, None, None]
        if nom_dxy is None:
            # Default nominal displacement from cond_c[:, 2:4] * 4.0 * 0.80s
            nom_dxy = cond_c[:, 2:4] * (4.0 * 0.80)
        base = np.concatenate(
            [
                esdf_raw[:, None, :, :],
                esdf_raw[:, None, :, :],
                np.broadcast_to(nom_dxy[:, 0:1, None, None], (len(field_x), 1, *esdf_raw.shape[1:])),
                np.broadcast_to(nom_dxy[:, 1:2, None, None], (len(field_x), 1, *esdf_raw.shape[1:])),
            ],
            axis=1,
        )
        return base + raw_out, cache

    def backward(self, dpred: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        p = self.params
        grads: dict[str, np.ndarray] = {}

        h_final = cache["h_final"]
        grads["head_w"] = np.einsum("bohw,bchw->oc", dpred, h_final, optimize=True)
        grads["head_b"] = np.sum(dpred, axis=(0, 2, 3))
        dh = np.einsum("bohw,oc->bchw", dpred, p["head_w"], optimize=True)

        cond_c = cache["cond_c"]
        for l in (1, 0):
            h_in = cache[f"h_in_{l}"]
            dz = dh * cache[f"g_act_{l}"]
            u_sum = cache[f"u_sum_{l}"]
            gamma = cache[f"gamma_{l}"]

            dgamma = np.sum(dz * u_sum, axis=(2, 3))
            dbeta = np.sum(dz, axis=(2, 3))
            dfilm = np.concatenate([dgamma, dbeta], axis=-1)
            grads[f"film_w_{l}"] = dfilm.T @ cond_c
            grads[f"film_b_{l}"] = np.sum(dfilm, axis=0)

            du = dz * gamma[:, :, None, None]
            grads[f"w1x1_{l}"] = np.einsum("bohw,bchw->oc", du, h_in, optimize=True)
            dh_lin = np.einsum("bohw,oc->bchw", du, p[f"w1x1_{l}"], optimize=True)
            dh_loc, grads[f"conv_{l}"] = _conv2d_3x3_backward(du, h_in, p[f"conv_{l}"])

            if self.arch == "local_fno":
                dh_sp, grads[f"spec_re_{l}"], grads[f"spec_im_{l}"] = _spectral2d_backward(
                    du, cache[f"x_ft_{l}"], p[f"spec_re_{l}"], p[f"spec_im_{l}"]
                )
                dh = dh + dh_lin + dh_loc + dh_sp
            else:
                dh = dh + dh_lin + dh_loc

        dv0 = dh * cache["g_lift"]
        field_x = cache["field_x"]
        grads["lift_w"] = np.einsum("bohw,bchw->oc", dv0, field_x, optimize=True)
        grads["lift_b"] = np.sum(dv0, axis=(0, 2, 3))
        return grads

    def loss_and_grads(
        self,
        field_x: np.ndarray,
        cond_c: np.ndarray,
        esdf_raw: np.ndarray,
        target_mean: np.ndarray,
        target_q15: np.ndarray,
        valid_mask: np.ndarray,
        target_dxy: np.ndarray | None = None,
        tau_q: float = 0.15,
    ) -> tuple[float, dict[str, np.ndarray]]:
        pred, cache = self.forward(field_x, cond_c, esdf_raw)
        pred_mean = pred[:, 0]
        pred_q15 = pred[:, 1]

        w_imp = valid_mask * (1.0 + 1.6 * np.exp(-np.maximum(esdf_raw, 0.0) / 1.5))
        norm_denom = max(float(np.sum(w_imp)), 1.0)

        diff_m = pred_mean - target_mean
        delta_h = 0.25
        abs_m = np.abs(diff_m)
        huber = np.where(abs_m <= delta_h, 0.5 * diff_m * diff_m / delta_h, abs_m - 0.5 * delta_h)
        g_mean = np.where(abs_m <= delta_h, diff_m / delta_h, np.sign(diff_m)) * w_imp / norm_denom

        err_q = target_q15 - pred_q15
        eps_s = 0.06
        sig_q = 1.0 / (1.0 + np.exp(-np.clip(err_q / eps_s, -30.0, 30.0)))
        pinball = (tau_q - 1.0) * err_q + eps_s * np.logaddexp(0.0, err_q / eps_s)
        g_q15 = ((1.0 - tau_q) - sig_q) * w_imp / norm_denom

        mono_viol = np.maximum(0.0, pred_q15 - pred_mean)
        g_mono = 0.5 * mono_viol * w_imp / norm_denom

        total_l = huber + 1.5 * pinball + 0.25 * mono_viol * mono_viol

        if target_dxy is not None:
            # target_dxy: (B, 2, H, W)
            diff_xy = pred[:, 2:4] - target_dxy
            l_xy = 0.20 * np.sum(diff_xy * diff_xy, axis=1)
            g_xy = 0.40 * diff_xy * w_imp[:, None, :, :] / norm_denom
            total_l = total_l + l_xy
        else:
            g_xy = np.zeros_like(pred[:, 2:4])

        loss = float(np.sum(total_l * w_imp) / norm_denom)
        dpred = np.concatenate(
            [
                (g_mean - g_mono)[:, None],
                (1.5 * g_q15 + g_mono)[:, None],
                g_xy,
            ],
            axis=1,
        )
        grads = self.backward(dpred, cache)
        return loss, grads

    def adam_step(
        self,
        grads: dict[str, np.ndarray],
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
    ) -> None:
        self._step += 1
        b1_corr = 1.0 - beta1 ** self._step
        b2_corr = 1.0 - beta2 ** self._step
        for k, p_val in self.params.items():
            g = grads[k] + (weight_decay * p_val if "b" not in k and "film_b" not in k else 0.0)
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g * g)
            m_hat = self._m[k] / b1_corr
            v_hat = self._v[k] / b2_corr
            self.params[k] = p_val - lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def build_operator_inputs(
    world: FlowWorld,
    v0_xy: np.ndarray,
    vcmd_xy: np.ndarray,
    w_prior_xy: np.ndarray,
    lidar_obs: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct `(1, 5, H, W)` spatial input tensor and `(1, 8)` normalized action-wind condition."""
    if lidar_obs is None:
        occ_ch = world.occ.astype(np.float64)
        unk_ch = np.zeros_like(occ_ch)
        esdf_raw = world.esdf
        grad = world.grad_esdf
    else:
        occ_ch = lidar_obs["p_occ"]
        unk_ch = lidar_obs["p_unknown"]
        esdf_raw = lidar_obs["d_obs"]
        _, grad = compute_esdf(occ_ch > 0.5, world.dx) if np.any(occ_ch > 0.5) else (esdf_raw, world.grad_esdf)

    esdf_clip = np.clip(esdf_raw, -0.5, 4.0) / 4.0
    field_x = np.stack([occ_ch, unk_ch, esdf_clip, grad[..., 0], grad[..., 1]], axis=0)[None]

    v0x, v0y = float(v0_xy[0]), float(v0_xy[1])
    vcx, vcy = float(vcmd_xy[0]), float(vcmd_xy[1])
    wx, wy = float(w_prior_xy[0]), float(w_prior_xy[1])
    cond_c = np.array(
        [[
            v0x / 4.0,
            v0y / 4.0,
            vcx / 4.0,
            vcy / 4.0,
            wx / 8.0,
            wy / 8.0,
            math.hypot(vcx, vcy) / 4.0,
            math.hypot(wx, wy) / 8.0,
        ]],
        dtype=np.float64,
    )
    return field_x, cond_c, esdf_raw[None]


# ---------------------------------------------------------------------------
# 4. Online Adaptive Conformal Risk Calibrator (ACI)
# ---------------------------------------------------------------------------

class OnlineConformalCalibrator:
    """One-sided Online Adaptive Conformal Risk Control (`q_offset >= 0`):
        q_{t+1} = clip(q_t + eta * (1{d_real < d_pred - q_t} - alpha), 0.0, 0.75)
    """

    def __init__(self, target_alpha: float = 0.15, step_lr: float = 0.08, init_offset: float = 0.0):
        self.alpha = target_alpha
        self.lr = step_lr
        self.q_offset = init_offset
        self.history_err: list[int] = []

    def calibrate_clearance(self, pred_q15: np.ndarray | float) -> np.ndarray | float:
        return pred_q15 - self.q_offset

    def update(self, actual_dmin: float, past_pred_q15: float) -> float:
        miss = 1 if actual_dmin < (past_pred_q15 - self.q_offset) else 0
        self.history_err.append(miss)
        self.q_offset = float(
            np.clip(self.q_offset + self.lr * (miss - self.alpha), 0.0, 0.75)
        )
        return self.q_offset


# ---------------------------------------------------------------------------
# 5. Unified Action-Conditioned Receding-Horizon Closed-Loop Planner
# ---------------------------------------------------------------------------

def _compute_geodesic_goal_field(world: FlowWorld) -> np.ndarray:
    ny, nx = world.shape
    passable = world.esdf > (R_PROT + 0.03)
    gx_f, gy_f = world.world_to_grid_float(world.goal_xy)
    gx = int(np.clip(round(float(gx_f)), 0, nx - 1))
    gy = int(np.clip(round(float(gy_f)), 0, ny - 1))

    dist = np.full((ny, nx), 1e6, dtype=np.float64)
    dist[gy, gx] = 0.0
    pq = [(0.0, gy, gx)]
    nbrs = [
        (-1, 0, world.dx), (1, 0, world.dx), (0, -1, world.dx), (0, 1, world.dx),
        (-1, -1, 1.41421356 * world.dx), (-1, 1, 1.41421356 * world.dx),
        (1, -1, 1.41421356 * world.dx), (1, 1, 1.41421356 * world.dx),
    ]
    while pq:
        d_cur, y, x = heapq.heappop(pq)
        if d_cur > dist[y, x] + 1e-9:
            continue
        for dy, dx_i, step_cost in nbrs:
            ny_i, nx_i = y + dy, x + dx_i
            if 0 <= ny_i < ny and 0 <= nx_i < nx:
                extra = 0.0 if passable[ny_i, nx_i] else 25.0 * step_cost
                nd = d_cur + step_cost + extra
                if nd < dist[ny_i, nx_i] - 1e-9:
                    dist[ny_i, nx_i] = nd
                    heapq.heappush(pq, (nd, ny_i, nx_i))
    return dist


def _score_candidates_at_pos(
    world: FlowWorld,
    pos_xy: np.ndarray,
    vel_xy: np.ndarray,
    cands: np.ndarray,
    w_dob_est: np.ndarray,
    method_name: str,
    operator_model: AeroRiskOperatorNet | None,
    conformal: OnlineConformalCalibrator | None,
    horizon_s: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict `(mc_q15, end_xy)` of shape `(M,)` and `(M, 2)` starting AT `pos_xy`
    for each candidate velocity command `cands[m]` `(M, 2)`.
    """
    M = len(cands)
    if method_name in ("pure_cnn", "local_fno"):
        assert operator_model is not None
        fx1, _, eraw1 = build_operator_inputs(world, vel_xy, cands[0], world.w_inf)
        fx_b = np.repeat(fx1, M, axis=0)
        eraw_b = np.repeat(eraw1, M, axis=0)
        v0x, v0y = float(vel_xy[0]), float(vel_xy[1])
        wx, wy = float(world.w_inf[0]), float(world.w_inf[1])
        wmag = math.hypot(wx, wy) / 8.0
        cond_b = np.column_stack(
            [
                np.full(M, v0x / 4.0),
                np.full(M, v0y / 4.0),
                cands[:, 0] / 4.0,
                cands[:, 1] / 4.0,
                np.full(M, wx / 8.0),
                np.full(M, wy / 8.0),
                np.linalg.norm(cands, axis=-1) / 4.0,
                np.full(M, wmag),
            ]
        )
        pred_b, _ = operator_model.forward(fx_b, cond_b, eraw_b)  # (M, 4, ny, nx)
        # Bilinearly sample at `pos_xy` across all M candidate maps
        maps_hwc = np.moveaxis(pred_b, 1, -1)  # (M, ny, nx, 4)
        mc_q15 = np.empty(M, dtype=np.float64)
        end_xy = np.empty((M, 2), dtype=np.float64)
        for m in range(M):
            val4 = world.sample_field(maps_hwc[m], pos_xy[None])[0]
            mc_q15[m] = val4[1]
            end_xy[m] = pos_xy + val4[2:4]
        if conformal is not None:
            mc_q15 = conformal.calibrate_clearance(mc_q15)
        return mc_q15, end_xy

    # Fast exact analytical evaluation AT `pos_xy` (no need to evaluate whole grid!)
    mc_q15 = np.empty(M, dtype=np.float64)
    end_xy = np.empty((M, 2), dtype=np.float64)
    c1 = 4.0 * SPEC["rotor_drag"] * HOVER_OM
    c2 = SPEC["fuselage_cda_half_rho"][0]

    for m in range(M):
        vc = cands[m]
        if method_name in ("static_esdf", "isotropic_esdf"):
            d_min = float(world.query_esdf(pos_xy[None])[0])
            p_end = pos_xy.copy()
            for frac in (0.20, 0.45, 0.72, 1.00):
                q_pt = _nominal_tracking_arc(pos_xy, vel_xy, vc, frac * horizon_s)
                d_min = min(d_min, float(world.query_esdf(q_pt[None])[0]))
                if frac == 1.00:
                    p_end = q_pt
            if method_name == "isotropic_esdf":
                d_min -= 0.052 * float(np.linalg.norm(world.w_inf))
            mc_q15[m] = d_min
            end_xy[m] = p_end
        elif method_name in ("dob_wind_esdf", "freestream_wind_esdf"):
            w_ass = w_dob_est if method_name == "dob_wind_esdf" else world.w_inf
            w_tr = w_dob_est if method_name == "dob_wind_esdf" else world.w_inf
            u_new = w_ass - vc
            u_tr = w_tr - vel_xy
            a_new = (c1 * u_new + c2 * np.linalg.norm(u_new) * u_new) / MASS
            a_tr = (c1 * u_tr + c2 * np.linalg.norm(u_tr) * u_tr) / MASS
            da = a_new - a_tr
            a_mag = float(np.linalg.norm(a_new))
            sat = max(0.0, a_mag - 0.82 * SPEC["max_lat_acc_mps2"]) * (a_new / max(a_mag, 1e-8))
            w_mag = float(np.linalg.norm(w_ass))
            d_min = float(world.query_esdf(pos_xy[None])[0])
            p_end = pos_xy.copy()
            for frac in (0.20, 0.45, 0.72, 1.00):
                tau = frac * horizon_s
                nom_pt = _nominal_tracking_arc(pos_xy, vel_xy, vc, tau)
                tau_tr = min(tau, 0.25)
                drift = 0.5 * da * (tau_tr * (2.0 * tau - tau_tr)) + 0.5 * sat * (tau ** 2)
                q_pt = nom_pt + drift
                d_min = min(d_min, float(world.query_esdf(q_pt[None])[0]) - 0.020 * w_mag * math.sqrt(tau))
                if frac == 1.00:
                    p_end = q_pt
            mc_q15[m] = d_min
            end_xy[m] = p_end
        else:
            raise ValueError(f"Unknown method_name: {method_name}")

    return mc_q15, end_xy


def run_closed_loop_navigation(
    world: FlowWorld,
    method_name: str,
    operator_model: AeroRiskOperatorNet | None = None,
    use_conformal: bool = False,
    max_time_s: float = 12.0,
    seed: int = 101,
    geodesic_cache: np.ndarray | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    dt_ctrl = SPEC["control_dt_s"]
    n_total = round(max_time_s / dt_ctrl)
    geo_field = _compute_geodesic_goal_field(world) if geodesic_cache is None else geodesic_cache

    w0_local = world.query_wind(world.start_xy[None])[0]
    s = init_hover_states(world.start_xy[None], np.zeros((1, 2)), z0=1.5, wind_trim_xy=w0_local[None])
    dob = OnboardWindDOB(1, tau_dob=0.18, dt_ctrl=dt_ctrl)
    gust_ou = rng.standard_normal((1, 2)) * 0.4

    conformal = OnlineConformalCalibrator(target_alpha=0.15, step_lr=0.07) if use_conformal else None
    pending_preds: list[tuple[int, float]] = []
    recent_actual_esdf: list[float] = []

    traj_xy: list[np.ndarray] = []
    traj_vel: list[np.ndarray] = []
    traj_esdf: list[float] = []
    traj_wind_true: list[np.ndarray] = []
    traj_wind_dob: list[np.ndarray] = []
    traj_q_offset: list[float] = []

    v_cmd = np.zeros((1, 2), dtype=np.float64)
    w_dob_est = np.zeros(2, dtype=np.float64)
    collided = False
    reached_goal = False

    angles_rel = np.linspace(-1.85, 1.85, 9)
    speed_fracs = np.array([0.28, 0.58, 0.95])

    for k in range(n_total):
        pos_xy = s[0, :2].copy()
        vel_xy = s[0, 3:5].copy()
        d_true = float(world.query_esdf(pos_xy[None])[0])
        w_true = world.query_wind(pos_xy[None], gust_state=gust_ou)[0]

        traj_xy.append(pos_xy)
        traj_vel.append(vel_xy)
        traj_esdf.append(d_true)
        traj_wind_true.append(w_true)
        traj_wind_dob.append(w_dob_est.copy())
        traj_q_offset.append(conformal.q_offset if conformal is not None else 0.0)
        recent_actual_esdf.append(d_true)

        if d_true < R_PROT:
            collided = True
            break
        if float(np.linalg.norm(pos_xy - world.goal_xy)) < 0.55:
            reached_goal = True
            break

        if conformal is not None and pending_preds and (k - pending_preds[0][0]) >= 40:
            step0, pred0 = pending_preds.pop(0)
            actual_win_min = min(recent_actual_esdf[step0 : k + 1])
            conformal.update(actual_win_min, pred0)

        if k % 5 == 0:
            eps_g = world.dx
            gx_p = float(world.sample_field(geo_field, pos_xy + np.array([eps_g, 0.0])))
            gx_m = float(world.sample_field(geo_field, pos_xy - np.array([eps_g, 0.0])))
            gy_p = float(world.sample_field(geo_field, pos_xy + np.array([0.0, eps_g])))
            gy_m = float(world.sample_field(geo_field, pos_xy - np.array([0.0, eps_g])))
            neg_grad = np.array([-(gx_p - gx_m), -(gy_p - gy_m)], dtype=np.float64)
            if np.linalg.norm(neg_grad) > 1e-6:
                ref_ang = math.atan2(neg_grad[1], neg_grad[0])
            else:
                to_g = world.goal_xy - pos_xy
                ref_ang = math.atan2(to_g[1], to_g[0])

            dist_goal = float(np.linalg.norm(world.goal_xy - pos_xy))
            v_nom_max = min(world.ref_speed, max(0.9, 1.25 * dist_goal))

            candidates = [np.zeros(2, dtype=np.float64)]
            for sf in speed_fracs:
                spd = sf * v_nom_max
                for da in angles_rel:
                    ang = ref_ang + da
                    candidates.append(np.array([spd * math.cos(ang), spd * math.sin(ang)]))
            cand_arr = np.stack(candidates, axis=0)  # (28, 2)

            mc_q15, end_xy = _score_candidates_at_pos(
                world,
                pos_xy,
                vel_xy,
                cand_arr,
                w_dob_est,
                method_name,
                operator_model,
                conformal,
                horizon_s=0.80,
            )

            geo_dists = world.sample_field(geo_field, end_xy)
            slew_cost = 0.03 * np.sum((cand_arr - v_cmd[0:1]) ** 2, axis=1)

            safe_thresh = R_PROT + 0.09
            shortfall = np.maximum(0.0, safe_thresh - mc_q15)
            hard_pen = np.where(mc_q15 < R_PROT + 0.01, 380.0 * (R_PROT + 0.03 - mc_q15), 0.0)

            total_cost = 3.0 * geo_dists + 55.0 * (shortfall ** 2) + hard_pen + slew_cost
            best_idx = int(np.argmin(total_cost))
            v_cmd[0] = cand_arr[best_idx]
            best_pred_clear = float(mc_q15[best_idx])

            if conformal is not None:
                pending_preds.append((k, best_pred_clear + conformal.q_offset))

        s, gust_ou, w_dob_batch = step_closed_loop_control(
            s, v_cmd, dob, world, gust_ou, rng, z_ref=1.5
        )
        w_dob_est = w_dob_batch[0]

    traj_xy_arr = np.array(traj_xy)
    traj_esdf_arr = np.array(traj_esdf)
    min_clear_achieved = float(np.min(traj_esdf_arr)) if len(traj_esdf_arr) else 0.0
    final_goal_dist = float(np.linalg.norm(traj_xy_arr[-1] - world.goal_xy))
    return {
        "method": method_name,
        "success": bool(reached_goal and not collided),
        "collided": bool(collided),
        "timed_out": bool(not reached_goal and not collided),
        "flight_time_s": len(traj_xy_arr) * dt_ctrl,
        "min_esdf_m": min_clear_achieved,
        "min_margin_over_rprot_m": min_clear_achieved - R_PROT,
        "final_goal_dist_m": final_goal_dist,
        "traj_xy": traj_xy_arr,
        "traj_vel": np.array(traj_vel),
        "traj_esdf": traj_esdf_arr,
        "traj_wind_true": np.array(traj_wind_true),
        "traj_wind_dob": np.array(traj_wind_dob),
        "traj_q_offset": np.array(traj_q_offset),
    }
