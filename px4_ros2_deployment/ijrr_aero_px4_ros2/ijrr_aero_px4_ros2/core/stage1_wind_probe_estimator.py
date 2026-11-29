"""Stage 1: Anemometer-Free Proprioceptive Sparse Trajectory Wind-Probe Buffer &
Local-Spectral Auxiliary Forward Flow-Completion Operator (`ProbeFlowOperatorNet`).

Eliminates any oracle freestream wind vector `w_inf`:
  1. `TrajectoryWindProbeBuffer`: Maintains a sliding `3.5 s` (`175`-step) ring buffer of onboard
     specific-force / rotor-RPM drag-inverted wind probes `(pos_xy, w_hat_xy, sigma)` collected
     along the quadrotor's past flight trajectory.
  2. Exposure-Weighted Wake Deconvolution: Uses live LiDAR occupancy & ESDF geometry to downweight
     probes collected inside sheltered wakes/alleys and recover a wake-debiased ambient wind estimate
     `w_amb_est` purely from onboard history.
  3. `ProbeFlowOperatorNet` (`~24k` params): Masked Local-Spectral neural operator taking live
     occluded LiDAR geometry (`p_occ`, `p_unknown`, `d_obs`, `grad_obs`, `kappa_ridge`) + spatially
     splatted trajectory probes + `w_amb_est` to predict the complete ahead 2D non-uniform wind
     field `W_hat(xi)` (corner shear layers, wakes, and Venturi jets) BEFORE the drone enters them!
"""
from __future__ import annotations

import math
import numpy as np

from flow_worlds import FlowWorld, cast_lidar_visibility, compute_esdf
from risk_predictors import (
    _conv2d_3x3_backward,
    _conv2d_3x3_forward,
    _silu,
    _spectral2d_backward,
    _spectral2d_forward,
)
from stage2_ag_fno import _sigmoid, compute_medial_ridge_feature


# ---------------------------------------------------------------------------
# 1. Proprioceptive Trajectory Wind-Probe Ring Buffer & Wake-Debiased Prior
# ---------------------------------------------------------------------------

class TrajectoryWindProbeBuffer:
    """Sliding `3.5 s` onboard buffer of `(pos_xy, w_dob_xy, sigma_mps, stamp_s)` samples
    inverted from IMU specific force + 4-rotor RPM telemetry.
    """

    def __init__(self, window_s: float = 3.5, min_sample_dt: float = 0.04):
        self.window_s = window_s
        self.min_dt = min_sample_dt
        self.samples: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        self._last_t = -1e9
        self._prev_vel: np.ndarray | None = None

    def push(
        self,
        t_s: float,
        pos_xy: np.ndarray,
        vel_xy: np.ndarray,
        w_dob_xy: np.ndarray,
        ang_rate_norm: float = 0.0,
    ) -> None:
        if t_s - self._last_t < self.min_dt - 1e-9:
            return
        accel_jump = 0.0
        if self._prev_vel is not None and t_s > self._last_t:
            accel_jump = float(np.linalg.norm(vel_xy - self._prev_vel)) / max(t_s - self._last_t, 1e-3)
        self._prev_vel = vel_xy.copy()
        self._last_t = t_s

        # Higher uncertainty during aggressive pitch/roll slew or transient acceleration spikes
        sigma = 0.35 + 0.18 * min(ang_rate_norm, 6.0) + 0.08 * min(accel_jump, 10.0)
        self.samples.append((pos_xy.copy(), w_dob_xy.copy(), sigma, t_s))

        cutoff = t_s - self.window_s
        while len(self.samples) > 4 and self.samples[0][3] < cutoff:
            self.samples.pop(0)

    def estimate_ambient_wind(
        self,
        esdf_obs: np.ndarray | None = None,
        occ_obs: np.ndarray | None = None,
        x_min: float = 0.0,
        y_min: float = -5.0,
        dx: float = 0.20,
    ) -> tuple[np.ndarray, float]:
        """Recover wake-debiased ambient wind vector `(w_amb_xy, confidence)` from past `3.5 s`
        trajectory probes using LiDAR geometric exposure weighting (no `w_inf` oracle!).
        """
        if not self.samples:
            return np.zeros(2, dtype=np.float64), 0.0

        # Skip initial 0.18 s DOB filter spin-up transient if longer history exists
        t_min = self.samples[0][3]
        usable = [s for s in self.samples if (s[3] - t_min) >= 0.16] or self.samples

        pts = np.stack([s[0] for s in usable], axis=0)
        ws = np.stack([s[1] for s in usable], axis=0)
        sigs = np.array([s[2] for s in usable], dtype=np.float64)
        w_mags = np.linalg.norm(ws, axis=-1)

        inv_var = 1.0 / np.maximum(sigs * sigs, 0.09)

        # Geometric exposure weighting: probes collected inside narrow sheltered alleys (`esdf < 1.0 m`)
        # or immediately behind obstacles have attenuated wind; open probes (`esdf >= 1.2 m`) reflect ambient flow!
        exp_w = np.ones(len(usable), dtype=np.float64)
        if esdf_obs is not None:
            ny, nx = esdf_obs.shape
            ix = np.clip(np.floor((pts[:, 0] - x_min) / dx).astype(np.int64), 0, nx - 1)
            iy = np.clip(np.floor((pts[:, 1] - y_min) / dx).astype(np.int64), 0, ny - 1)
            d_loc = esdf_obs[iy, ix]
            exp_w = np.clip((d_loc - 0.55) / 1.15, 0.12, 1.25)

        # Robust upper-envelope emphasis: even if 75% of the last 3.5 s was spent inside a calm
        # sheltered alley (`|w| ~ 0.3 m/s`), the top 15% exposed probes preserve ambient wind!
        q90_mag = float(np.quantile(w_mags, 0.88)) if len(w_mags) >= 4 else float(np.max(w_mags))
        wake_supp = np.where(w_mags >= 0.70 * max(q90_mag, 0.5), 1.0, 0.04)

        weights = inv_var * exp_w * wake_supp
        w_sum = float(np.sum(weights))
        if w_sum < 1e-8:
            return np.mean(ws, axis=0), 0.2
        w_amb = np.sum(weights[:, None] * ws, axis=0) / w_sum
        conf = float(np.clip(1.0 - math.exp(-0.25 * len(usable)), 0.1, 1.0))
        return w_amb, conf

    def splat_to_grid(
        self, xs: np.ndarray, ys: np.ndarray, kernel_sigma_m: float = 1.15
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nadaraya-Watson Gaussian splatting of sparse trajectory wind probes onto `(ny, nx)` grid:
        returns `(probe_wx, probe_wy, probe_mask_conf)`.
        """
        ny, nx = len(ys), len(xs)
        if not self.samples:
            z = np.zeros((ny, nx), dtype=np.float64)
            return z, z.copy(), z.copy()

        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        num_x = np.zeros((ny, nx), dtype=np.float64)
        num_y = np.zeros((ny, nx), dtype=np.float64)
        den = np.zeros((ny, nx), dtype=np.float64)
        inv_2s2 = 1.0 / (2.0 * kernel_sigma_m * kernel_sigma_m)

        # Subsample at most 28 representative trajectory probes for fast O(1) splatting
        step = max(1, len(self.samples) // 28)
        for p_xy, w_xy, sig, _ in self.samples[::step]:
            d2 = (xx - p_xy[0]) ** 2 + (yy - p_xy[1]) ** 2
            k_w = np.exp(-np.clip(d2 * inv_2s2, 0.0, 25.0)) / max(sig * sig, 0.12)
            num_x += k_w * w_xy[0]
            num_y += k_w * w_xy[1]
            den += k_w

        wx_map = np.where(den > 1e-4, num_x / np.maximum(den, 1e-8), 0.0)
        wy_map = np.where(den > 1e-4, num_y / np.maximum(den, 1e-8), 0.0)
        conf_map = 1.0 - np.exp(-0.65 * den)
        return wx_map, wy_map, conf_map


def simulate_3s_approach_probes(
    world: FlowWorld,
    entry_xy: np.ndarray,
    exposed_waypoints: np.ndarray,
    rng: np.random.Generator,
    duration_s: float = 3.0,
    dt_probe: float = 0.05,
) -> TrajectoryWindProbeBuffer:
    """Simulate a realistic `3.0 s` pre-corner approach / canopy segment (exposed takeoff or
    semi-sheltered gap transit -> sheltered corridor entry) with realistic DOB lag (`tau=0.18s`)
    and IMU/motor drag-inversion noise (`sigma ~ 0.45 m/s`).
    """
    buf = TrajectoryWindProbeBuffer(window_s=3.5, min_sample_dt=dt_probe)
    n_steps = round(duration_s / dt_probe)
    # Piecewise linear interpolation along waypoints ending at `entry_xy`
    wps = np.vstack([exposed_waypoints, entry_xy[None, :]])
    seg_lens = np.linalg.norm(np.diff(wps, axis=0), axis=-1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = max(float(cum_s[-1]), 1e-6)

    w_dob = np.zeros(2, dtype=np.float64)
    alpha_dob = 1.0 - math.exp(-dt_probe / 0.18)
    gust = rng.normal(0.0, 0.35, size=2)

    for i in range(n_steps):
        t_s = i * dt_probe
        frac = (i / max(n_steps - 1, 1)) * total_len
        idx = min(int(np.searchsorted(cum_s, frac, side="right")) - 1, len(wps) - 2)
        idx = max(0, idx)
        ds = max(cum_s[idx + 1] - cum_s[idx], 1e-6)
        u = (frac - cum_s[idx]) / ds
        pos = (1.0 - u) * wps[idx] + u * wps[idx + 1]
        vel = (wps[idx + 1] - wps[idx]) / max(ds / (total_len / duration_s), 1e-3)

        gust = 0.88 * gust + math.sqrt(1.0 - 0.88 ** 2) * rng.normal(0.0, 0.45, size=2)
        w_true = world.query_wind(pos[None], gust_state=gust[None])[0]
        # Realistic noisy IMU + RPM aerodynamic residual inversion + 0.18s DOB filter lag
        w_meas = w_true + rng.normal(0.0, 0.42, size=2)
        w_dob = (1.0 - alpha_dob) * w_dob + alpha_dob * w_meas
        buf.push(t_s, pos, vel, w_dob, ang_rate_norm=float( abs(rng.normal(0.25, 0.15)) ))

    return buf


# ---------------------------------------------------------------------------
# 2. Auxiliary Forward Flow-Completion Operator (`ProbeFlowOperatorNet`, Gate 1)
# ---------------------------------------------------------------------------

def build_probe_flow_inputs(
    world: FlowWorld,
    sensor_xy: np.ndarray,
    probe_buf: TrajectoryWindProbeBuffer,
    use_lidar_raycast: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 9-channel spatial input `(1, 9, ny, nx)` + 4D ambient probe condition `(1, 4)`
    using ONLY live occluded LiDAR scan + past `3 s` trajectory wind probes (ZERO `w_inf`!).
    """
    if use_lidar_raycast:
        scan = cast_lidar_visibility(world, sensor_xy, n_rays=360, max_range=11.5)
        occ_obs = scan["p_occ"] > 0.5
        p_occ = scan["p_occ"]
        p_unk = scan["p_unknown"]
        d_obs, grad_obs = (
            compute_esdf(occ_obs, world.dx)
            if np.any(occ_obs)
            else (np.full(world.shape, 4.0), np.zeros((*world.shape, 2)))
        )
    else:
        occ_obs = world.occ
        p_occ = occ_obs.astype(np.float64)
        p_unk = np.zeros_like(p_occ)
        d_obs = world.esdf
        grad_obs = world.grad_esdf

    kappa = compute_medial_ridge_feature(d_obs, occ_obs, world.dx)
    w_amb, conf_amb = probe_buf.estimate_ambient_wind(
        esdf_obs=d_obs, occ_obs=occ_obs, x_min=world.x_min, y_min=world.y_min, dx=world.dx
    )
    p_wx, p_wy, p_conf = probe_buf.splat_to_grid(world.xs, world.ys)

    # SE(2) wind-incidence channel `-w_amb · grad_obs` highlights windward stagnation vs leeward wake!
    w_norm = max(float(np.linalg.norm(w_amb)), 1e-6)
    inc_w = -(w_amb[0] * grad_obs[..., 0] + w_amb[1] * grad_obs[..., 1]) / 8.0

    field_x = np.stack(
        [
            p_occ,
            p_unk,
            np.clip(d_obs, -0.5, 4.0) / 4.0,
            grad_obs[..., 0],
            grad_obs[..., 1],
            kappa,
            p_wx / 8.0,
            p_wy / 8.0,
            inc_w,
        ],
        axis=0,
    )[None]
    cond = np.array(
        [[w_amb[0] / 8.0, w_amb[1] / 8.0, w_norm / 8.0, conf_amb]], dtype=np.float64
    )
    free_mask = (~occ_obs).astype(np.float64)[None]
    return field_x, cond, free_mask, w_amb


class ProbeFlowOperatorNet:
    """Compact Masked Local-Spectral Neural Operator (`~24k` params) predicting ahead 2D wind
    vectors `W_hat(xi) = (Wx, Wy)` (m/s) from occluded LiDAR geometry + trajectory wind probes.

    Parameterizes `W_hat(xi) = m_free(xi) * (w_amb + Delta_W_theta(xi))`, learning non-local
    obstacle wake sheltering, corner shear layers, and Venturi throat acceleration!
    """

    def __init__(self, width: int = 22, w_sp: int = 6, m1: int = 4, m2: int = 4, seed: int = 101):
        rng = np.random.default_rng(seed)
        in_ch = 9
        cond_dim = 4
        self.width = width
        self.w_sp = w_sp
        self.m1 = m1
        self.m2 = m2

        self.params: dict[str, np.ndarray] = {
            "lift_w": rng.normal(0.0, math.sqrt(2.0 / in_ch), (width, in_ch)),
            "lift_b": np.zeros(width, dtype=np.float64),
        }
        for idx in (1, 2):
            self.params[f"w1x1_{idx}"] = rng.normal(0.0, math.sqrt(1.0 / width), (width, width))
            self.params[f"conv_{idx}"] = rng.normal(0.0, math.sqrt(1.0 / (9.0 * width)), (width, width, 3, 3))
            self.params[f"sp_down_{idx}"] = rng.normal(0.0, math.sqrt(1.0 / width), (w_sp, width))
            scale_sp = 1.0 / math.sqrt(4.0 * w_sp * m1 * m2)
            self.params[f"sp_wr_{idx}"] = rng.normal(0.0, scale_sp, (4, w_sp, w_sp, m1, m2))
            self.params[f"sp_wi_{idx}"] = rng.normal(0.0, scale_sp, (4, w_sp, w_sp, m1, m2))
            self.params[f"sp_up_{idx}"] = rng.normal(0.0, math.sqrt(1.0 / w_sp), (width, w_sp))
            self.params[f"film_w_{idx}"] = rng.normal(0.0, 0.08, (2 * width, cond_dim))
            self.params[f"film_b_{idx}"] = np.zeros(2 * width, dtype=np.float64)
            self.params[f"b_{idx}"] = np.zeros(width, dtype=np.float64)

        self.params["head_w1"] = rng.normal(0.0, math.sqrt(2.0 / width), (width, width))
        self.params["head_b1"] = np.zeros(width, dtype=np.float64)
        self.params["head_w2"] = rng.normal(0.0, 0.04, (2, width))
        self.params["head_b2"] = np.zeros(2, dtype=np.float64)

        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def num_parameters(self) -> int:
        return sum(int(v.size) for v in self.params.values())

    def forward(
        self, field_x: np.ndarray, cond_c: np.ndarray, free_mask: np.ndarray
    ) -> tuple[np.ndarray, dict]:
        p = self.params
        m_free = free_mask[:, None]  # (B, 1, H, W)
        w_amb_mps = cond_c[:, :2, None, None] * 8.0  # (B, 2, 1, 1)

        h0 = np.einsum("oi,bihw->bohw", p["lift_w"], field_x) + p["lift_b"][None, :, None, None]
        h, h0_ds = _silu(h0)
        cache: dict = {"field_x": field_x, "cond_c": cond_c, "m_free": m_free, "h0_ds": h0_ds}

        for idx in (1, 2):
            cache[f"h_in_{idx}"] = h
            y_lin = np.einsum("oi,bihw->bohw", p[f"w1x1_{idx}"], h)
            y_conv = _conv2d_3x3_forward(h, p[f"conv_{idx}"])

            h_masked = h * m_free
            u_sp = np.einsum("si,bihw->bshw", p[f"sp_down_{idx}"], h_masked)
            z_sp, sp_c = _spectral2d_forward(u_sp, p[f"sp_wr_{idx}"], p[f"sp_wi_{idx}"])
            y_sp = np.einsum("os,bshw->bohw", p[f"sp_up_{idx}"], z_sp) * m_free
            cache[f"h_masked_{idx}"] = h_masked
            cache[f"u_sp_{idx}"] = u_sp
            cache[f"z_sp_{idx}"] = z_sp
            cache[f"sp_c_{idx}"] = sp_c

            y_sum = y_lin + y_conv + y_sp + p[f"b_{idx}"][None, :, None, None]
            film = np.einsum("oi,bi->bo", p[f"film_w_{idx}"], cond_c) + p[f"film_b_{idx}"][None, :]
            gam = 1.0 + film[:, : self.width, None, None]
            bet = film[:, self.width :, None, None]
            pre = gam * y_sum + bet
            act, ds = _silu(pre)
            h = h + act
            cache[f"y_sum_{idx}"] = y_sum
            cache[f"gam_{idx}"] = gam
            cache[f"ds_{idx}"] = ds

        cache["h_end"] = h
        q1_pre = np.einsum("oi,bihw->bohw", p["head_w1"], h) + p["head_b1"][None, :, None, None]
        q1, q1_ds = _silu(q1_pre)
        delta_w = np.einsum("oi,bihw->bohw", p["head_w2"], q1) + p["head_b2"][None, :, None, None]
        # Residual flow around wake-debiased ambient wind (up to +-14 m/s for strong Venturi jets!)
        w_pred = m_free * (w_amb_mps + 14.0 * np.tanh(delta_w / 14.0))
        cache["q1"] = q1
        cache["q1_ds"] = q1_ds
        cache["delta_w"] = delta_w
        return w_pred, cache

    def loss_and_grads(
        self,
        field_x: np.ndarray,
        cond_c: np.ndarray,
        free_mask: np.ndarray,
        target_wind_mps: np.ndarray,
        focus_weights: np.ndarray | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Weighted Smooth-L1 vector loss + exact analytical backward pass."""
        p = self.params
        w_pred, c = self.forward(field_x, cond_c, free_mask)
        m_free = c["m_free"]  # (B, 1, H, W)
        wt = m_free if focus_weights is None else m_free * focus_weights[:, None]
        denom = max(float(np.sum(wt)) * 2.0, 1.0)

        diff = (w_pred - target_wind_mps) * wt
        beta_h = 0.5
        abs_d = np.abs(diff)
        loss_elem = np.where(abs_d < beta_h, 0.5 * (diff * diff) / beta_h, abs_d - 0.5 * beta_h)
        loss = float(np.sum(loss_elem)) / denom

        d_wpred = np.where(abs_d < beta_h, diff / beta_h, np.sign(diff)) * wt / denom
        sech2 = 1.0 - np.tanh(c["delta_w"] / 14.0) ** 2
        d_deltaw = d_wpred * m_free * sech2

        grads: dict[str, np.ndarray] = {}
        grads["head_w2"] = np.einsum("bohw,bihw->oi", d_deltaw, c["q1"])
        grads["head_b2"] = np.sum(d_deltaw, axis=(0, 2, 3))
        dq1 = np.einsum("oi,bohw->bihw", p["head_w2"], d_deltaw)
        dq1_pre = dq1 * c["q1_ds"]
        grads["head_w1"] = np.einsum("bohw,bihw->oi", dq1_pre, c["h_end"])
        grads["head_b1"] = np.sum(dq1_pre, axis=(0, 2, 3))
        dh = np.einsum("oi,bohw->bihw", p["head_w1"], dq1_pre)

        for idx in (2, 1):
            dpre = dh * c[f"ds_{idx}"]
            d_gam = np.sum(dpre * c[f"y_sum_{idx}"], axis=(2, 3))
            d_bet = np.sum(dpre, axis=(2, 3))
            d_film = np.concatenate([d_gam, d_bet], axis=1)
            grads[f"film_w_{idx}"] = np.einsum("bo,bi->oi", d_film, cond_c)
            grads[f"film_b_{idx}"] = np.sum(d_film, axis=0)

            dy_sum = dpre * c[f"gam_{idx}"]
            grads[f"b_{idx}"] = np.sum(dy_sum, axis=(0, 2, 3))
            h_in = c[f"h_in_{idx}"]
            grads[f"w1x1_{idx}"] = np.einsum("bohw,bihw->oi", dy_sum, h_in)
            dh_lin = np.einsum("oi,bohw->bihw", p[f"w1x1_{idx}"], dy_sum)
            dh_conv, grads[f"conv_{idx}"] = _conv2d_3x3_backward(dy_sum, h_in, p[f"conv_{idx}"])

            dy_sp = dy_sum * m_free
            grads[f"sp_up_{idx}"] = np.einsum("bohw,bshw->os", dy_sp, c[f"z_sp_{idx}"])
            dz_sp = np.einsum("os,bohw->bshw", p[f"sp_up_{idx}"], dy_sp)
            du_sp, grads[f"sp_wr_{idx}"], grads[f"sp_wi_{idx}"] = _spectral2d_backward(
                dz_sp, c[f"sp_c_{idx}"], p[f"sp_wr_{idx}"], p[f"sp_wi_{idx}"]
            )
            grads[f"sp_down_{idx}"] = np.einsum("bshw,bihw->si", du_sp, c[f"h_masked_{idx}"])
            dh_sp = np.einsum("si,bshw->bihw", p[f"sp_down_{idx}"], du_sp) * m_free

            dh = dh + dh_lin + dh_conv + dh_sp

        dh0 = dh * c["h0_ds"]
        grads["lift_w"] = np.einsum("bohw,bihw->oi", dh0, field_x)
        grads["lift_b"] = np.sum(dh0, axis=(0, 2, 3))
        return loss, grads

    def adam_step(
        self, grads: dict[str, np.ndarray], lr: float = 2.2e-3, weight_decay: float = 1e-5
    ) -> None:
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        clip = min(1.0, 4.0 / max(gnorm, 1e-12))
        c1 = 1.0 - (b1 ** self._step)
        c2 = 1.0 - (b2 ** self._step)
        for k, p_arr in self.params.items():
            g = grads[k] * clip + weight_decay * p_arr
            self._adam_m[k] = b1 * self._adam_m[k] + (1.0 - b1) * g
            self._adam_v[k] = b2 * self._adam_v[k] + (1.0 - b2) * (g * g)
            m_hat = self._adam_m[k] / c1
            v_hat = self._adam_v[k] / c2
            p_arr -= lr * m_hat / (np.sqrt(v_hat) + eps)
