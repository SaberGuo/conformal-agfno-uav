"""Unit tests verifying ESDF geometry, LBM spatial flow physics (wind shadow,
corner shear, Venturi jet), 17D rigid-body + SO(3) + DOB transient mechanics,
and exact analytical gradients + resolution invariance of the Local-Spectral operator.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import (
    build_trap1_corner_shear,
    build_trap2_venturi_gate,
    cast_lidar_visibility,
    compute_esdf,
)
from quadrotor_plant import (
    OnboardWindDOB,
    init_hover_states,
    step_closed_loop_control,
)
from risk_predictors import (
    AeroRiskOperatorNet,
    OnlineConformalCalibrator,
    _spectral2d_forward,
)


def test_esdf_accuracy_and_lidar_occlusion():
    w1 = build_trap1_corner_shear(flow_mode="calm", dx=0.10)
    assert w1.esdf.shape == w1.occ.shape
    # Inside upper building wall (x=3.0, y=1.50) must be negative; alley center must be positive
    val_wall = float(w1.query_esdf(np.array([[3.0, 1.50]]))[0])
    val_open = float(w1.query_esdf(np.array([[8.5, 2.50]]))[0])
    assert val_wall < -0.20
    assert val_open > 1.20

    # LiDAR from sheltered alley start (1.6, -0.20) cannot see behind the upper building (x=3.0, y=2.5)
    scan = cast_lidar_visibility(w1, np.array([1.6, -0.20]), n_rays=360, max_range=10.0)
    occluded_val = float(w1.sample_field(scan["p_unknown"], np.array([[3.0, 2.5]]))[0])
    visible_val = float(w1.sample_field(scan["p_unknown"], np.array([[3.5, -0.20]]))[0])
    assert occluded_val > 0.9, f"Expected occluded zone behind wall, got {occluded_val}"
    assert visible_val < 0.1, f"Expected visible ray in front of sensor, got {visible_val}"


def test_lbm_trap1_shadow_and_trap2_venturi_physics():
    # Trap 1: Sheltered urban alley y in [-0.95, 0.80], x in [0.4, 5.8] blocking -7.6 m/s street crosswind
    w1 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.15, lbm_steps=1400)
    spd_shadow = float(np.linalg.norm(w1.query_wind(np.array([[3.2, -0.1]]))[0]))
    spd_exposed = float(np.linalg.norm(w1.query_wind(np.array([[8.0, 0.2]]))[0]))
    turb_corner = float(w1.sample_field(w1.wind_turb, np.array([[5.95, 0.65]]))[0])
    turb_freestream = float(w1.sample_field(w1.wind_turb, np.array([[10.5, 3.0]]))[0])
    assert spd_shadow < 0.35 * spd_exposed, f"Expected true sheltered alley shadow: shadow={spd_shadow}, exposed={spd_exposed}"
    assert turb_corner > 1.25 * turb_freestream, f"Expected shear turbulence spike at alley corner: {turb_corner} vs {turb_freestream}"

    # Trap 2: Tailwind [6.8, 0.0] through narrow 1.50 m gate between two wide walls at x in [6.6, 7.4]
    w2 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, 0.0), dx=0.15, lbm_steps=1400)
    spd_upstream = float(np.linalg.norm(w2.query_wind(np.array([[2.5, 0.0]]))[0]))
    spd_throat = float(np.linalg.norm(w2.query_wind(np.array([[7.0, 0.0]]))[0]))
    spd_lee_wall = float(np.linalg.norm(w2.query_wind(np.array([[8.2, 2.8]]))[0]))
    assert spd_throat > spd_lee_wall * 2.5, (spd_throat, spd_lee_wall)
    assert spd_throat > 1.03 * spd_upstream, f"Expected Venturi jet acceleration in narrow gate: throat={spd_throat} vs upstream={spd_upstream}"


def test_17d_plant_shear_step_vs_steady_trim_excursion():
    """Verify core physical mechanism: stepping from calm shadow (0 roll trim, 0 DOB)
    into strong crosswind causes >2x larger lateral drift than flying already trimmed in steady wind!
    """
    w_unif = build_trap1_corner_shear(flow_mode="uniform", w_inf=(0.0, -7.8), dx=0.20)
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)

    # Use open exposed street zone x >= 6.5 (no walls!)
    p0 = np.array([[6.8, 2.5]])
    v0 = np.array([[2.2, 0.0]])

    # Case A: Untrimmed entry (simulating sudden exit from calm wind shadow)
    s_untrim = init_hover_states(p0, v0, z0=1.5, wind_trim_xy=None)
    dob_untrim = OnboardWindDOB(1, tau_dob=0.18)
    gust_zero = np.zeros((1, 2))

    # Case B: Already trimmed in steady crosswind
    s_trim = init_hover_states(p0, v0, z0=1.5, wind_trim_xy=np.array([[0.0, -7.8]]))
    dob_trim = OnboardWindDOB(1, tau_dob=0.18)
    w_unif.wind_turb[:] = 0.0
    for _ in range(50):
        s_trim, _, _ = step_closed_loop_control(s_trim, v0, dob_trim, w_unif, gust_zero, rng2)
    y_start_trim = float(s_trim[0, 1])

    for _ in range(25):  # 0.50 s exposure
        s_untrim, _, _ = step_closed_loop_control(s_untrim, v0, dob_untrim, w_unif, gust_zero, rng1)
        s_trim, _, _ = step_closed_loop_control(s_trim, v0, dob_trim, w_unif, gust_zero, rng2)

    drift_untrim = abs(float(s_untrim[0, 1]) - 2.5)
    drift_trim = abs(float(s_trim[0, 1]) - y_start_trim)
    assert drift_untrim > 3.0 * drift_trim and drift_untrim > 0.33, (drift_untrim, drift_trim)


def test_operator_exact_analytical_gradients_and_resolution_invariance():
    rng = np.random.default_rng(123)
    B, C_in, H, W = 2, 5, 16, 20
    field_x = rng.normal(0.0, 0.6, (B, C_in, H, W))
    cond_c = rng.normal(0.0, 0.8, (B, 8))
    esdf_raw = rng.uniform(0.1, 3.0, (B, H, W))
    target_mean = esdf_raw - rng.uniform(0.0, 0.6, (B, H, W))
    target_q15 = target_mean - rng.uniform(0.05, 0.35, (B, H, W))
    target_dxy = rng.normal(0.0, 1.2, (B, 2, H, W))
    valid_mask = (rng.uniform(0.0, 1.0, (B, H, W)) > 0.15).astype(np.float64)

    for arch in ("local_fno", "pure_cnn"):
        net = AeroRiskOperatorNet(arch=arch, width=6, modes_y=4, modes_x=5, cnn_width=10, seed=99)
        loss0, grads = net.loss_and_grads(
            field_x, cond_c, esdf_raw, target_mean, target_q15, valid_mask, target_dxy=target_dxy
        )
        assert np.isfinite(loss0)
        eps = 1e-6
        for name, param in net.params.items():
            flat_p = param.reshape(-1)
            flat_g = grads[name].reshape(-1)
            idxs = rng.choice(len(flat_p), size=min(6, len(flat_p)), replace=False)
            for idx in idxs:
                orig = flat_p[idx]
                flat_p[idx] = orig + eps
                lp, _ = net.loss_and_grads(
                    field_x, cond_c, esdf_raw, target_mean, target_q15, valid_mask, target_dxy=target_dxy
                )
                flat_p[idx] = orig - eps
                lm, _ = net.loss_and_grads(
                    field_x, cond_c, esdf_raw, target_mean, target_q15, valid_mask, target_dxy=target_dxy
                )
                flat_p[idx] = orig
                fd = (lp - lm) / (2.0 * eps)
                err = abs(flat_g[idx] - fd)
                assert err < 5e-6, f"{arch} param {name}[{idx}] grad mismatch: analytic={flat_g[idx]} vs fd={fd}"

    # Verify unitary spectral 2D layer zero-shot resolution invariance on bandlimited signal
    w_re = rng.normal(0.0, 0.5, (4, 2, 1, 4, 4))
    w_im = rng.normal(0.0, 0.5, (4, 2, 1, 4, 4))

    def eval_on_grid(ny: int, nx: int) -> np.ndarray:
        ys = np.linspace(0.0, 1.0, ny, endpoint=False)
        xs = np.linspace(0.0, 1.0, nx, endpoint=False)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sig = (np.cos(2 * np.pi * xx + 0.3) * np.sin(2 * np.pi * 2 * yy))[None, None]
        out, _ = _spectral2d_forward(sig, w_re, w_im)
        return out

    y_coarse = eval_on_grid(24, 32)
    y_fine = eval_on_grid(48, 64)[:, :, ::2, ::2]
    max_diff = float(np.max(np.abs(y_coarse - y_fine)))
    assert max_diff < 1e-12, f"Expected exact spectral resolution invariance, got {max_diff}"


def test_online_conformal_calibrator():
    cal = OnlineConformalCalibrator(target_alpha=0.15, step_lr=0.05, init_offset=0.0)
    rng = np.random.default_rng(5)
    # Simulate an over-optimistic predictor whose raw q15 is systematically +0.30 m too high
    misses = []
    for _ in range(300):
        true_d = float(rng.normal(1.0, 0.12))
        raw_pred_q15 = 1.15  # uncalibrated miss rate would be >85%!
        misses.append(1 if true_d < cal.calibrate_clearance(raw_pred_q15) else 0)
        cal.update(true_d, raw_pred_q15)
    emp_alpha = float(np.mean(misses[60:]))
    assert abs(emp_alpha - 0.15) < 0.04, f"Conformal failed to track alpha=0.15: got {emp_alpha}"
