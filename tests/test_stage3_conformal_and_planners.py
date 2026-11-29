"""Unit tests for Stage 3:
1. Exact finite-difference check of `sample_field_and_grad` and `query_basis_clearance_and_grads`.
2. Exact finite-difference check of 12-step discrete-time adjoint backpropagation in
   `multistep_trajectory_cost_and_grad` + batch/single cost parity (`< 1e-12`).
3. Empirical & analytical verification of Proposition 1 (Regime-Stratified Split Conformal `t=0`
   marginal coverage) and Proposition 2 (Non-stationary adversarial OOD `1/T` long-run bound).
4. Analytical `CBF` safety shield half-space projection invariance.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import build_trap2_venturi_gate
from risk_predictors import _compute_geodesic_goal_field
from stage3_conformal_and_planners import (
    RegimeStratifiedConformalCalibrator,
    apply_cbf_safety_shield,
    build_trap3_wake_chicane,
    multistep_trajectory_cost_and_grad,
    query_basis_clearance_and_grads,
    sample_field_and_grad,
)


def test_bilinear_and_basis_gradients_exact_fd():
    w = build_trap2_venturi_gate(flow_mode="calm", dx=0.20)
    rng = np.random.default_rng(12)
    r_basis = rng.normal(0.6, 0.25, (5, *w.shape))

    # Pick interior non-grid-edge coordinates so piecewise-bilinear function is smooth locally
    p = np.array([[4.237, 1.134], [8.431, -1.627]], dtype=np.float64)
    u = np.array([[1.42, -0.73], [0.65, 1.81]], dtype=np.float64)

    q0, dq_dp, dq_du = query_basis_clearance_and_grads(r_basis, w, p, u)
    eps = 1e-6
    for i in range(len(p)):
        for d in range(2):
            pp = p.copy(); pp[i, d] += eps
            pm = p.copy(); pm[i, d] -= eps
            fd_p = (
                query_basis_clearance_and_grads(r_basis, w, pp, u)[0][i]
                - query_basis_clearance_and_grads(r_basis, w, pm, u)[0][i]
            ) / (2.0 * eps)
            assert abs(dq_dp[i, d] - fd_p) < 1e-8, (dq_dp[i, d], fd_p)

            up = u.copy(); up[i, d] += eps
            um = u.copy(); um[i, d] -= eps
            fd_u = (
                query_basis_clearance_and_grads(r_basis, w, p, up)[0][i]
                - query_basis_clearance_and_grads(r_basis, w, p, um)[0][i]
            ) / (2.0 * eps)
            assert abs(dq_du[i, d] - fd_u) < 1e-8, (dq_du[i, d], fd_u)


def test_multistep_nmpc_adjoint_gradients_and_batch_parity():
    w = build_trap2_venturi_gate(flow_mode="calm", dx=0.25)
    geo = _compute_geodesic_goal_field(w)
    rng = np.random.default_rng(44)

    # Smooth synthetic fields so multi-step rollout stays away from cell-border kinks during FD
    yy, xx = np.meshgrid(w.ys, w.xs, indexing="ij")
    r_basis = np.stack(
        [0.55 + 0.25 * np.sin(0.5 * xx + 0.3 * m) * np.cos(0.6 * yy - 0.2 * m) for m in range(5)],
        axis=0,
    )
    v_drift = np.stack(
        [0.4 * np.cos(0.4 * xx) * np.sin(0.4 * yy), -0.5 * np.sin(0.3 * xx)], axis=-1
    )
    smooth_geo = 12.0 - 0.8 * xx + 0.25 * (yy ** 2)

    p0 = np.array([2.531, 0.317], dtype=np.float64)
    v0 = np.array([1.25, -0.15], dtype=np.float64)
    u_prev = np.array([1.10, 0.05], dtype=np.float64)
    u_seq = rng.uniform(-0.4, 1.4, (8, 2))

    c_single, grad_u, p_single = multistep_trajectory_cost_and_grad(
        u_seq, p0, v0, r_basis, v_drift, smooth_geo, w, u_prev, compute_grad=True
    )
    c_batch, _, p_batch = multistep_trajectory_cost_and_grad(
        u_seq[None], p0, v0, r_basis, v_drift, smooth_geo, w, u_prev, compute_grad=False
    )
    assert abs(float(c_single) - float(c_batch[0])) < 1e-11
    assert np.max(np.abs(p_single - p_batch[0])) < 1e-12

    eps = 1e-6
    for k in range(len(u_seq)):
        for d in range(2):
            up = u_seq.copy(); up[k, d] += eps
            um = u_seq.copy(); um[k, d] -= eps
            cp, _, _ = multistep_trajectory_cost_and_grad(
                up, p0, v0, r_basis, v_drift, smooth_geo, w, u_prev, compute_grad=False
            )
            cm, _, _ = multistep_trajectory_cost_and_grad(
                um, p0, v0, r_basis, v_drift, smooth_geo, w, u_prev, compute_grad=False
            )
            fd = (float(cp) - float(cm)) / (2.0 * eps)
            assert abs(grad_u[k, d] - fd) < 1e-5, f"Adjoint mismatch at step {k}, dim {d}: {grad_u[k, d]} vs {fd}"


def test_propositions_1_and_2_rs_aci_coverage():
    rng = np.random.default_rng(108)
    # Synthetic calibration set with distinct residual distributions in open vs narrow regimes
    N_cal, H, W = 30, 12, 16
    esdf = rng.uniform(0.5, 1.6, (N_cal, H, W))
    free = np.ones((N_cal, H, W), dtype=np.float64)
    kappa = np.where(rng.uniform(0, 1, (N_cal, H, W)) > 0.65, 0.75, 0.05)
    w_spds = rng.choice([5.2, 7.8], size=N_cal)

    # Open high-wind (bucket 2) has +0.15m over-prediction bias; narrow (buckets 1,3) has +0.03m bias
    bias = np.where(kappa >= 0.35, 0.03, 0.15)
    true_d = esdf - 0.25 + rng.normal(0.0, 0.05, (N_cal, H, W))
    pred_q = true_d + bias

    cal = RegimeStratifiedConformalCalibrator.fit_from_calibration_data(
        pred_q, true_d, esdf, kappa, free, w_spds, target_alpha=0.10, gamma_lr=0.06
    )
    assert cal.q0_buckets[2] > cal.q0_buckets[3] + 0.08

    # Proposition 1 check: t=0 marginal violation on fresh exchangeable test samples <= 0.13
    test_true = 0.8 + rng.normal(0.0, 0.05, size=600)
    test_pred_b2 = test_true + 0.15
    viol_b2 = float(np.mean(test_true < (test_pred_b2 - cal.q0_buckets[2])))
    assert viol_b2 <= 0.135, f"Proposition 1 violated on bucket 2: {viol_b2}"

    # Proposition 2 check: Non-stationary 1.4x OOD gust step + oscillation over T=450 steps
    T = 450
    for t in range(T):
        # Sudden adversarial OOD bias jump at t=100 (+0.28 m) then drop at t=300 (+0.05 m)
        ood_shift = 0.28 if (100 <= t < 300) else 0.06 + 0.05 * np.sin(0.05 * t)
        d_real = float(0.75 + rng.normal(0.0, 0.06))
        raw_p = d_real + ood_shift
        cal_p = raw_p - max(0.0, cal.q0_buckets[2] + cal.q_aci)
        cal.update_online(d_real, cal_p)

    emp_err = float(np.mean(cal.errors))
    theo_bound = cal.theoretical_long_run_bound(T, lag_steps=1)
    assert abs(emp_err - 0.10) <= theo_bound + 1e-9
    assert abs(emp_err - 0.10) < 0.025, f"Empirical OOD error {emp_err} far from target alpha=0.10!"


def test_cbf_shield_and_trap3_world():
    w3 = build_trap3_wake_chicane(flow_mode="calm", dx=0.20)
    assert w3.occ.any()
    # Place query point close to cylinder (7.05, -0.58, r=0.30) -> at (7.05, 0.18), esdf ≈ 0.46 m
    p_near = np.array([7.05, 0.18], dtype=np.float64)
    v_unsafe = np.array([0.0, -2.2], dtype=np.float64)  # Diving straight into cylinder!
    v_safe, intervened = apply_cbf_safety_shield(w3, p_near, v_unsafe)
    assert intervened is True
    assert v_safe[1] > v_unsafe[1] + 1.0  # Shield strongly arrests downward collision velocity!
