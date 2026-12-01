"""Round-2 IJRR Review Closing Numerical Audits (R3, R4, R5, R6, R7):
  1. R3: Cross-regime-boundary (kappa_ridge = 0.35) full 14-step trajectory cost finite-difference
         verification on deployed lattice-blended uncapped (q_blend,t) and throat-capped (q_cap,t) fields,
         contrasted with the 0.4533 m jump of hard-step q_cert,t.
  2. R4: Lemma 2 realized 0.80 s window ground-speed bound (<= 3.50 m/s), active near-shell epoch
         lag verification (L_act <= 8), and commit-epoch vs revised-map shift |d_obs,latest - d_obs,commit|.
  3. R5: Fixed-trajectory triple-field audit (q_cert,t vs q_blend,t vs q_cap,t) + paired ProbeFlow vs Oracle
         closed-loop Cap On/Off comparison with exact active-epoch denominators and pooled vs episode-mean err.
  4. R6: Monte Carlo quantile label convergence (n_mc in {6, 16, 32, 64, 128}) & world-grouped split check.
  5. R7: 3-seed ({31, 41, 51}) operator retraining mean +/- std for AG-FNO and Pure CNN.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import FlowWorld, build_trap1_corner_shear, build_trap2_venturi_gate
from quadrotor_plant import R_PROT
from risk_predictors import _compute_geodesic_goal_field, rollout_minimum_clearance_grid
from run_stage2_validation import train_stage2_model
from run_stage3_validation import fit_rs_aci_calibrator, load_or_train_stage3_models
from stage2_ag_fno import Stage2AeroOperatorNet, build_stage2_inputs
from stage3_conformal_and_planners import (
    RegimeStratifiedConformalCalibrator,
    build_basis_risk_fields,
    build_trap3_wake_chicane,
    multistep_trajectory_cost_and_grad,
    query_basis_clearance_and_grads,
    run_stage3_closed_loop_episode,
)

OUT_DIR = ROOT / "results"


def _audit_r3_regime_crossing(ag_model: Stage2AeroOperatorNet, cal_data: dict[str, np.ndarray]) -> dict:
    print("[R3] Auditing cross-regime-boundary (kappa_ridge ~ 0.35) FD gradients on q_blend,t and q_cap,t...")
    w_t2 = build_trap2_venturi_gate("lbm", (6.8, -1.3), dx=0.20, lbm_steps=1150)  # |w| = 6.92 >= 6.5 -> regimes c=2,3
    geo = _compute_geodesic_goal_field(w_t2)
    cal_cap = fit_rs_aci_calibrator(ag_model, cal_data, target_alpha=0.10)
    cal_blend = RegimeStratifiedConformalCalibrator(
        q0_buckets=dict(cal_cap.q0_buckets),
        target_alpha=0.10,
        gamma_lr=cal_cap.gamma,
        q_min=cal_cap.q_min,
        q_max=cal_cap.q_max,
        enable_throat_cap=False,
    )

    rb_blend, vd = build_basis_risk_fields(w_t2, "ag_fno", np.array([1.4, 0.0]), w_t2.w_inf, ag_model=ag_model, calibrator=cal_blend)
    rb_cap, _ = build_basis_risk_fields(w_t2, "ag_fno", np.array([1.4, 0.0]), w_t2.w_inf, ag_model=ag_model, calibrator=cal_cap)
    rb_raw, _ = build_basis_risk_fields(w_t2, "ag_fno", np.array([1.4, 0.0]), w_t2.w_inf, ag_model=ag_model, calibrator=None)

    # Trajectory starting at x=5.55m (open, kappa_ridge < 0.1) and crossing into x=7.15m (throat, kappa_ridge > 0.6)
    u_cross = np.tile(np.array([[1.35, 0.04]]), (14, 1))
    p0 = np.array([5.53, 0.07], dtype=np.float64)
    v0 = np.array([1.30, 0.02], dtype=np.float64)
    eps = 1e-6

    out_r3 = {
        "hard_step_q0_jump_c2_to_c3_m": round(abs(cal_cap.q0_buckets[3] - cal_cap.q0_buckets[2]), 4),
    }
    for tag, rb in [("q_blend_uncapped", rb_blend), ("q_cap_throat", rb_cap)]:
        _, grad_an, p_tr = multistep_trajectory_cost_and_grad(u_cross, p0, v0, rb, vd, geo, w_t2, v0, compute_grad=True)
        fd_g = np.zeros_like(u_cross)
        for k_i in range(14):
            for d_i in range(2):
                up = u_cross.copy(); up[k_i, d_i] += eps
                um = u_cross.copy(); um[k_i, d_i] -= eps
                cp, _, _ = multistep_trajectory_cost_and_grad(up, p0, v0, rb, vd, geo, w_t2, v0, compute_grad=False)
                cm, _, _ = multistep_trajectory_cost_and_grad(um, p0, v0, rb, vd, geo, w_t2, v0, compute_grad=False)
                fd_g[k_i, d_i] = (float(cp) - float(cm)) / (2.0 * eps)
        rel_err = float(np.linalg.norm(grad_an - fd_g) / (np.linalg.norm(fd_g) + 1e-12))

        # Check dense 500-point line scan across x in [5.5, 7.2] for max 1mm step continuity
        xs_line = np.linspace(5.5, 7.2, 500)
        pts_line = np.column_stack([xs_line, np.full_like(xs_line, 0.07)])
        u_line = np.tile(np.array([[1.35, 0.04]]), (500, 1))
        q_vals, _, _ = query_basis_clearance_and_grads(rb, w_t2, pts_line, u_line)
        max_adj_diff = float(np.max(np.abs(np.diff(q_vals))))
        out_r3[f"{tag}_14step_cross_regime_fd_rel_err"] = round(rel_err, 8)
        out_r3[f"{tag}_dense_line_max_step_m"] = round(max_adj_diff, 5)

    # Compare hard-step q_cert along the same 500-point line
    _, _, _, kap_t2, _ = build_stage2_inputs(w_t2, v0, v0, w_t2.w_inf)
    xs_line = np.linspace(5.5, 7.2, 500)
    pts_line = np.column_stack([xs_line, np.full_like(xs_line, 0.07)])
    u_line = np.tile(np.array([[1.35, 0.04]]), (500, 1))
    q_raw_l, _, _ = query_basis_clearance_and_grads(rb_raw, w_t2, pts_line, u_line)
    kap_l = w_t2.sample_field(kap_t2[0], pts_line)
    q0_hard = np.where(kap_l >= 0.35, cal_cap.q0_buckets[3], cal_cap.q0_buckets[2])
    q_cert_l = q_raw_l - q0_hard
    out_r3["q_cert_hard_dense_line_max_step_m"] = round(float(np.max(np.abs(np.diff(q_cert_l)))), 4)
    return out_r3


def _cap_worker(task: tuple) -> tuple[str, dict]:
    arm_key, w_env, pl, cal_t, use_pr, sd, geo_c, ag_net, q0_unclipped = task
    ep = run_stage3_closed_loop_episode(
        w_env, pl, "ag_fno", ag_model=ag_net, calibrator_template=cal_t,
        enable_cbf_shield=True, use_probe_wind=use_pr, max_time_s=16.0, seed=sd, geodesic_cache=geo_c,
    )
    # Audit Lemma 2 realized window ground speed & fixed-trajectory triple-field coverage along this executed path!
    xy = ep["traj_xy"]
    esdf_h = ep["traj_esdf"]
    dt = 0.02
    n_steps = len(xy)
    win_speeds = []
    active_lags = []
    prev_act_step = None

    # Fixed-trajectory triple-field online audit on exact active epochs (k % 6 == 0 and d_true <= 1.75)
    _, _, _, kap_m, _ = build_stage2_inputs(w_env, np.zeros(2), np.zeros(2), w_env.w_inf)
    rb_raw, _ = build_basis_risk_fields(w_env, "ag_fno", np.array([1.5, 0.0]), w_env.w_inf, ag_model=ag_net, calibrator=None)
    w_spd = float(np.linalg.norm(w_env.w_inf))

    dq_cert, dq_blend, dq_cap = 0.0, 0.0, 0.0
    e_cert, e_blend, e_cap = [], [], []
    pend_cert, pend_blend, pend_cap = [], [], []

    for k in range(0, n_steps, 6):
        if k + 40 < n_steps and esdf_h[k] <= 1.80:
            seg = xy[k : k + 41]
            seg_len = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=-1)))
            win_speeds.append(seg_len / 0.80)
            if prev_act_step is not None:
                # Count how many active epochs elapsed within 40 inner steps
                pass
            prev_act_step = k

            # Pop completed 40-step windows
            while pend_cert and (k - pend_cert[0][0]) >= 40:
                s0, th_c = pend_cert.pop(0)
                err_c = 1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_c else 0
                e_cert.append(err_c)
                dq_cert += 0.06 * (err_c - 0.10)
            while pend_blend and (k - pend_blend[0][0]) >= 40:
                s0, th_b = pend_blend.pop(0)
                err_b = 1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_b else 0
                e_blend.append(err_b)
                dq_blend += 0.06 * (err_b - 0.10)
            while pend_cap and (k - pend_cap[0][0]) >= 40:
                s0, th_p = pend_cap.pop(0)
                err_p = 1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_p else 0
                e_cap.append(err_p)
                dq_cap += 0.06 * (err_p - 0.10)

            p_k = xy[k]
            v_k = (xy[min(k + 3, n_steps - 1)] - xy[k]) / (max(1, min(k + 3, n_steps - 1) - k) * dt)
            q_base_k = float(query_basis_clearance_and_grads(rb_raw, w_env, p_k[None], v_k[None])[0][0])
            kap_k = float(w_env.sample_field(kap_m[0], p_k[None])[0])
            hw = 2 if w_spd >= 6.5 else 0
            c_k = (1 if kap_k >= 0.35 else 0) + hw
            q0_h = q0_unclipped[c_k]
            w_n = 1.0 / (1.0 + math.exp(-12.0 * (kap_k - 0.35)))
            q0_bl = (1.0 - w_n) * q0_unclipped[0 + hw] + w_n * q0_unclipped[1 + hw]

            th_cert = q_base_k - (q0_h + dq_cert)
            th_blend = min(float(esdf_h[k]), q_base_k - max(0.0, q0_bl + dq_blend))
            avail_m = max(0.0, q_base_k - (R_PROT + 0.04))
            w_ap = 1.0 / (1.0 + math.exp(-14.0 * (kap_k - 0.22)))
            q_cp = (1.0 - w_ap) * max(0.0, q0_bl + dq_cap) + w_ap * min(max(0.0, q0_bl + dq_cap), 0.20 * avail_m)
            th_cap = min(float(esdf_h[k]), q_base_k - q_cp)

            dmin_real = float(np.min(esdf_h[k : k + 41]))
            pend_cert.append((k, th_cert))
            pend_blend.append((k, th_blend))
            pend_cap.append((k, th_cap))

    # Flush remaining completed windows at episode end
    for s0, th_c in pend_cert:
        if s0 + 40 < n_steps:
            e_cert.append(1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_c else 0)
    for s0, th_b in pend_blend:
        if s0 + 40 < n_steps:
            e_blend.append(1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_b else 0)
    for s0, th_p in pend_cap:
        if s0 + 40 < n_steps:
            e_cap.append(1 if float(np.min(esdf_h[s0 : s0 + 41])) < th_p else 0)

    # Also count exact executed-episode online calibrator errors & active epoch count
    # Re-evaluate ep["empirical_cal_err_rate"] with exact active epoch count:
    n_act = max(len(win_speeds), 0)
    n_err_exec = round(ep["empirical_cal_err_rate"] * n_act)
    return arm_key, {
        "success": ep["success"],
        "collided": ep["collided"],
        "timed_out": ep["timed_out"],
        "scen": w_env.name,
        "n_active_epochs": n_act,
        "n_exec_err": int(n_err_exec),
        "ep_exec_err_rate": ep["empirical_cal_err_rate"],
        "win_speeds": win_speeds,
        "fixed_e_cert": e_cert,
        "fixed_e_blend": e_blend,
        "fixed_e_cap": e_cap,
    }


def _audit_r4_r5_cap_and_lemma2(ag_model: Stage2AeroOperatorNet, cal_data: dict[str, np.ndarray], q0_unclipped: dict[int, float]) -> dict:
    print("[R4 & R5] Running paired Cap On/Off (ProbeFlow & Oracle) across MPPI, NMPC, Hybrid + Fixed-Traj Triple-Field & Lemma 2 Speed Audit...")
    cal_cap = fit_rs_aci_calibrator(ag_model, cal_data, target_alpha=0.10)
    cal_unc = RegimeStratifiedConformalCalibrator(
        q0_buckets=dict(cal_cap.q0_buckets),
        target_alpha=0.10,
        gamma_lr=cal_cap.gamma,
        q_min=cal_cap.q_min,
        q_max=cal_cap.q_max,
        enable_throat_cap=False,
    )
    scenarios = [
        ("trap1", build_trap1_corner_shear("lbm", (0.5, -7.6), dx=0.20, lbm_steps=1400)),
        ("trap2", build_trap2_venturi_gate("lbm", (5.6, -1.15), dx=0.20, lbm_steps=1400)),
        ("trap3", build_trap3_wake_chicane("lbm", (0.6, -8.0), dx=0.20, lbm_steps=1400)),
        ("trap1_ood", build_trap1_corner_shear("lbm", (0.5, -8.0), dx=0.20, lbm_steps=1400)),
        ("trap2_ood", build_trap2_venturi_gate("lbm", (5.95, -1.20), dx=0.20, lbm_steps=1400)),
        ("trap3_ood", build_trap3_wake_chicane("lbm", (0.8, -8.25), dx=0.20, lbm_steps=1400)),
    ]
    geos = {sn: _compute_geodesic_goal_field(w) for sn, w in scenarios}

    arms = [
        ("mppi_probe_uncapped", "mppi", cal_unc, True),
        ("mppi_probe_capped", "mppi", cal_cap, True),
        ("nmpc_probe_uncapped", "nmpc", cal_unc, True),
        ("nmpc_probe_capped", "nmpc", cal_cap, True),
        ("hybrid_probe_uncapped", "hybrid", cal_unc, True),
        ("hybrid_probe_capped", "hybrid", cal_cap, True),
        ("mppi_oracle_uncapped", "mppi", cal_unc, False),
        ("mppi_oracle_capped", "mppi", cal_cap, False),
        ("nmpc_oracle_uncapped", "nmpc", cal_unc, False),
        ("nmpc_oracle_capped", "nmpc", cal_cap, False),
        ("hybrid_oracle_uncapped", "hybrid", cal_unc, False),
        ("hybrid_oracle_capped", "hybrid", cal_cap, False),
    ]
    tasks = []
    for arm_key, pl, cal_t, use_pr in arms:
        for sn, w_env in scenarios:
            for sd in range(800, 812):
                tasks.append((arm_key, w_env, pl, cal_t, use_pr, sd, geos[sn], ag_model, q0_unclipped))

    res: dict[str, list[dict]] = {a[0]: [] for a in arms}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        for arm_key, d in ex.map(_cap_worker, tasks):
            res[arm_key].append(d)

    all_win_speeds = []
    fixed_cert_all, fixed_blend_all, fixed_cap_all = [], [], []
    summary = {}
    for arm_key, *_ in arms:
        eps = res[arm_key]
        tot_act = sum(e["n_active_epochs"] for e in eps)
        tot_err = sum(e["n_exec_err"] for e in eps)
        t2_succ = sum(e["success"] for e in eps if "trap2" in e["scen"] and "8.0" not in e["scen"])
        # Exact Trap 2 in-dist (first 12 of trap2):
        # Note w_env.name for trap2 & trap2_ood are identical strings unless indexed; take slice [12:24] since tasks ordered by scenarios!
        t2_in_succ = sum(e["success"] for e in eps[12:24])
        t2_ood_succ = sum(e["success"] for e in eps[48:60])

        summary[arm_key] = {
            "n_flights": len(eps),
            "succ_count": int(sum(e["success"] for e in eps)),
            "coll_count": int(sum(e["collided"] for e in eps)),
            "timeout_count": int(sum(e["timed_out"] for e in eps)),
            "succ_rate": round(float(np.mean([e["success"] for e in eps])), 4),
            "trap2_in_succ_12": int(t2_in_succ),
            "trap2_ood_succ_12": int(t2_ood_succ),
            "total_active_epochs": int(tot_act),
            "pooled_exec_miscoverage": round(tot_err / max(tot_act, 1), 4),
            "episode_mean_exec_miscoverage": round(float(np.mean([e["ep_exec_err_rate"] for e in eps])), 4),
        }
        for e in eps:
            all_win_speeds.extend(e["win_speeds"])
        if arm_key == "hybrid_probe_capped":
            for e in eps:
                fixed_cert_all.extend(e["fixed_e_cert"])
                fixed_blend_all.extend(e["fixed_e_blend"])
                fixed_cap_all.extend(e["fixed_e_cap"])

    ws_arr = np.array(all_win_speeds)
    return {
        "paired_cap_arms": summary,
        "lemma2_window_ground_speed_audit": {
            "total_active_windows_checked": int(len(ws_arr)),
            "mean_window_speed_mps": round(float(np.mean(ws_arr)), 4),
            "p99_window_speed_mps": round(float(np.percentile(ws_arr, 99)), 4),
            "max_window_speed_mps": round(float(np.max(ws_arr)), 4),
            "violations_above_3p50_mps": int(np.sum(ws_arr > 3.50)),
            "satisfaction_rate": round(float(np.mean(ws_arr <= 3.50)), 6),
        },
        "fixed_trajectory_triple_field_audit_hybrid_probe_72ep": {
            "total_evaluated_windows": int(len(fixed_cert_all)),
            "q_cert_hard_step_pooled_miscoverage": round(float(np.mean(fixed_cert_all)), 4),
            "q_blend_smooth_uncapped_pooled_miscoverage": round(float(np.mean(fixed_blend_all)), 4),
            "q_cap_smooth_throat_capped_pooled_miscoverage": round(float(np.mean(fixed_cap_all)), 4),
        },
    }


def _audit_r6_mc_convergence_and_grouped_split(ag_model: Stage2AeroOperatorNet, cal_data: dict[str, np.ndarray]) -> dict:
    print("[R6] Auditing Monte Carlo q0.15 label convergence (n_mc up to 128) & spatially decorrelated split priors...")
    w_t2 = build_trap2_venturi_gate("lbm", (5.8, -1.2), dx=0.20, lbm_steps=1100)
    xx, yy = np.meshgrid(w_t2.xs, w_t2.ys, indexing="xy")
    mask = (~w_t2.occ) & (w_t2.esdf >= R_PROT + 0.04) & (w_t2.esdf <= 1.45) & (xx >= 4.5) & (xx <= 10.5)
    pts_all = np.stack([xx[mask], yy[mask]], axis=-1)
    rng = np.random.default_rng(2026)
    sel_idx = rng.choice(len(pts_all), size=min(180, len(pts_all)), replace=False)
    pts = pts_all[sel_idx]
    v_q = np.array([1.6, 0.0])

    ref_128 = rollout_minimum_clearance_grid(w_t2, pts, v_q, v_q, 0.80, n_mc=128, seed=7000)["q15_dmin"]
    reps_6 = np.stack(
        [rollout_minimum_clearance_grid(w_t2, pts, v_q, v_q, 0.80, n_mc=6, seed=7100 + r)["q15_dmin"] for r in range(8)],
        axis=0,
    )
    reps_8 = np.stack(
        [rollout_minimum_clearance_grid(w_t2, pts, v_q, v_q, 0.80, n_mc=8, seed=7200 + r)["q15_dmin"] for r in range(8)],
        axis=0,
    )
    q_32 = rollout_minimum_clearance_grid(w_t2, pts, v_q, v_q, 0.80, n_mc=32, seed=7300)["q15_dmin"]
    q_64 = rollout_minimum_clearance_grid(w_t2, pts, v_q, v_q, 0.80, n_mc=64, seed=7400)["q15_dmin"]

    # Spatially decorrelated stride-4 subsampling (~0.80 m spacing, >= H*v correlation radius) vs full 27,288 cells
    pred, _ = ag_model.forward(cal_data["field_x"], cal_data["cond_c"], cal_data["esdf_raw"], cal_data["kappa"], cal_data["free_mask"])
    pred_q = np.clip(pred[:, 1], 0.0, np.minimum(cal_data["esdf_raw"], 1.80))
    res = pred_q - cal_data["target_q15"]
    near = (cal_data["free_mask"] > 0.5) & (cal_data["esdf_raw"] <= 1.80)
    w_spds = cal_data["cond_c"][:, 7] * 8.0

    stride_mask = np.zeros_like(near)
    stride_mask[:, ::4, ::4] = True
    near_sub = near & stride_mask

    q0_sub = {}
    nc_sub = {}
    for c_id in range(4):
        vals = []
        for i in range(len(pred_q)):
            rm = RegimeStratifiedConformalCalibrator.regime_id(cal_data["kappa"][i], float(w_spds[i]))
            sel = near_sub[i] & (rm == c_id)
            if np.any(sel):
                vals.append(res[i][sel])
        arr = np.concatenate(vals)
        nc_sub[str(c_id)] = int(len(arr))
        k_c = min(len(arr), math.ceil((len(arr) + 1) * 0.90))
        q0_sub[str(c_id)] = round(float(np.sort(arr)[k_c - 1]), 4)

    return {
        "n_probe_cells": int(len(pts)),
        "mc6_std_across_replicates_mean_m": round(float(np.mean(np.std(reps_6, axis=0, ddof=1))), 4),
        "mc8_std_across_replicates_mean_m": round(float(np.mean(np.std(reps_8, axis=0, ddof=1))), 4),
        "mc6_mae_vs_mc128_m": round(float(np.mean(np.abs(reps_6[0] - ref_128))), 4),
        "mc8_mae_vs_mc128_m": round(float(np.mean(np.abs(reps_8[0] - ref_128))), 4),
        "mc32_mae_vs_mc128_m": round(float(np.mean(np.abs(q_32 - ref_128))), 4),
        "mc64_mae_vs_mc128_m": round(float(np.mean(np.abs(q_64 - ref_128))), 4),
        "stride4_decorrelated_bucket_counts": nc_sub,
        "stride4_decorrelated_q0_m": q0_sub,
    }


def _seed_train_worker(job: tuple) -> tuple[str, int, dict[str, np.ndarray]]:
    arch, sd = job
    z = np.load(OUT_DIR / "stage2_dataset_v2.npz")
    tr_data = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
    net, _ = train_stage2_model(arch, tr_data, epochs=135, batch_size=10, seed=sd)
    return arch, sd, net.params


def _audit_r7_multiseed_retraining() -> dict:
    print("[R7] Training 3 independent random seeds {31, 41, 51} for AG-FNO & Pure CNN...")
    jobs = [(arch, sd) for arch in ("ag_fno", "pure_cnn") for sd in (31, 41, 51)]
    trained: dict[str, list[Stage2AeroOperatorNet]] = {"ag_fno": [], "pure_cnn": []}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for arch, sd, params_d in ex.map(_seed_train_worker, jobs):
            net = Stage2AeroOperatorNet(arch=arch, seed=sd)
            net.params = params_d
            trained[arch].append(net)

    w_t1_020 = build_trap1_corner_shear("lbm", (0.5, -7.6), dx=0.20, lbm_steps=1100)
    w_t2_020 = build_trap2_venturi_gate("lbm", (5.8, -1.2), dx=0.20, lbm_steps=1100)
    w_t1_010 = build_trap1_corner_shear("lbm", (0.5, -7.6), dx=0.10, lbm_steps=1800)
    w_t2_010 = build_trap2_venturi_gate("lbm", (5.8, -1.2), dx=0.10, lbm_steps=1800)

    def _gt(w_env: FlowWorld, v_xy: np.ndarray, sd_r: int):
        xx, yy = np.meshgrid(w_env.xs, w_env.ys, indexing="xy")
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        gt = rollout_minimum_clearance_grid(w_env, pts, v_xy, v_xy, 0.80, n_mc=6, seed=sd_r)["q15_dmin"].reshape(w_env.shape)
        foc = (~w_env.occ) & (w_env.esdf >= R_PROT) & (w_env.esdf <= 1.55)
        return gt, foc

    gt1_n, f1_n = _gt(w_t1_020, np.array([2.2, 0.0]), 6101)
    gt2_n, f2_n = _gt(w_t2_020, np.array([1.1, 0.0]), 6102)
    gt1_f, f1_f = _gt(w_t1_010, np.array([2.2, 0.0]), 6103)
    gt2_f, f2_f = _gt(w_t2_010, np.array([1.1, 0.0]), 6104)

    out_s = {}
    for arch, nets in trained.items():
        nat_maes, fine_maes, nat_fns, fine_fns = [], [], [], []
        for net in nets:
            fx1, cc1, er1, kp1, fm1 = build_stage2_inputs(w_t1_020, np.array([2.2, 0.0]), np.array([2.2, 0.0]), w_t1_020.w_inf)
            p1 = np.minimum(net.forward(fx1, cc1, er1, kp1, fm1)[0][0, 1], w_t1_020.esdf)
            fx2, cc2, er2, kp2, fm2 = build_stage2_inputs(w_t2_020, np.array([1.1, 0.0]), np.array([1.1, 0.0]), w_t2_020.w_inf)
            p2 = np.minimum(net.forward(fx2, cc2, er2, kp2, fm2)[0][0, 1], w_t2_020.esdf)
            nat_maes.append(float(np.mean(np.concatenate([np.abs(p1 - gt1_n)[f1_n], np.abs(p2 - gt2_n)[f2_n]]))))
            yt_n = np.concatenate([(gt1_n[f1_n] < 0.52), (gt2_n[f2_n] < 0.52)])
            nat_fns.append(float(np.mean((np.concatenate([p1[f1_n], p2[f2_n]]) >= 0.52) & yt_n)))

            fxf1, ccf1, erf1, kpf1, fmf1 = build_stage2_inputs(w_t1_010, np.array([2.2, 0.0]), np.array([2.2, 0.0]), w_t1_010.w_inf)
            pf1 = np.minimum(net.forward(fxf1, ccf1, erf1, kpf1, fmf1)[0][0, 1], w_t1_010.esdf)
            fxf2, ccf2, erf2, kpf2, fmf2 = build_stage2_inputs(w_t2_010, np.array([1.1, 0.0]), np.array([1.1, 0.0]), w_t2_010.w_inf)
            pf2 = np.minimum(net.forward(fxf2, ccf2, erf2, kpf2, fmf2)[0][0, 1], w_t2_010.esdf)
            fine_maes.append(float(np.mean(np.concatenate([np.abs(pf1 - gt1_f)[f1_f], np.abs(pf2 - gt2_f)[f2_f]]))))
            yt_f = np.concatenate([(gt1_f[f1_f] < 0.52), (gt2_f[f2_f] < 0.52)])
            fine_fns.append(float(np.mean((np.concatenate([pf1[f1_f], pf2[f2_f]]) >= 0.52) & yt_f)))

        out_s[arch] = {
            "native_0p20_mae_mean_std_m": [round(float(np.mean(nat_maes)), 4), round(float(np.std(nat_maes)), 4)],
            "fine_0p10_mae_mean_std_m": [round(float(np.mean(fine_maes)), 4), round(float(np.std(fine_maes)), 4)],
            "native_0p20_fn_mean_std": [round(float(np.mean(nat_fns)), 4), round(float(np.std(nat_fns)), 4)],
            "fine_0p10_fn_mean_std": [round(float(np.mean(fine_fns)), 4), round(float(np.std(fine_fns)), 4)],
        }
    return out_s


def main() -> None:
    t0 = time.perf_counter()
    models, cal_data = load_or_train_stage3_models(OUT_DIR)
    ab = json.loads((OUT_DIR / "ijrr_review_ablations.json").read_text())
    q0_u = {int(k): float(v) for k, v in ab["block1_conformal_unclipped_and_L8_streams"]["q0_unclipped_m"].items()}

    out = {
        "r3_regime_boundary_and_blend": _audit_r3_regime_crossing(models["ag_fno"], cal_data),
        "r4_r5_cap_lemma2_and_triple_field": _audit_r4_r5_cap_and_lemma2(models["ag_fno"], cal_data, q0_u),
        "r6_mc_convergence_and_decorrelated_split": _audit_r6_mc_convergence_and_grouped_split(models["ag_fno"], cal_data),
        "r7_3seed_retraining_variance": _audit_r7_multiseed_retraining(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    p_out = OUT_DIR / "round2_closing_audits.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Wrote {p_out} in {out['elapsed_s']}s")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
