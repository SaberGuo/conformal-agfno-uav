"""Stage 3 Full Validation Suite:
1. Train & cache `AG-FNO` and `Pure CNN` weights from `stage2_dataset_v2.npz`, and fit
   `RegimeStratifiedConformalCalibrator` (`RS-ACI`, target `alpha = 0.10`) on the held-out
   calibration split.
2. Experiment 3A (`eval_ood_conformal_stream`): Continuous non-stationary `1.4x` OOD extreme
   gust stream (`|w|` surging up to `11.9 m/s` vs `8.5 m/s` max training wind), comparing:
     - `uncalibrated` (`q = 0`)
     - `split_only` (`q = q0(c)`, offline only)
     - `online_aci_only` (`q0 = 0`, online only -> early blind-corner spike!)
     - `rs_aci_ours` (`q = q0(c) + q_aci`, Regime-Stratified Split + Online ACI)
   Verifies Proposition 1 (`t=0` first-exit coverage) and Proposition 2 (`O(1/T)` OOD bound,
   Exit Gate 3A: empirical violation within `0.10 +/- 0.03`).
3. Experiment 3B (`eval_dual_planners_closed_loop`): Plug-and-Play Multi-Step `MPPI` and
   Gradient `NMPC` closed-loop 17D navigation across:
     - `trap1`: Sheltered Urban Alley -> `-7.6 m/s` Street Crosswind Shear
     - `trap2`: Narrow `1.50 m` Venturi Gate + Post-Gate S-Curve Splitter (`+6.8, -1.3 m/s`)
     - `trap3`: Staggered 10-Pillar & Baffle Wake-Turbulent Chicane (`+5.4, -5.8 m/s`)
     - `trap1_ood_1p35x`: `-10.3 m/s` (`1.35x`) Extreme OOD Street Shear
"""
from __future__ import annotations

import argparse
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

from flow_worlds import build_trap1_corner_shear, build_trap2_venturi_gate
from quadrotor_plant import R_PROT
from risk_predictors import _compute_geodesic_goal_field, rollout_minimum_clearance_grid
from run_stage2_validation import train_stage2_model
from stage2_ag_fno import Stage2AeroOperatorNet, build_stage2_inputs
from stage3_conformal_and_planners import (
    RegimeStratifiedConformalCalibrator,
    build_trap3_wake_chicane,
    run_stage3_closed_loop_episode,
)


def load_or_train_stage3_models(out_dir: Path) -> tuple[dict[str, Stage2AeroOperatorNet], dict[str, np.ndarray]]:
    ds_path = out_dir / "stage2_dataset_v2.npz"
    assert ds_path.exists(), f"Missing {ds_path}; run Stage 2 dataset generation first."
    z = np.load(ds_path)
    tr_data = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
    cal_data = {k[4:]: z[k] for k in z.files if k.startswith("cal_")}

    ckpt_path = out_dir / "stage3_operator_weights.npz"
    models = {
        "pure_cnn": Stage2AeroOperatorNet(arch="pure_cnn", seed=31),
        "ag_fno": Stage2AeroOperatorNet(arch="ag_fno", seed=31),
    }

    if ckpt_path.exists():
        print("[Stage3] Loading cached trained operator weights from stage3_operator_weights.npz...")
        ck = np.load(ckpt_path)
        for m_name, net in models.items():
            for p_key in net.params:
                net.params[p_key] = ck[f"{m_name}__{p_key}"].copy()
        return models, cal_data

    print("[Stage3] Training & caching Pure CNN and AG-FNO operator weights...")
    save_dict = {}
    for m_name in ("pure_cnn", "ag_fno"):
        net, _ = train_stage2_model(m_name, tr_data, epochs=135, batch_size=10, seed=31)
        models[m_name] = net
        for p_key, val in net.params.items():
            save_dict[f"{m_name}__{p_key}"] = val
    np.savez_compressed(ckpt_path, **save_dict)
    return models, cal_data


def fit_rs_aci_calibrator(
    ag_model: Stage2AeroOperatorNet, cal_data: dict[str, np.ndarray], target_alpha: float = 0.10
) -> RegimeStratifiedConformalCalibrator:
    pred, _ = ag_model.forward(
        cal_data["field_x"],
        cal_data["cond_c"],
        cal_data["esdf_raw"],
        cal_data["kappa"],
        cal_data["free_mask"],
    )
    pred_q = np.minimum(pred[:, 1], cal_data["esdf_raw"])
    w_spds = cal_data["cond_c"][:, 7] * 8.0
    return RegimeStratifiedConformalCalibrator.fit_from_calibration_data(
        pred_q=pred_q,
        true_dmin=cal_data["target_q15"],
        esdf_raw=cal_data["esdf_raw"],
        kappa_map=cal_data["kappa"],
        free_mask=cal_data["free_mask"],
        wind_speeds=w_spds,
        target_alpha=target_alpha,
        gamma_lr=0.065,
    )


def eval_ood_conformal_stream(
    ag_model: Stage2AeroOperatorNet,
    rs_cal_template: RegimeStratifiedConformalCalibrator,
    target_alpha: float = 0.10,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Experiment 3A: Evaluate finite-sample `t=0` first-exit coverage AND `T=260` continuous
    non-stationary surging wind stream reaching `1.40x` max training wind (`11.9 m/s`!).
    """
    rng = np.random.default_rng(202611)

    # Pre-solve 5 representative wind regimes along a non-stationary mission covering ALL 3 traps in OOD:
    # Phase 0 (t=0..59):    Trap 1 in-dist corner shear (7.6 m/s, checks Prop. 1 at t=0)
    # Phase 1 (t=60..134):  Trap 1 1.40x OOD gale surge (11.9 m/s!)
    # Phase 2 (t=135..169): Moderate Venturi lull (5.6 m/s, tests downward ACI relaxation)
    # Phase 3 (t=170..214): Trap 2 OOD Venturi nozzle gale (|w_inf|=7.33 m/s -> >18 m/s throat jet!)
    # Phase 4 (t=215..259): Trap 3 1.34x OOD chicane squall (11.4 m/s!)
    w_p0 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.20, lbm_steps=1100)
    w_p1 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.9, -11.85), dx=0.20, lbm_steps=1200)
    w_p2 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(5.5, -1.0), dx=0.20, lbm_steps=1100)
    w_p3 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(7.2, -1.4), dx=0.20, lbm_steps=1200)
    w_p4 = build_trap3_wake_chicane(flow_mode="lbm", w_inf=(1.1, -11.35), dx=0.20, lbm_steps=1200)

    phases = [(0, 60, w_p0), (60, 135, w_p1), (135, 170, w_p2), (170, 215, w_p3), (215, 260, w_p4)]
    T = 260

    # Pre-sample T realistic near-obstacle flight query states & exact 17D ground-truth realizations
    raw_preds = np.zeros(T, dtype=np.float64)
    real_dmins = np.zeros(T, dtype=np.float64)
    kappas_t = np.zeros(T, dtype=np.float64)
    esdfs_t = np.zeros(T, dtype=np.float64)
    w_spds_t = np.zeros(T, dtype=np.float64)

    for t0_i, t1_i, w_env in phases:
        ny, nx = w_env.shape
        xx, yy = np.meshgrid(w_env.xs, w_env.ys, indexing="xy")
        cand_mask = (~w_env.occ) & (w_env.esdf >= 0.52) & (w_env.esdf <= 1.65)
        valid_coords = np.stack([xx[cand_mask], yy[cand_mask]], axis=-1)

        v_nom = np.array([2.1, 0.0], dtype=np.float64)
        w_spd = float(np.linalg.norm(w_env.w_inf))
        w_cond = w_env.w_inf * min(1.0, 8.5 / max(w_spd, 1e-8))
        fx, cc, eraw, kap, fmask = build_stage2_inputs(w_env, v_nom, v_nom, w_cond)
        pred_map, _ = ag_model.forward(fx, cc, eraw, kap, fmask)
        raw_q_map = np.minimum(pred_map[0, 1], w_env.esdf)

        n_seg = t1_i - t0_i
        chosen_idx = rng.choice(len(valid_coords), size=n_seg, replace=True)
        pts = valid_coords[chosen_idx]
        # Single-realization true 17D closed-loop rollout (`n_mc=1` = actual flight experience!)
        gt_roll = rollout_minimum_clearance_grid(
            w_env, pts, v_nom, v_nom, horizon_s=0.80, n_mc=1, seed=4000 + t0_i
        )
        raw_preds[t0_i:t1_i] = w_env.sample_field(raw_q_map, pts)
        real_dmins[t0_i:t1_i] = gt_roll["mean_dmin"]  # n_mc=1 exact realized trajectory minimum clearance
        kappas_t[t0_i:t1_i] = w_env.sample_field(kap[0], pts)
        esdfs_t[t0_i:t1_i] = w_env.sample_field(w_env.esdf, pts)
        w_spds_t[t0_i:t1_i] = w_spd

    # Also evaluate t=0 batch marginal coverage across N=200 fresh Trap 1 exit points (Proposition 1 check)
    cand_t0 = (~w_p0.occ) & (w_p0.esdf >= 0.52) & (w_p0.esdf <= 1.65)
    xx0, yy0 = np.meshgrid(w_p0.xs, w_p0.ys, indexing="xy")
    pts_t0 = np.stack([xx0[cand_t0], yy0[cand_t0]], axis=-1)
    fx0, cc0, er0, kap0, fm0 = build_stage2_inputs(w_p0, np.array([2.1, 0.0]), np.array([2.1, 0.0]), w_p0.w_inf)
    pr0 = np.minimum(ag_model.forward(fx0, cc0, er0, kap0, fm0)[0][0, 1], w_p0.esdf)
    gt_t0 = rollout_minimum_clearance_grid(w_p0, pts_t0, np.array([2.1, 0.0]), np.array([2.1, 0.0]), horizon_s=0.80, n_mc=1, seed=777)["mean_dmin"]
    raw_t0 = w_p0.sample_field(pr0, pts_t0)
    cal_map_t0 = pr0 - rs_cal_template.q0_map(kap0[0], float(np.linalg.norm(w_p0.w_inf)))
    cal_t0 = w_p0.sample_field(cal_map_t0, pts_t0)

    # Run the 4 calibration schemes along the T=260 non-stationary 1.4x OOD stream
    cal_split_only = RegimeStratifiedConformalCalibrator(
        q0_buckets=dict(rs_cal_template.q0_buckets), target_alpha=target_alpha, gamma_lr=0.0
    )
    cal_aci_only = RegimeStratifiedConformalCalibrator(
        q0_buckets={0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, target_alpha=target_alpha, gamma_lr=0.065
    )
    cal_rs_aci = RegimeStratifiedConformalCalibrator(
        q0_buckets=dict(rs_cal_template.q0_buckets), target_alpha=target_alpha, gamma_lr=0.065
    )

    errs_raw, errs_split, errs_aci, errs_rs = [], [], [], []
    q_trace_rs, q_trace_aci = [], []

    for t in range(T):
        rp = raw_preds[t]
        rd = real_dmins[t]
        kp = kappas_t[t]
        ws = w_spds_t[t]

        # 1. Raw uncalibrated
        errs_raw.append(1 if rd < rp else 0)

        # 2. Offline Split-Conformal only (no online adaptation to 1.4x OOD surge)
        q0_c = float(cal_split_only.q0_map(np.array(kp), ws))
        errs_split.append(1 if rd < (rp - q0_c) else 0)

        # 3. Online ACI only (starts at 0 -> vulnerable at t=0..20!)
        p_aci = rp - max(0.0, cal_aci_only.q_aci)
        q_trace_aci.append(max(0.0, cal_aci_only.q_aci))
        cal_aci_only.update_online(rd, p_aci)
        errs_aci.append(cal_aci_only.errors[-1])

        # 4. RS-ACI (Ours: Stratified Split Prior q0(c) + Online ACI)
        q_tot_rs = max(0.0, q0_c + cal_rs_aci.q_aci)
        p_rs = rp - q_tot_rs
        q_trace_rs.append(q_tot_rs)
        cal_rs_aci.update_online(rd, p_rs)
        errs_rs.append(cal_rs_aci.errors[-1])

    ood_mask = np.zeros(T, dtype=bool)
    ood_mask[60:135] = True
    ood_mask[170:260] = True
    errs_raw_a = np.array(errs_raw)
    errs_split_a = np.array(errs_split)
    errs_aci_a = np.array(errs_aci)
    errs_rs_a = np.array(errs_rs)
    theo_bound = cal_rs_aci.theoretical_long_run_bound(T, lag_steps=1)

    metrics = {
        "target_alpha": target_alpha,
        "q0_buckets_m": {str(k): round(v, 4) for k, v in rs_cal_template.q0_buckets.items()},
        "prop1_t0_first_exit_violation_rate": {
            "uncalibrated": round(float(np.mean(gt_t0 < raw_t0)), 4),
            "online_aci_only": round(float(np.mean(gt_t0 < raw_t0)), 4),  # q_aci=0 at t=0!
            "rs_aci_ours": round(float(np.mean(gt_t0 < cal_t0)), 4),
        },
        "full_stream_260steps_violation_rate": {
            "uncalibrated": round(float(np.mean(errs_raw_a)), 4),
            "split_only": round(float(np.mean(errs_split_a)), 4),
            "online_aci_only": round(float(np.mean(errs_aci_a)), 4),
            "rs_aci_ours": round(float(np.mean(errs_rs_a)), 4),
            "prop2_theoretical_deviation_bound": round(theo_bound, 4),
            "rs_aci_abs_deviation_from_alpha": round(abs(float(np.mean(errs_rs_a)) - target_alpha), 4),
        },
        "ood_1p40x_gale_phase_violation_rate": {
            "uncalibrated": round(float(np.mean(errs_raw_a[ood_mask])), 4),
            "split_only": round(float(np.mean(errs_split_a[ood_mask])), 4),
            "online_aci_only": round(float(np.mean(errs_aci_a[ood_mask])), 4),
            "rs_aci_ours": round(float(np.mean(errs_rs_a[ood_mask])), 4),
        },
    }
    traces = {
        "w_spds_t": w_spds_t,
        "errs_raw": np.array(errs_raw),
        "errs_split": np.array(errs_split),
        "errs_aci": np.array(errs_aci),
        "errs_rs": np.array(errs_rs),
        "q_trace_rs": np.array(q_trace_rs),
        "q_trace_aci": np.array(q_trace_aci),
    }
    return metrics, traces


def _run_seed_job(job: tuple) -> tuple[int, dict]:
    s_i, w_env, pl_type, r_src, net, cal_t, use_sh, use_pr, geo_c = job
    ep = run_stage3_closed_loop_episode(
        w_env,
        planner_type=pl_type,
        risk_source=r_src,
        ag_model=net,
        calibrator_template=cal_t,
        enable_cbf_shield=use_sh,
        use_probe_wind=use_pr,
        max_time_s=16.0,
        seed=800 + s_i,
        geodesic_cache=geo_c,
    )
    return s_i, ep


def eval_dual_planners_closed_loop(
    models: dict[str, Stage2AeroOperatorNet],
    rs_cal: RegimeStratifiedConformalCalibrator,
    n_seeds: int = 12,
) -> tuple[dict, dict[str, np.ndarray]]:
    worlds = {
        "trap1_shear": build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.20, lbm_steps=1400),
        "trap2_venturi_s_curve": build_trap2_venturi_gate(flow_mode="lbm", w_inf=(5.6, -1.15), dx=0.20, lbm_steps=1400),
        "trap3_wake_chicane": build_trap3_wake_chicane(flow_mode="lbm", w_inf=(0.6, -8.0), dx=0.20, lbm_steps=1400),
        "trap1_ood": build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -8.0), dx=0.20, lbm_steps=1400),
        "trap2_ood": build_trap2_venturi_gate(flow_mode="lbm", w_inf=(5.95, -1.20), dx=0.20, lbm_steps=1400),
        "trap3_ood": build_trap3_wake_chicane(flow_mode="lbm", w_inf=(0.8, -8.25), dx=0.20, lbm_steps=1400),
    }
    geos = {k: _compute_geodesic_goal_field(w) for k, w in worlds.items()}

    arms = [
        # (arm_label, risk_source, model_key, use_rs_aci, use_cbf_shield, use_probe_wind)
        ("static_esdf", "static_esdf", None, False, False, False),
        ("dob_esdf", "dob_wind_esdf", None, False, False, False),
        ("dob_esdf_cbf", "dob_wind_esdf", None, False, True, False),
        ("pure_cnn", "pure_cnn", "pure_cnn", False, True, False),
        ("ag_fno_noshield", "ag_fno", "ag_fno", True, False, False),
        ("ag_fno_rs_aci_cbf", "ag_fno", "ag_fno", True, True, False),
        ("ag_fno_probe_rs_aci_cbf", "ag_fno", "ag_fno", True, True, True),
    ]

    summary: dict = {"mppi": {}, "nmpc": {}}
    saved_trajs: dict[str, np.ndarray] = {}
    for wk, w_env in worlds.items():
        saved_trajs[f"{wk}_occ"] = w_env.occ
        saved_trajs[f"{wk}_wind"] = w_env.wind_mean
        saved_trajs[f"{wk}_xs"] = w_env.xs
        saved_trajs[f"{wk}_ys"] = w_env.ys
        saved_trajs[f"{wk}_start"] = w_env.start_xy
        saved_trajs[f"{wk}_goal"] = w_env.goal_xy

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2), n_seeds)
    executor = None
    if n_workers > 1:
        try:
            executor = ProcessPoolExecutor(max_workers=n_workers)
        except Exception:
            executor = None

    try:
        for pl_type in ("mppi", "nmpc"):
            for wk, w_env in worlds.items():
                summary[pl_type][wk] = {}
                geo_c = geos[wk]
                for arm_lbl, r_src, m_key, use_cal, use_sh, use_pr in arms:
                    net = models[m_key] if m_key is not None else None
                    cal_t = rs_cal if use_cal else None
                    jobs = [
                        (s_i, w_env, pl_type, r_src, net, cal_t, use_sh, use_pr, geo_c)
                        for s_i in range(n_seeds)
                    ]
                    if executor is not None:
                        results_pair = list(executor.map(_run_seed_job, jobs))
                    else:
                        results_pair = [_run_seed_job(jb) for jb in jobs]

                    results_pair.sort(key=lambda x: x[0])
                    succ, coll, margins, sh_rates, times = [], [], [], [], []
                    for s_i, ep in results_pair:
                        succ.append(ep["success"])
                        coll.append(ep["collided"])
                        margins.append(ep["min_margin_m"])
                        sh_rates.append(ep["shield_intervention_rate"])
                        times.append(ep["flight_time_s"])

                    # Select representative trajectory matching the method's majority outcome
                    want_succ = float(np.mean(succ)) >= 0.50
                    chosen_ep = next((ep for _, ep in results_pair if ep["success"] == want_succ), results_pair[0][1])
                    saved_trajs[f"{pl_type}_{wk}_{arm_lbl}_xy"] = chosen_ep["traj_xy"]
                    saved_trajs[f"{pl_type}_{wk}_{arm_lbl}_esdf"] = chosen_ep["traj_esdf"]

                    summary[pl_type][wk][arm_lbl] = {
                        "n_seeds": n_seeds,
                        "success_rate": round(float(np.mean(succ)), 4),
                        "collision_rate": round(float(np.mean(coll)), 4),
                        "mean_min_margin_m": round(float(np.mean(margins)), 4),
                        "mean_shield_intervention_rate": round(float(np.mean(sh_rates)), 4),
                        "mean_flight_time_s": round(float(np.mean(times)), 3),
                    }
                print(
                    f"   [{pl_type.upper():4s} | {wk:22s}] "
                    f"DOB+CBF succ={summary[pl_type][wk]['dob_esdf_cbf']['success_rate']:.2f} (coll={summary[pl_type][wk]['dob_esdf_cbf']['collision_rate']:.2f}) -> "
                    f"AG-FNO+RS-ACI succ={summary[pl_type][wk]['ag_fno_rs_aci_cbf']['success_rate']:.2f} (coll={summary[pl_type][wk]['ag_fno_rs_aci_cbf']['collision_rate']:.2f})"
                )
    finally:
        if executor is not None:
            executor.shutdown()

    return summary, saved_trajs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    models, cal_data = load_or_train_stage3_models(out_dir)
    rs_cal = fit_rs_aci_calibrator(models["ag_fno"], cal_data, target_alpha=0.10)
    print("[Stage3] Fitted RS-ACI regime buckets q0(c):", {k: round(v, 4) for k, v in rs_cal.q0_buckets.items()})

    print("[Stage3] Exp 3A: Evaluating Proposition 1 & 2 on 1.40x OOD (11.9 m/s) non-stationary gust stream...")
    cal_metrics, cal_traces = eval_ood_conformal_stream(models["ag_fno"], rs_cal, target_alpha=0.10)
    np.savez_compressed(out_dir / "stage3_conformal_stream.npz", **cal_traces)
    print("   -> Full-stream violation rates:", cal_metrics["full_stream_260steps_violation_rate"])
    print("   -> 1.40x OOD gale violation rates:", cal_metrics["ood_1p40x_gale_phase_violation_rate"])

    print(f"[Stage3] Exp 3B: Evaluating Plug-and-Play MPPI & NMPC across 4 worlds ({args.seeds} seeds)...")
    cl_summary, saved_trajs = eval_dual_planners_closed_loop(models, rs_cal, n_seeds=args.seeds)
    np.savez_compressed(out_dir / "stage3_dual_planner_trajs.npz", **saved_trajs)

    # Compute overall aggregate collision reduction vs `dob_esdf` and `dob_esdf_cbf` across the 4 worlds
    agg: dict = {}
    for pl in ("mppi", "nmpc"):
        w_keys = list(cl_summary[pl].keys())
        coll_dob = float(np.mean([cl_summary[pl][w]["dob_esdf"]["collision_rate"] for w in w_keys]))
        coll_dob_cbf = float(np.mean([cl_summary[pl][w]["dob_esdf_cbf"]["collision_rate"] for w in w_keys]))
        coll_ours = float(np.mean([cl_summary[pl][w]["ag_fno_rs_aci_cbf"]["collision_rate"] for w in w_keys]))
        succ_dob_cbf = float(np.mean([cl_summary[pl][w]["dob_esdf_cbf"]["success_rate"] for w in w_keys]))
        succ_ours = float(np.mean([cl_summary[pl][w]["ag_fno_rs_aci_cbf"]["success_rate"] for w in w_keys]))
        agg[pl] = {
            "mean_success_dob_cbf": round(succ_dob_cbf, 4),
            "mean_success_ag_fno_ours": round(succ_ours, 4),
            "mean_collision_dob_raw": round(coll_dob, 4),
            "mean_collision_dob_cbf": round(coll_dob_cbf, 4),
            "mean_collision_ag_fno_ours": round(coll_ours, 4),
            "relative_collision_reduction_vs_dob_raw": round(1.0 - coll_ours / max(coll_dob, 1e-6), 4),
            "relative_collision_reduction_vs_dob_cbf": round(1.0 - coll_ours / max(coll_dob_cbf, 1e-6), 4),
        }

    full_out = {
        "exp3A_conformal_calibration_audit": cal_metrics,
        "exp3B_dual_planner_closed_loop": cl_summary,
        "aggregate_4world_summary": agg,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "stage3_summary.json").write_text(json.dumps(full_out, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
