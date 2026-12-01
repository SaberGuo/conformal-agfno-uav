"""Parallel benchmark runner evaluating the upgraded Trust-Region Aperture-Gated Hybrid
and unified Stage-4 ProbeFlow + Aero-Geodesic + Time-Consistent Causal RS-ACI pipeline
across both:
  1. Stage-3 Orthogonal Trap Suite (6 scenarios x 12 seeds = 72 episodes per arm)
  2. Stage-4 46.5 m Occluded Forest Suite (9 Gazebo worlds x 4 seeds = 36 paired episodes per stack)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ijrr_review_ablations import (
    OUT_DIR,
    fit_rs_aci_calibrator,
    load_or_train_stage3_models,
    run_block5_forest_paired_expanded,
)
from flow_worlds import build_trap1_corner_shear, build_trap2_venturi_gate
from stage3_conformal_and_planners import build_trap3_wake_chicane, run_stage3_closed_loop_episode


def _s3_worker(job: tuple) -> tuple[str, str, dict]:
    arm_name, sc_name, w_env, pl, rs, mdl, cal_t, sh, use_pr, sd = job
    ep = run_stage3_closed_loop_episode(
        w_env, pl, rs, ag_model=mdl, calibrator_template=cal_t,
        enable_cbf_shield=sh, use_probe_wind=use_pr, max_time_s=16.0, seed=sd,
    )
    return arm_name, sc_name, {
        "success": ep["success"],
        "collided": ep["collided"],
        "timed_out": ep["timed_out"],
        "shield_rate": ep["shield_intervention_rate"],
    }


def run_stage3_hybrid_vs_mppi() -> dict:
    print("[Stage 3] Running 72-episode paired Trap 1-3 + OOD comparison (MPPI vs Trust-Region Hybrid)...")
    models, cal_data = load_or_train_stage3_models(OUT_DIR)
    cal_ag = fit_rs_aci_calibrator(models["ag_fno"], cal_data, target_alpha=0.10)
    cal_cnn = fit_rs_aci_calibrator(models["pure_cnn"], cal_data, target_alpha=0.10)

    scenarios = [
        ("trap1", build_trap1_corner_shear("lbm", (0.5, -7.6), dx=0.20, lbm_steps=1400)),
        ("trap2", build_trap2_venturi_gate("lbm", (5.6, -1.15), dx=0.20, lbm_steps=1400)),
        ("trap3", build_trap3_wake_chicane("lbm", (0.6, -8.0), dx=0.20, lbm_steps=1400)),
        ("trap1_ood", build_trap1_corner_shear("lbm", (0.5, -8.0), dx=0.20, lbm_steps=1400)),
        ("trap2_ood", build_trap2_venturi_gate("lbm", (5.95, -1.20), dx=0.20, lbm_steps=1400)),
        ("trap3_ood", build_trap3_wake_chicane("lbm", (0.8, -8.25), dx=0.20, lbm_steps=1400)),
    ]
    arms = [
        ("mppi_static_esdf_nocbf", "mppi", "static_esdf", None, None, False, False),
        ("mppi_dob_esdf_cbf", "mppi", "dob_wind_esdf", None, None, True, False),
        ("mppi_cnn_probe_rs_aci_cbf", "mppi", "pure_cnn", models["pure_cnn"], cal_cnn, True, True),
        ("mppi_agfno_probe_rs_aci_cbf", "mppi", "ag_fno", models["ag_fno"], cal_ag, True, True),
        ("mppi_agfno_oracle_rs_aci_cbf", "mppi", "ag_fno", models["ag_fno"], cal_ag, True, False),
        ("nmpc_static_esdf_nocbf", "nmpc", "static_esdf", None, None, False, False),
        ("nmpc_dob_esdf_cbf", "nmpc", "dob_wind_esdf", None, None, True, False),
        ("nmpc_cnn_probe_rs_aci_cbf", "nmpc", "pure_cnn", models["pure_cnn"], cal_cnn, True, True),
        ("nmpc_agfno_probe_rs_aci_cbf", "nmpc", "ag_fno", models["ag_fno"], cal_ag, True, True),
        ("nmpc_agfno_oracle_rs_aci_cbf", "nmpc", "ag_fno", models["ag_fno"], cal_ag, True, False),
        ("hybrid_dob_esdf_cbf", "hybrid", "dob_wind_esdf", None, None, True, False),
        ("hybrid_cnn_probe_rs_aci_cbf", "hybrid", "pure_cnn", models["pure_cnn"], cal_cnn, True, True),
        ("hybrid_agfno_probe_rs_aci_cbf", "hybrid", "ag_fno", models["ag_fno"], cal_ag, True, True),
        ("hybrid_agfno_oracle_rs_aci_cbf", "hybrid", "ag_fno", models["ag_fno"], cal_ag, True, False),
    ]

    existing_s3 = {}
    out_file_existing = OUT_DIR / "upgraded_hybrid_eval.json"
    if out_file_existing.exists():
        prev_d = json.loads(out_file_existing.read_text()).get("stage3_72ep", {})
        for k_prev, v_prev in prev_d.items():
            if not k_prev.startswith("hybrid_"):
                existing_s3[k_prev] = v_prev

    jobs = []
    for arm_name, pl, rs, mdl, cal_t, sh, use_pr in arms:
        if arm_name in existing_s3:
            continue
        for sc_name, w_env in scenarios:
            for sd in range(800, 812):
                jobs.append((arm_name, sc_name, w_env, pl, rs, mdl, cal_t, sh, use_pr, sd))

    res: dict[str, dict[str, list[dict]]] = {a[0]: {s[0]: [] for s in scenarios} for a in arms if a[0] not in existing_s3}
    if jobs:
        with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
            for arm_name, sc_name, d in ex.map(_s3_worker, jobs):
                res[arm_name][sc_name].append(d)

    out = dict(existing_s3)
    for arm_name, *_ in arms:
        if arm_name in out:
            continue
        by_sc = {}
        all_e = []
        for sc_name, _ in scenarios:
            eps = res[arm_name][sc_name]
            all_e.extend(eps)
            by_sc[sc_name] = {
                "n": len(eps),
                "succ_count": int(sum(e["success"] for e in eps)),
                "coll_count": int(sum(e["collided"] for e in eps)),
                "timeout_count": int(sum(e["timed_out"] for e in eps)),
                "succ_rate": round(float(np.mean([e["success"] for e in eps])), 4),
                "coll_rate": round(float(np.mean([e["collided"] for e in eps])), 4),
                "timeout_rate": round(float(np.mean([e["timed_out"] for e in eps])), 4),
            }
        out[arm_name] = {
            "by_scenario": by_sc,
            "overall_72": {
                "n": len(all_e),
                "succ_count": int(sum(e["success"] for e in all_e)),
                "coll_count": int(sum(e["collided"] for e in all_e)),
                "timeout_count": int(sum(e["timed_out"] for e in all_e)),
                "succ_rate": round(float(np.mean([e["success"] for e in all_e])), 4),
                "coll_rate": round(float(np.mean([e["collided"] for e in all_e])), 4),
                "timeout_rate": round(float(np.mean([e["timed_out"] for e in all_e])), 4),
                "shield_rate": round(float(np.mean([e["shield_rate"] for e in all_e])), 5),
            },
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    s3_out = run_stage3_hybrid_vs_mppi()
    s4_out = run_block5_forest_paired_expanded()
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {"stage3_72ep": s3_out, "stage4_36ep_forest": s4_out, "elapsed_s": elapsed}
    out_file = OUT_DIR / "upgraded_hybrid_eval.json"
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"\n=== DONE in {elapsed}s -> {out_file} ===")
    print("\n--- Stage 3 (72 ep) ---")
    for k, v in s3_out.items():
        o = v["overall_72"]
        print(f"  {k:34s}: {o['succ_count']:2d}/{o['coll_count']:2d}/{o['timeout_count']:2d}  succ={o['succ_rate']*100:5.2f}%  coll={o['coll_rate']*100:5.2f}%")
    print("\n--- Stage 4 Forest (36 ep) ---")
    for m, v in s4_out["methods"].items():
        bt = v["by_tier"]
        print(
            f"  {m:26s}: {v['succ_count']:2d}/{v['coll_count']:2d}/{v['timeout_count']:2d} ({v['succ_rate']*100:5.2f}%)"
            f" | d60={bt['dense60']['succ_count']}/12 ({bt['dense60']['succ_rate']*100:4.1f}%)"
            f" | d80={bt['dense80']['succ_count']}/12 ({bt['dense80']['succ_rate']*100:4.1f}%)"
            f" | d100={bt['dense100']['succ_count']}/12 ({bt['dense100']['succ_rate']*100:4.1f}%)"
            f" | prog={v['mean_progress_m']:5.2f}m | P50/P99={v['loop_p50_ms']:.1f}/{v['loop_p99_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
