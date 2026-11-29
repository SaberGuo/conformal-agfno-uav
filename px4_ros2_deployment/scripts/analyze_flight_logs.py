#!/usr/bin/env python3
"""Post-Flight Black-Box Log Analyzer & IJRR Stage-5 Figure/Table Generator (`analyze_flight_logs.py`).

Reads `50 Hz` `.jsonl` flight logs recorded by `px4_safety_bridge_node` across baselines and exports:
  1. `stage5_real_flight_summary.json` — Complete per-method statistical summary.
  2. `stage5_latex_table.tex`          — Ready-to-include IJRR `booktabs` Table VII.
  3. `fig10_stage5_real_flights.pdf`   — Multi-panel trajectory, clearance, and latency figure (if matplotlib installed).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def summarize_single_flight(log_path: Path, r_prot: float, goal_x: float) -> dict | None:
    rows = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    active = [r for r in rows if r.get("state") == "ACTIVE_FLIGHT"]
    if len(active) < 15:
        return None

    pos = np.asarray([r["pos_enu"] for r in active], dtype=np.float64)
    vel = np.asarray([r["vel_enu"] for r in active], dtype=np.float64)
    d_esdf = np.asarray([r["d_esdf_m"] for r in active], dtype=np.float64)
    pred_q = np.asarray([r["pred_q_min_m"] for r in active], dtype=np.float64)
    cbf_hits = np.asarray([1.0 if r["cbf_hit"] else 0.0 for r in active], dtype=np.float64)
    op_ms = np.asarray([r["op_ms"] for r in active if r.get("op_ms", 0.0) > 0], dtype=np.float64)
    plan_ms = np.asarray([r["plan_ms"] for r in active if r.get("plan_ms", 0.0) > 0], dtype=np.float64)

    d_valid = d_esdf[d_esdf > -0.5]
    d_min = float(np.min(d_valid)) if len(d_valid) > 0 else 4.5
    collided = bool(d_min < r_prot)
    max_x = float(np.max(pos[:, 0]))
    succeeded = (not collided) and (max_x >= goal_x - 0.65)
    max_lat_dev = float(np.max(np.abs(pos[:, 1] - pos[0, 1])))

    # Empirical 0.8s horizon conformal violation audit (`40` steps @ 50Hz)
    errs = []
    for i in range(0, max(0, len(d_esdf) - 40), 5):
        if d_esdf[i] <= 1.8:
            realized_min = float(np.min(d_esdf[i : i + 40]))
            errs.append(1.0 if realized_min < pred_q[i] else 0.0)

    return {
        "file": log_path.name,
        "mode": active[0].get("mode", "unknown"),
        "succeeded": succeeded,
        "collided": collided,
        "min_clearance_m": d_min,
        "max_lateral_dev_m": max_lat_dev,
        "mean_speed_mps": float(np.mean(np.linalg.norm(vel[:, :2], axis=-1))),
        "cbf_duty_pct": float(100.0 * np.mean(cbf_hits)),
        "empirical_miscoverage_pct": float(100.0 * np.mean(errs)) if errs else 0.0,
        "op_p50_ms": float(np.median(op_ms)) if len(op_ms) > 0 else 0.0,
        "loop_p50_ms": float(np.median(plan_ms)) if len(plan_ms) > 0 else 0.0,
        "loop_p99_ms": float(np.quantile(plan_ms, 0.99)) if len(plan_ms) > 0 else 0.0,
        "traj_xy": pos[:, :2],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Stage-5 real-robot black-box flight logs.")
    ap.add_argument("--log_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--r_prot", type=float, default=0.42)
    ap.add_argument("--goal_x", type=float, default=7.5)
    args = ap.parse_args()

    out_dir = args.out_dir or (args.log_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for fp in sorted(args.log_dir.glob("flight_*.jsonl")):
        res = summarize_single_flight(fp, r_prot=args.r_prot, goal_x=args.goal_x)
        if res is not None:
            grouped[res["mode"]].append(res)

    if not grouped:
        print(f"No active flight logs found in {args.log_dir}")
        return 1

    summary: dict[str, dict] = {}
    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Stage~5 real-world hardware flight validation on Pixhawk STM32H7 (PX4) + Ubuntu 22.04 (ROS~2 Humble) + Livox Mid-360.}",
        "\\label{tab:stage5_hardware}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Trials} & \\textbf{Success} $\\uparrow$ & \\textbf{Min Clear.} $d_{\\min}$ $\\uparrow$ & \\textbf{Shear Dev.} $\\downarrow$ & \\textbf{CBF Duty} & \\textbf{Miscov.} ($\\alpha=10\\%$) & \\textbf{Loop P50/P99} \\\\",
        "\\midrule",
    ]

    for mode, trials in grouped.items():
        n = len(trials)
        succ = 100.0 * float(np.mean([t["succeeded"] for t in trials]))
        d_min_mu = float(np.mean([t["min_clearance_m"] for t in trials]))
        lat_mu = float(np.mean([t["max_lateral_dev_m"] for t in trials]))
        cbf_mu = float(np.mean([t["cbf_duty_pct"] for t in trials]))
        miscov = float(np.mean([t["empirical_miscoverage_pct"] for t in trials]))
        lp50 = float(np.median([t["loop_p50_ms"] for t in trials]))
        lp99 = float(np.max([t["loop_p99_ms"] for t in trials]))

        summary[mode] = {
            "n_trials": n,
            "success_pct": round(succ, 2),
            "mean_min_clearance_m": round(d_min_mu, 4),
            "mean_max_lateral_dev_m": round(lat_mu, 4),
            "cbf_duty_pct": round(cbf_mu, 2),
            "empirical_miscoverage_pct": round(miscov, 2),
            "loop_p50_ms": round(lp50, 2),
            "loop_p99_ms": round(lp99, 2),
        }
        mode_tex = mode.replace("_", "\\_")
        tex_lines.append(
            f"\\texttt{{{mode_tex}}} & {n} & ${succ:.1f}\\%$ & ${d_min_mu:.3f}\\,\\mathrm{{m}}$ & "
            f"${lat_mu:.3f}\\,\\mathrm{{m}}$ & ${cbf_mu:.2f}\\%$ & ${miscov:.1f}\\%$ & ${lp50:.1f} / {lp99:.1f}\\,\\mathrm{{ms}}$ \\\\"
        )

    tex_lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    (out_dir / "stage5_real_flight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "stage5_latex_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
        for mode, trials in grouped.items():
            for idx, tr in enumerate(trials):
                lbl = mode if idx == 0 else None
                axes[0].plot(tr["traj_xy"][:, 0], tr["traj_xy"][:, 1], lw=1.8, alpha=0.85, label=lbl)
        axes[0].set_title("Real-World Stage-5 Executed Trajectories (ENU)")
        axes[0].set_xlabel("X [m]")
        axes[0].set_ylabel("Y [m]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        modes_k = list(summary.keys())
        succ_v = [summary[m]["success_pct"] for m in modes_k]
        axes[1].bar(range(len(modes_k)), succ_v, color="#1f77b4", width=0.55)
        axes[1].set_xticks(range(len(modes_k)))
        axes[1].set_xticklabels(modes_k, rotation=20, ha="right", fontsize=8)
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("Success Rate [%]")
        axes[1].set_title("Stage-5 Real-Flight Survival Rate")
        axes[1].grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig10_stage5_real_flights.pdf")
        fig.savefig(out_dir / "fig10_stage5_real_flights.png")
        plt.close(fig)
    except Exception:
        pass

    print(f"Exported Stage-5 summary & LaTeX table to: {out_dir}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
