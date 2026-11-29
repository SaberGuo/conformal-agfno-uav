"""Generate Stage-1 (Gate 1) & Stage-4 (Gate 4) publication-grade figures:
  - `fig8_stage1_probeflow_blind_corner_inversion.png`: Anemometer-free `3.0 s` trajectory wind-probe
    buffer + occluded LiDAR ahead flow completion (`ProbeFlowOperatorNet`) on unseen blind-corner shear
    and Venturi gate worlds, verifying Gate 1 (`MAE < 1.2 m/s`, `CosSim > 0.82`).
  - `fig9_stage4_longrange_46m_livox_sitl.png`: `46.5 m` certified `g31_dense60 / dense80 / dense100`
    streaming `10 Hz` Livox Mid-360 + D2Q9-LES LBM canopy flow trajectories, multi-tier paired
    Success/Collision statistics (with 95% CIs), and Agility-Safety Pareto Frontier!
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
R_PROT = 0.42


def _style_rc() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 180,
    })


def _draw_obstacles(ax, xs: np.ndarray, ys: np.ndarray, occ: np.ndarray) -> None:
    obs_rgba = np.zeros((*occ.shape, 4), dtype=np.float64)
    obs_rgba[occ] = [0.16, 0.19, 0.23, 0.96]
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    ext = [xs[0] - 0.5 * dx, xs[-1] + 0.5 * dx, ys[0] - 0.5 * dy, ys[-1] + 0.5 * dy]
    ax.imshow(obs_rgba, origin="lower", extent=ext, zorder=5, aspect="auto")


def make_fig8_stage1_probeflow() -> Path:
    js = json.loads((RES_DIR / "stage1_and_stage4_summary.json").read_text())
    s1 = js["stage1_gate1_probeflow_evaluation"]
    vis = np.load(RES_DIR / "stage1_probeflow_fields.npz")

    fig, axes = plt.subplots(2, 3, figsize=(17.8, 8.8), constrained_layout=True)

    # Panel A & B: Blind-Corner GT LBM Flow vs Anemometer-Free ProbeFlow Prediction
    xs_c, ys_c, occ_c = vis["corner_xs"], vis["corner_ys"], vis["corner_occ"]
    gt_c, pr_c = vis["corner_gt_wind"], vis["corner_pred_wind"]
    p_pts, p_ws, s_xy = vis["corner_probe_pts"], vis["corner_probe_ws"], vis["corner_sensor_xy"]
    ext_c = [xs_c[0], xs_c[-1], ys_c[0], ys_c[-1]]

    for col_i, (w_field, title) in enumerate([
        (gt_c, "A. Ground-Truth LBM Wind |W(ξ)| + 3s Trajectory Probes"),
        (pr_c, "B. ProbeFlow Operator [Ours] Ahead Prediction (Zero w_inf!)"),
    ]):
        ax = axes[0, col_i]
        spd = np.where(occ_c, np.nan, np.linalg.norm(w_field, axis=-1))
        im = ax.imshow(spd, origin="lower", extent=ext_c, cmap="YlGnBu", vmin=0.0, vmax=9.5, aspect="auto")
        ax.streamplot(xs_c, ys_c, w_field[..., 0], w_field[..., 1], color="#2b8cbe", density=0.72, linewidth=0.65, arrowsize=0.7)
        _draw_obstacles(ax, xs_c, ys_c, occ_c)
        ax.plot(p_pts[:, 0], p_pts[:, 1], "-o", color="#d95f02", lw=1.8, markersize=3.2, label="Past 3.0s Probe Path", zorder=8)
        if col_i == 0:
            ax.quiver(p_pts[::4, 0], p_pts[::4, 1], p_ws[::4, 0], p_ws[::4, 1], color="#e31a1c", scale=38.0, width=0.005, zorder=9, label="Inverted w_probe")
        ax.scatter([s_xy[0]], [s_xy[1]], marker="^", s=95, color="#1b9e77", edgecolor="black", zorder=10, label="Current Drone Pose (In Calm Alley)")
        ax.axvline(5.95, color="#b30000", ls="--", lw=1.2)
        ax.set_xlim(0.4, 11.5)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        if col_i == 0:
            ax.legend(loc="lower left", fontsize=7.3, framealpha=0.92)
        else:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="|W| (m/s)")

    # Panel C: Venturi Narrow-Gate Centerline Speedup Profile (GT vs ProbeFlow vs Naive Probe)
    ax = axes[0, 2]
    xs_v, ys_v, occ_v = vis["venturi_xs"], vis["venturi_ys"], vis["venturi_occ"]
    gt_v, pr_v = vis["venturi_gt_wind"], vis["venturi_pred_wind"]
    s_v = vis["venturi_sensor_xy"]
    iy_mid = int(np.argmin(np.abs(ys_v - 0.0)))
    gt_line = np.linalg.norm(gt_v[iy_mid], axis=-1)
    pr_line = np.linalg.norm(pr_v[iy_mid], axis=-1)
    naive_v = float(np.linalg.norm(np.mean(vis["venturi_probe_ws"], axis=0)))

    ax.axvspan(6.6, 7.4, color="#fee0d2", alpha=0.55, label="1.50m Venturi Gate Throat")
    ax.axvline(float(s_v[0]), color="#636363", ls=":", lw=1.4, label=f"Current Drone x = {s_v[0]:.1f}m")
    ax.plot(xs_v, gt_line, color="#111111", lw=2.4, label="Ground-Truth LBM Speed |W(x, 0)|")
    ax.plot(xs_v, pr_line, "--", color="#1b9e77", lw=2.3, label="ProbeFlow Operator [Ours] (Ahead)")
    ax.axhline(naive_v, color="#d95f02", ls="-.", lw=1.6, label="Uniform Upstream Probe Mean")
    ax.set_xlim(1.0, 12.5)
    ax.set_xlabel("x along Gate Centerline (m)")
    ax.set_ylabel("Wind Speed |W(x, y=0)| (m/s)")
    ax.set_title("C. Anticipating Ahead Venturi Jet Speedup Before Entry")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    # Panels D, E, F: Gate-1 Quantitative Metrics across 12 Held-Out Blind-Corner & Venturi Scenes
    m_order = [
        ("reactive_dob_current", "Reactive DOB\n(Current Pose)", "#e41a1c"),
        ("naive_probe_mean", "Naive 3s\nProbe Mean", "#fd8d3c"),
        ("wake_debiased_prior", "Wake-Debiased\nAmbient Prior", "#377eb8"),
        ("probeflow_operator_ours", "ProbeFlow\nOperator (Ours)", "#1b9e77"),
    ]
    xm = np.arange(len(m_order))
    cols = [c for _, _, c in m_order]
    lbls = [l for _, l, _ in m_order]

    # Panel D: Ahead Wind Speed MAE (< 1.2 m/s Gate 1)
    ax = axes[1, 0]
    v_mae = [s1[k]["ahead_speed_mae_mps"] for k, _, _ in m_order]
    bars = ax.bar(xm, v_mae, width=0.52, color=cols, edgecolor="#222222", lw=0.8)
    ax.axhline(1.20, color="#b30000", ls="--", lw=1.5, label="Gate-1 Limit (< 1.20 m/s)")
    for r, v in zip(bars, v_mae):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(lbls)
    ax.set_ylim(0.0, max(v_mae) * 1.22)
    ax.set_ylabel("Ahead Blind-Zone Speed MAE (m/s) ↓")
    ax.set_title("D. Gate-1 Audit: Unseen Ahead Wind Speed MAE")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    # Panel E: Ahead Wind Direction Cosine Similarity (> 0.82 Gate 1)
    ax = axes[1, 1]
    v_cos = [s1[k]["ahead_direction_cosine_sim"] for k, _, _ in m_order]
    bars = ax.bar(xm, v_cos, width=0.52, color=cols, edgecolor="#222222", lw=0.8)
    ax.axhline(0.82, color="#b30000", ls="--", lw=1.5, label="Gate-1 Limit (> 0.82)")
    for r, v in zip(bars, v_cos):
        ax.text(r.get_x() + r.get_width() / 2, max(v, 0.0) + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(lbls)
    ax.set_ylim(min(0.0, min(v_cos) - 0.1), 1.12)
    ax.set_ylabel("Ahead Wind Direction Cosine Sim ↑")
    ax.set_title("E. Gate-1 Audit: Unseen Ahead Wind Direction Cosine")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right")

    # Panel F: Ahead 2D Vector End-Point Error (EPE, m/s)
    ax = axes[1, 2]
    v_epe = [s1[k]["ahead_vector_epe_mps"] for k, _, _ in m_order]
    bars = ax.bar(xm, v_epe, width=0.52, color=cols, edgecolor="#222222", lw=0.8)
    for r, v in zip(bars, v_epe):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.14, f"{v:.2f} m/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(lbls)
    ax.set_ylim(0.0, max(v_epe) * 1.22)
    ax.set_ylabel("2D Wind Vector End-Point Error (m/s) ↓")
    ax.set_title("F. Full Spatial Vector EPE in Ahead Shear/Venturi Zones")
    ax.grid(True, axis="y", alpha=0.3)

    out_path = FIG_DIR / "fig8_stage1_probeflow_blind_corner_inversion.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig9_stage4_longrange_46m() -> Path:
    js = json.loads((RES_DIR / "stage1_and_stage4_summary.json").read_text())
    s4 = js["stage4_gate4_46m_longrange_sitl"]
    tr = np.load(RES_DIR / "stage4_longrange_46m_trajs.npz")

    fig, axes = plt.subplots(2, 2, figsize=(18.2, 9.6), constrained_layout=True)

    traj_styles = [
        ("ego_planner", "#e41a1c", "--", 1.6, "EGO-Planner (Static ESDF B-Spline)"),
        ("fast_planner", "#984ea3", "-.", 1.6, "FAST-Planner (Kinodynamic Primitives)"),
        ("dob_wind_mppi", "#ff7f00", ":", 1.8, "Reactive DOB + Wind-ESDF + MPPI"),
        ("pure_cnn_hybrid", "#377eb8", "--", 1.8, "Pure CNN + ProbeWind + Hybrid"),
        ("ag_fno_hybrid_ours", "#1b9e77", "-", 2.6, "AG-FNO + ProbeWind + RS-ACI + Hybrid [Ours]"),
    ]

    # Panels A & B: 46.5m Trajectories on g31_dense60 and g31_dense100
    for col_i, (tier, title) in enumerate([
        ("dense60", "A. 46.5 m Certified Arena g31_dense60 (60 3D Pillars/Columns + Non-Uniform LBM Wind)"),
        ("dense100", "B. 46.5 m Certified Arena g31_dense100 (100 3D Pillars/Columns + Streaming 10 Hz Livox)"),
    ]):
        ax = axes[0, col_i]
        xs, ys, occ, w = tr[f"{tier}_xs"], tr[f"{tier}_ys"], tr[f"{tier}_occ"], tr[f"{tier}_wind"]
        dy_g = float(ys[1] - ys[0])
        n_pad_lo = 10
        ys_ext = np.concatenate([ys[0] - np.arange(n_pad_lo, 0, -1) * dy_g, ys])
        occ_ext = np.pad(occ, ((n_pad_lo, 0), (0, 0)), mode="constant", constant_values=False)
        w_ext = np.pad(w, ((n_pad_lo, 0), (0, 0), (0, 0)), mode="edge")
        ext = [xs[0], xs[-1], ys_ext[0], ys_ext[-1]]
        ax.imshow(
            np.where(occ_ext, np.nan, np.linalg.norm(w_ext, axis=-1)),
            origin="lower", extent=ext, cmap="Blues", vmin=0.0, vmax=10.5, alpha=0.52, aspect="auto",
        )
        _draw_obstacles(ax, xs, ys, occ)
        for m_key, col, ls, lw, lbl in traj_styles:
            xy = tr[f"{tier}_{m_key}_xy"]
            es = tr[f"{tier}_{m_key}_esdf"]
            ax.plot(xy[:, 0], xy[:, 1], ls=ls, color=col, lw=lw, label=lbl, zorder=7)
            if es[-1] < R_PROT:
                ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker="X", s=85, color="#d7191c", edgecolor="white", zorder=9)
        ax.scatter([0.5], [0.0], marker="o", s=55, color="black", zorder=10)
        ax.scatter([46.5], [0.0], marker="*", s=145, color="gold", edgecolor="black", zorder=10)
        ax.set_xlim(-1.0, 48.2)
        ax.set_ylim(-13.1, 11.5)
        ax.set_xlabel("x (m) [46.5 m Long-Range Corridor]")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        if col_i == 0:
            ax.legend(loc="lower left", fontsize=7.4, framealpha=0.93)

    # Panel C: Paired Multi-Tier Success Rate (%) & Collision Rate (%) across dense60 / dense80 / dense100
    ax = axes[1, 0]
    tiers = [("dense60", "g31_dense60\n(60 Solids / 46.5m)"), ("dense80", "g31_dense80\n(80 Solids / 46.5m)"), ("dense100", "g31_dense100\n(100 Solids / 46.5m)")]
    m_bars = [
        ("ego_planner", "EGO-Planner", "#e41a1c"),
        ("fast_planner", "FAST-Planner", "#984ea3"),
        ("dob_wind_mppi", "DOB+Wind-ESDF", "#ff7f00"),
        ("pure_cnn_hybrid", "Pure CNN", "#377eb8"),
        ("ag_fno_hybrid_ours", "AG-FNO (Ours)", "#1b9e77"),
    ]
    xt = np.arange(len(tiers))
    wb = 0.15
    for idx_m, (mk, mlbl, mcol) in enumerate(m_bars):
        sv = [100.0 * s4["by_density_tier"][tk][mk]["success_rate"] for tk, _ in tiers]
        ax.bar(xt + (idx_m - 2.0) * wb, sv, wb, color=mcol, label=mlbl, edgecolor="#222222", lw=0.5)
    ax.set_xticks(xt)
    ax.set_xticklabels([tl for _, tl in tiers])
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel("46.5 m Closed-Loop Success Rate (%) ↑")
    ax.set_title("C. Long-Range Success Rate Across 60 / 80 / 100-Obstacle Density Tiers")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)

    # Panel D: Agility-Safety Pareto Frontier (Mean Forward Speed vs Overall 46.5m Success Rate + 95% CI)
    ax = axes[1, 1]
    ov = s4["overall_paired_46m"]
    markers = {"ego_planner": "s", "fast_planner": "^", "dob_wind_mppi": "D", "pure_cnn_hybrid": "o", "ag_fno_hybrid_ours": "*"}
    for mk, mlbl, mcol in m_bars:
        st = ov[mk]
        spd = st["mean_forward_speed_mps"]
        sr = 100.0 * st["success_rate"]
        ci_lo, ci_hi = 100.0 * st["success_ci95"][0], 100.0 * st["success_ci95"][1]
        cr = 100.0 * st["collision_rate"]
        sz = 230 if mk == "ag_fno_hybrid_ours" else 115
        ax.errorbar(
            [spd], [sr],
            yerr=[[max(0.0, sr - ci_lo)], [max(0.0, ci_hi - sr)]],
            fmt=markers[mk], color=mcol, markersize=11 if mk == "ag_fno_hybrid_ours" else 8,
            capsize=4, lw=1.5, label=f"{mlbl} (Coll={cr:.1f}%)", zorder=8,
        )
        is_ours = (mk == "ag_fno_hybrid_ours")
        ax.annotate(
            f"{mlbl}\n({sr:.1f}%, {spd:.2f} m/s)",
            (spd, sr),
            textcoords="offset points",
            xytext=(-12, 12) if is_ours else (8, -8),
            ha="right" if is_ours else "left",
            fontsize=8.0,
            fontweight="bold" if is_ours else "normal",
        )
    ax.set_xlabel("Mean Forward Transit Speed v_x across 46.5m Corridor (m/s) →")
    ax.set_ylabel("Paired 9-World Success Rate (%) [±95% Bootstrap CI] ↑")
    ax.set_ylim(0.0, 82.0)
    ax.set_xlim(0.75, 2.48)
    ax.set_title("D. Gate-4 Agility–Safety Pareto Frontier (Streaming 10Hz Livox + LBM Wind)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    out_path = FIG_DIR / "fig9_stage4_longrange_46m_livox_sitl.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style_rc()
    p8 = make_fig8_stage1_probeflow()
    p9 = make_fig9_stage4_longrange_46m()
    print("Generated Stage-1 & Stage-4 figures:")
    print(" -", p8)
    print(" -", p9)


if __name__ == "__main__":
    main()
