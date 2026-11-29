"""Generate Stage-2 architectural ablation & mechanism figures:
  - `fig4_stage2_aperture_gate_and_bifurcation.png`: Medial-aperture gate visualization,
    cautious (1.1 m/s) vs fast (2.7 m/s) narrow-gate bifurcation maps, speed-bifurcation
    S-curve, and 3-resolution (`0.35m / 0.20m / 0.10m`) transfer comparison.
  - `fig5_stage2_closed_loop_and_conformal_ablation.png`: Closed-loop Trap 2 gate+splitter
    trajectories, Trap 1 OOD gust trajectories, and 12-seed Success & Collision bar charts
    (including Split+Online Conformal and Anemometer-Free Probe-Wind).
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


def make_fig4_mechanism_and_bifurcation() -> Path:
    sr = np.load(RES_DIR / "stage2_superres_fields.npz")
    s2 = json.loads((RES_DIR / "stage2_summary.json").read_text())

    fig, axes = plt.subplots(2, 4, figsize=(18.0, 7.6), constrained_layout=True)

    xs = sr["trap2_cautious_xs"]
    ys = sr["trap2_cautious_ys"]
    occ = sr["trap2_cautious_occ"]
    ext = [xs[0], xs[-1], ys[0], ys[-1]]

    # (0, 0): Learned Spectral Gate Map `g_eff` on Trap 2 (showing suppression along narrow gate ridge!)
    ax = axes[0, 0]
    gmap = np.where(occ, np.nan, sr["trap2_cautious_gate_map"])
    im_g = ax.imshow(gmap, origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=0.85, aspect="auto")
    _draw_obstacles(ax, xs, ys, occ)
    ax.set_xlim(3.0, 12.5)
    ax.set_ylim(-3.2, 3.2)
    ax.set_ylabel("y (m)")
    ax.set_title("A. Learned Spectral Gate g_ap(ξ) [Suppresses Wall Blur]")
    fig.colorbar(im_g, ax=ax, fraction=0.046, pad=0.03)

    # (0, 1)..(0, 3): Cautious 1.1 m/s GT vs Additive FNO vs AG-FNO (Zero-Shot 2x Super-Res)
    row0_maps = [
        ("trap2_cautious_gt_q15", "B. Ground Truth q15 (Cautious v=1.1 m/s)"),
        ("trap2_cautious_pred_additive_fno", "C. Unmasked Additive FNO (Blurs Gate!)"),
        ("trap2_cautious_pred_ag_fno", "D. AG-FNO [Ours] (Preserves Open Gate!)"),
    ]
    for col, (key, title) in enumerate(row0_maps, start=1):
        ax = axes[0, col]
        arr = np.where(occ, np.nan, sr[key])
        im = ax.imshow(arr, origin="lower", extent=ext, cmap="RdYlGn", vmin=0.0, vmax=1.5, aspect="auto")
        ax.contour(xs, ys, sr[key], levels=[R_PROT], colors=["#b30000"], linewidths=1.6)
        if key != "trap2_cautious_gt_q15":
            ax.contour(xs, ys, sr["trap2_cautious_gt_q15"], levels=[R_PROT], colors=["black"], linestyles=":", linewidths=1.0)
        _draw_obstacles(ax, xs, ys, occ)
        ax.set_xlim(3.0, 12.5)
        ax.set_ylim(-3.2, 3.2)
        ax.set_title(title)
        if col == 3:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="q15 (m)")

    # (1, 0) & (1, 1): High-speed 2.7 m/s GT vs AG-FNO (showing dynamic throat closure at high speed!)
    for col, (key, title) in enumerate([
        ("trap2_fast_gt_q15", "E. Ground Truth q15 (Fast Rush v=2.7 m/s)"),
        ("trap2_fast_pred_ag_fno", "F. AG-FNO [Ours] (Closes Gate at v=2.7 m/s!)"),
    ]):
        ax = axes[1, col]
        arr = np.where(occ, np.nan, sr[key])
        im2 = ax.imshow(arr, origin="lower", extent=ext, cmap="RdYlGn", vmin=0.0, vmax=1.5, aspect="auto")
        ax.contour(xs, ys, sr[key], levels=[R_PROT], colors=["#b30000"], linewidths=1.6)
        _draw_obstacles(ax, xs, ys, occ)
        ax.set_xlim(3.0, 12.5)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("x (m)")
        if col == 0:
            ax.set_ylabel("y (m)")
        ax.set_title(title)

    # (1, 2): Narrow-Gate Speed-Bifurcation S-Curve
    ax = axes[1, 2]
    bif = s2["testA_narrow_gate_speed_bifurcation"]
    spds = bif["speeds_mps"]
    c_dict = bif["throat_peak_q15_m"]
    styles = [
        ("ground_truth", "-o", 2.4, "Ground Truth (17D Rollout)"),
        ("static_esdf", "--", 1.4, "Static ESDF (Optimistic)"),
        ("isotropic_esdf", "-.", 1.4, "Isotropic ESDF (Deadlocked)"),
        ("vanilla_fno", ":^", 1.5, "Vanilla FNO"),
        ("additive_fno", ":s", 1.6, "Additive FNO (Gate-0)"),
        ("pure_cnn", "-d", 1.5, "Pure Local CNN"),
        ("ag_fno", "-*", 2.4, "AG-FNO (Stage-2 Ours)"),
    ]
    colors_b = {
        "ground_truth": "#111111",
        "static_esdf": "#7f7f7f",
        "isotropic_esdf": "#984ea3",
        "vanilla_fno": "#e6ab02",
        "additive_fno": "#d95f02",
        "pure_cnn": "#377eb8",
        "ag_fno": "#1b9e77",
    }
    for k_name, mk, lw, lbl in styles:
        ax.plot(spds, c_dict[k_name], mk, color=colors_b[k_name], lw=lw, label=lbl, markersize=5.5)
    ax.axhline(R_PROT, color="#d7191c", ls="--", lw=1.3, label="Safety Limit r_prot = 0.42m")
    ax.set_xlabel("Gate Approach Speed v_x (m/s)")
    ax.set_ylabel("Peak Throat q15 Clearance (m)")
    ax.set_title("G. Narrow 1.50m Gate Speed-Bifurcation Curve")
    ax.set_ylim(0.0, 0.82)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=7.3)

    # (1, 3): Multi-Resolution Transfer (`0.35m` Coarse, `0.20m` Native, `0.10m` 2x Super-Res) Average Focus MAE
    ax = axes[1, 3]
    mr = s2["testB_multiresolution_transfer"]
    res_keys = [("coarse_0p35", "Coarse 0.35m\n(Zero-Shot)"), ("native_0p20", "Native 0.20m\n(Train Grid)"), ("superres_0p10", "Super-Res 0.10m\n(Zero-Shot 2x)")]
    arch_list = [
        ("pure_cnn", "Pure CNN", "#377eb8"),
        ("vanilla_fno", "Vanilla FNO", "#e6ab02"),
        ("additive_fno", "Additive FNO", "#d95f02"),
        ("ag_fno", "AG-FNO (Ours)", "#1b9e77"),
    ]
    x_r = np.arange(len(res_keys))
    wb = 0.19
    for idx_a, (a_key, a_lbl, a_col) in enumerate(arch_list):
        vals = []
        for rk, _ in res_keys:
            # Average focus MAE across Trap 1, Trap 2 Cautious, and Trap 2 Fast
            m_avg = np.mean([mr[rk][sc][a_key]["focus_mae_m"] for sc in ("trap1", "trap2_cautious", "trap2_fast")])
            vals.append(m_avg)
        ax.bar(x_r + (idx_a - 1.5) * wb, vals, wb, label=a_lbl, color=a_col)
    ax.set_xticks(x_r)
    ax.set_xticklabels([rl for _, rl in res_keys])
    ax.set_ylabel("Mean Focus-Zone q15 MAE (m) ↓")
    ax.set_title("H. Cross-Resolution Zero-Shot Transfer (33k Params)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    out_path = FIG_DIR / "fig4_stage2_aperture_gate_and_bifurcation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig5_closed_loop_stage2() -> Path:
    cl_tr = np.load(RES_DIR / "stage2_closedloop_trajs.npz")
    s2 = json.loads((RES_DIR / "stage2_summary.json").read_text())
    cl_sum = s2["testC_closed_loop_12seeds"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), constrained_layout=True)

    traj_styles = [
        ("static_esdf", "#7f7f7f", "--", 1.5, "Static ESDF"),
        ("dob_wind_esdf", "#ff7f00", "-.", 1.6, "Reactive-DOB + ESDF"),
        ("additive_fno", "#d95f02", ":", 1.8, "Additive FNO (Gate-0)"),
        ("pure_cnn", "#377eb8", "-", 1.7, "Pure Local CNN"),
        ("ag_fno_split_aci", "#1b9e77", "-", 2.6, "AG-FNO + Split/ACI (Ours)"),
        ("ag_fno_probe_wind", "#006d2c", "--", 2.1, "AG-FNO + Probe Wind (No w_inf)"),
    ]

    # Panel A: Trap 2 Narrow Gate + Splitter Closed-Loop Trajectories
    ax = axes[0, 0]
    xs2, ys2, occ2, w2 = cl_tr["t2_xs"], cl_tr["t2_ys"], cl_tr["t2_occ"], cl_tr["t2_wind"]
    ext2 = [xs2[0], xs2[-1], ys2[0], ys2[-1]]
    ax.imshow(np.where(occ2, np.nan, np.linalg.norm(w2, axis=-1)), origin="lower", extent=ext2, cmap="Blues", vmin=0, vmax=9.0, alpha=0.55, aspect="auto")
    ax.streamplot(xs2, ys2, w2[..., 0], w2[..., 1], color="#6baed6", density=0.75, linewidth=0.65, arrowsize=0.7)
    _draw_obstacles(ax, xs2, ys2, occ2)
    for key, col, ls, lw, lbl in traj_styles:
        tr = cl_tr[f"trap2_{key}_xy"]
        es = cl_tr[f"trap2_{key}_esdf"]
        ax.plot(tr[:, 0], tr[:, 1], ls=ls, color=col, lw=lw, label=lbl, zorder=7)
        if es[-1] < R_PROT:
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker="X", s=85, color="#d7191c", edgecolor="white", zorder=9)
    ax.scatter([1.4], [0.10], marker="o", s=55, color="black", zorder=10)
    ax.scatter([12.2], [0.55], marker="*", s=135, color="gold", edgecolor="black", zorder=10)
    ax.set_xlim(0.5, 13.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("A. Trap 2 Closed-Loop: Threading 1.50m Venturi Gate & Dodging Splitter")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=7.6)

    # Panel B: Trap 1 Corner Shear (-7.6 m/s) Closed-Loop Trajectories (100% Success of AG-FNO & Probe-Wind!)
    ax = axes[0, 1]
    xs1, ys1, occ1, w1 = cl_tr["t1_xs"], cl_tr["t1_ys"], cl_tr["t1_occ"], cl_tr["t1_wind"]
    ext1 = [xs1[0], xs1[-1], ys1[0], ys1[-1]]
    ax.imshow(np.where(occ1, np.nan, np.linalg.norm(w1, axis=-1)), origin="lower", extent=ext1, cmap="Blues", vmin=0, vmax=9.0, alpha=0.55, aspect="auto")
    ax.streamplot(xs1, ys1, w1[..., 0], w1[..., 1], color="#6baed6", density=0.75, linewidth=0.65, arrowsize=0.7)
    _draw_obstacles(ax, xs1, ys1, occ1)
    for key, col, ls, lw, lbl in traj_styles:
        tr = cl_tr[f"trap1_{key}_xy"]
        es = cl_tr[f"trap1_{key}_esdf"]
        ax.plot(tr[:, 0], tr[:, 1], ls=ls, color=col, lw=lw, label=lbl, zorder=7)
        if es[-1] < R_PROT:
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker="X", s=85, color="#d7191c", edgecolor="white", zorder=9)
    ax.scatter([1.6], [-0.20], marker="o", s=55, color="black", zorder=10)
    ax.scatter([11.8], [-0.10], marker="*", s=135, color="gold", edgecolor="black", zorder=10)
    ax.set_xlim(0.5, 13.0)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("B. Trap 1 Closed-Loop (-7.6 m/s Shear): 100% Success of AG-FNO & Probe-Wind")

    # Panels C & D: 12-Seed Closed-Loop Success Rate (%) and Collision Rate (%)
    bar_methods = [
        ("static_esdf", "Static\nESDF"),
        ("dob_wind_esdf", "Reactive\nDOB+ESDF"),
        ("vanilla_fno", "Vanilla\nFNO"),
        ("additive_fno", "Additive\nFNO (G0)"),
        ("pure_cnn", "Pure\nCNN"),
        ("ag_fno", "AG-FNO\n(Raw)"),
        ("ag_fno_split_aci", "AG-FNO\n+Split/ACI"),
        ("ag_fno_probe_wind", "AG-FNO\n+ProbeWind"),
    ]
    x_b = np.arange(len(bar_methods))
    w_b = 0.25

    for p_idx, (metric_key, y_lbl, p_title) in enumerate([
        ("success_rate", "Success Rate (%) [12 Seeds] ↑", "C. Closed-Loop Navigation Success Rate Across All Scenarios"),
        ("collision_rate", "Collision Rate (%) [12 Seeds] ↓", "D. Closed-Loop Collision Rate Across All Scenarios"),
    ]):
        ax = axes[1, p_idx]
        v_t1 = [100.0 * cl_sum["trap1"][m][metric_key] for m, _ in bar_methods]
        v_t2 = [100.0 * cl_sum["trap2"][m][metric_key] for m, _ in bar_methods]
        v_ood = [100.0 * cl_sum["trap1_ood_9p8mps"][m][metric_key] for m, _ in bar_methods]
        ax.bar(x_b - w_b, v_t1, w_b, label="Trap 1 (Corner Shear -7.6 m/s)", color="#4daf4a")
        ax.bar(x_b, v_t2, w_b, label="Trap 2 (Narrow 1.50m Venturi Gate)", color="#377eb8")
        ax.bar(x_b + w_b, v_ood, w_b, label="Trap 1 OOD Gust (-9.8 m/s)", color="#e41a1c")
        ax.set_xticks(x_b)
        ax.set_xticklabels([lbl for _, lbl in bar_methods], fontsize=8.0)
        ax.set_ylim(0, 110)
        ax.set_ylabel(y_lbl)
        ax.set_title(p_title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left" if metric_key == "success_rate" else "upper right", fontsize=7.8)

    out_path = FIG_DIR / "fig5_stage2_closed_loop_and_conformal_ablation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style_rc()
    p4 = make_fig4_mechanism_and_bifurcation()
    p5 = make_fig5_closed_loop_stage2()
    print("Generated Stage-2 figures:")
    print(" -", p4)
    print(" -", p5)


if __name__ == "__main__":
    main()
