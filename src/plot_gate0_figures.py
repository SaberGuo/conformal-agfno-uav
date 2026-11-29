"""Generate publication-quality IJRR Gate-0 validation figures from saved
Experiment 1 and Experiment 2 `.npz` / `.json` results.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
R_PROT = 0.42


def _style_rc() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 180,
    })


def _draw_obstacles(ax, xs: np.ndarray, ys: np.ndarray, occ: np.ndarray) -> None:
    obs_rgba = np.zeros((*occ.shape, 4), dtype=np.float64)
    obs_rgba[occ] = [0.16, 0.19, 0.23, 0.96]
    extent = [xs[0] - 0.5 * (xs[1] - xs[0]), xs[-1] + 0.5 * (xs[1] - xs[0]),
              ys[0] - 0.5 * (ys[1] - ys[0]), ys[-1] + 0.5 * (ys[1] - ys[0])]
    ax.imshow(obs_rgba, origin="lower", extent=extent, zorder=5, aspect="auto")


def make_fig1_exp1_deformation() -> Path:
    t1 = np.load(RES_DIR / "exp1_trap1_fields.npz")
    t2 = np.load(RES_DIR / "exp1_trap2_fields.npz")

    fig, axes = plt.subplots(2, 5, figsize=(18.5, 6.8), constrained_layout=True)

    # --- Row 0: Trap 1 ---
    xs, ys, occ = t1["xs"], t1["ys"], t1["occ"]
    ext = [xs[0], xs[-1], ys[0], ys[-1]]
    w_t1 = t1["corner_shear_wind_mean"]
    w_spd1 = np.linalg.norm(w_t1, axis=-1)

    ax = axes[0, 0]
    im_w = ax.imshow(np.where(occ, np.nan, w_spd1), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=9.0, aspect="auto")
    ax.streamplot(xs, ys, w_t1[..., 0], w_t1[..., 1], color="#1b3b5f", density=0.85, linewidth=0.75, arrowsize=0.8)
    _draw_obstacles(ax, xs, ys, occ)
    ax.set_title("Trap 1: LBM Wind Shadow & Shear (m/s)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im_w, ax=ax, fraction=0.046, pad=0.03)

    t1_panels = [
        ("calm_q15_dmin", "Calm (0 m/s) q15(d_min)"),
        ("headwind_q15_dmin", "Headwind (-6.8 m/s) q15(d_min)"),
        ("corner_shear_q15_dmin", "Corner Shear (-7.8 m/s) q15(d_min)"),
    ]
    for col, (key, title) in enumerate(t1_panels, start=1):
        ax = axes[0, col]
        fld = np.where(occ, np.nan, t1[key])
        im_c = ax.imshow(fld, origin="lower", extent=ext, cmap="RdYlGn", vmin=0.0, vmax=1.8, aspect="auto")
        ax.contour(xs, ys, t1[key], levels=[R_PROT], colors=["#b30000"], linewidths=1.5)
        ax.contour(xs, ys, t1["static_brake_dmin"], levels=[R_PROT], colors=["white"], linestyles="--", linewidths=1.0)
        _draw_obstacles(ax, xs, ys, occ)
        ax.set_title(title)
        if col == 3:
            fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03, label="q15 clearance (m)")

    ax = axes[0, 4]
    sp1 = np.where(occ, np.nan, t1["q15_wind_spread"])
    im_s1 = ax.imshow(sp1, origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=0.95, aspect="auto")
    _draw_obstacles(ax, xs, ys, occ)
    ax.set_title("Trap 1: Cross-Wind |Δq15| Spread (m)")
    fig.colorbar(im_s1, ax=ax, fraction=0.046, pad=0.03)

    # --- Row 1: Trap 2 ---
    xs2, ys2, occ2 = t2["xs"], t2["ys"], t2["occ"]
    ext2 = [xs2[0], xs2[-1], ys2[0], ys2[-1]]
    w_t2 = t2["venturi_oblique_wind_mean"]
    w_spd2 = np.linalg.norm(w_t2, axis=-1)

    ax = axes[1, 0]
    im_w2 = ax.imshow(np.where(occ2, np.nan, w_spd2), origin="lower", extent=ext2, cmap="Blues", vmin=0, vmax=9.0, aspect="auto")
    ax.streamplot(xs2, ys2, w_t2[..., 0], w_t2[..., 1], color="#1b3b5f", density=0.85, linewidth=0.75, arrowsize=0.8)
    _draw_obstacles(ax, xs2, ys2, occ2)
    ax.set_title("Trap 2: LBM Narrow Venturi Jet (m/s)")
    ax.set_ylabel("y (m)")
    ax.set_xlabel("x (m)")
    fig.colorbar(im_w2, ax=ax, fraction=0.046, pad=0.03)

    t2_panels = [
        ("calm_q15_dmin", "Calm (0 m/s) q15(d_min)"),
        ("headwind_q15_dmin", "Headwind (-6.8 m/s) q15(d_min)"),
        ("venturi_oblique_q15_dmin", "Venturi Tailwind (+6.8,-1.5) q15"),
    ]
    for col, (key, title) in enumerate(t2_panels, start=1):
        ax = axes[1, col]
        fld2 = np.where(occ2, np.nan, t2[key])
        im_c2 = ax.imshow(fld2, origin="lower", extent=ext2, cmap="RdYlGn", vmin=0.0, vmax=1.8, aspect="auto")
        ax.contour(xs2, ys2, t2[key], levels=[R_PROT], colors=["#b30000"], linewidths=1.5)
        ax.contour(xs2, ys2, t2["static_brake_dmin"], levels=[R_PROT], colors=["white"], linestyles="--", linewidths=1.0)
        _draw_obstacles(ax, xs2, ys2, occ2)
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        if col == 3:
            fig.colorbar(im_c2, ax=ax, fraction=0.046, pad=0.03, label="q15 clearance (m)")

    # Bottom-right panel: Iso-ESDF binned collision probability curves (proving ESDF non-uniqueness!)
    ax = axes[1, 4]
    xx1, yy1 = np.meshgrid(xs, ys, indexing="xy")
    fmask1 = (~occ) & (xx1 >= 4.6) & (xx1 <= 8.0) & (yy1 >= -1.2) & (yy1 <= 0.55)
    bins = np.linspace(0.42, 1.80, 9)
    centers = 0.5 * (bins[:-1] + bins[1:])

    def binned_pcoll(esdf_arr, pcoll_arr, msk):
        vals = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            sel = msk & (esdf_arr >= b0) & (esdf_arr < b1)
            vals.append(float(np.mean(pcoll_arr[sel])) if np.any(sel) else np.nan)
        return np.array(vals)

    ax.plot(centers, binned_pcoll(t1["esdf"], t1["headwind_coll_prob"], fmask1), "o--", color="#2b83ba", label="Trap1 Headwind")
    ax.plot(centers, binned_pcoll(t1["esdf"], t1["calm_coll_prob"], fmask1), "s-", color="#555555", label="Trap1 Calm")
    ax.plot(centers, binned_pcoll(t1["esdf"], t1["corner_shear_coll_prob"], fmask1), "^-", color="#d7191c", lw=2.0, label="Trap1 Corner Shear")
    ax.axvline(R_PROT, color="black", ls=":", lw=1.0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Static Geometric ESDF d_ESDF (m)")
    ax.set_ylabel("True Closed-Loop P(collision)")
    ax.set_title("Iso-ESDF Risk Divergence (Focus Zone)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    out_path = FIG_DIR / "fig1_exp1_four_winds_clearance_deformation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2_superres_predictors() -> Path:
    ol1 = np.load(RES_DIR / "exp2_openloop_trap1_010.npz")
    ol2 = np.load(RES_DIR / "exp2_openloop_trap2_010.npz")

    cols = [
        ("gt_q15", "Ground-Truth 17D Rollout q15"),
        ("pred_static_esdf", "Static Kinematic ESDF"),
        ("pred_isotropic_esdf", "Isotropic Wind-Inflated ESDF"),
        ("pred_dob_wind_esdf", "Reactive-DOB Wind-Shifted ESDF"),
        ("pred_pure_cnn", "Pure Local CNN (Zero-Shot 2x)"),
        ("pred_local_fno", "Local+Spectral FNO (Zero-Shot 2x)"),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(20.5, 6.4), constrained_layout=True)

    for row, (data, row_lbl) in enumerate([(ol1, "Trap 1 (Corner Shear)"), (ol2, "Trap 2 (Venturi Gate)")]):
        xs, ys, occ = data["xs"], data["ys"], data["occ"]
        ext = [xs[0], xs[-1], ys[0], ys[-1]]
        for col, (key, title) in enumerate(cols):
            ax = axes[row, col]
            arr = np.where(occ, np.nan, data[key])
            im = ax.imshow(arr, origin="lower", extent=ext, cmap="RdYlGn", vmin=0.0, vmax=1.7, aspect="auto")
            # Red contour: predicted unsafe boundary (q15 = R_PROT); Black dotted: GT unsafe boundary
            ax.contour(xs, ys, data[key], levels=[R_PROT], colors=["#b30000"], linewidths=1.5)
            if key != "gt_q15":
                ax.contour(xs, ys, data["gt_q15"], levels=[R_PROT], colors=["black"], linestyles=":", linewidths=1.0)
            _draw_obstacles(ax, xs, ys, occ)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"{row_lbl}\ny (m)")
            if row == 1:
                ax.set_xlabel("x (m)")
            if col == 5:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="q15 (m)")

    out_path = FIG_DIR / "fig2_exp2_predictor_comparison_superres.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_closed_loop_and_conformal() -> Path:
    cl = np.load(RES_DIR / "exp2_closedloop_trajs.npz")
    exp2 = json.loads((RES_DIR / "exp2_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), constrained_layout=True)

    palette = {
        "static_esdf": ("#7f7f7f", "--", "Static ESDF"),
        "isotropic_esdf": ("#984ea3", "-.", "Isotropic Wind-Inflated ESDF"),
        "dob_wind_esdf": ("#ff7f00", "-", "Reactive-DOB Wind-Shifted ESDF"),
        "freestream_wind_esdf": ("#a65628", ":", "Freestream Wind-Shifted ESDF"),
        "pure_cnn": ("#377eb8", "-", "Pure Local CNN"),
        "local_fno_conformal": ("#1b9e77", "-", "Local+Spectral FNO + Conformal (Ours)"),
    }

    # Panel A: Trap 1 Closed-Loop Trajectories
    ax = axes[0, 0]
    xs1, ys1, occ1 = cl["t1_xs"], cl["t1_ys"], cl["t1_occ"]
    ext1 = [xs1[0], xs1[-1], ys1[0], ys1[-1]]
    w1 = cl["t1_wind"]
    ax.imshow(np.where(occ1, np.nan, np.linalg.norm(w1, axis=-1)), origin="lower", extent=ext1, cmap="Blues", vmin=0, vmax=9.0, alpha=0.55, aspect="auto")
    ax.streamplot(xs1, ys1, w1[..., 0], w1[..., 1], color="#6baed6", density=0.75, linewidth=0.65, arrowsize=0.7)
    _draw_obstacles(ax, xs1, ys1, occ1)
    for m_key, (col, ls, lbl) in palette.items():
        tr = cl[f"t1_{m_key}_xy"]
        lw = 2.5 if "fno" in m_key else 1.6
        ax.plot(tr[:, 0], tr[:, 1], ls=ls, color=col, lw=lw, label=lbl, zorder=7)
        if cl[f"t1_{m_key}_esdf"][-1] < R_PROT:
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker="X", s=85, color="#d7191c", edgecolor="white", zorder=9)
    ax.scatter([1.6], [-0.15], marker="o", s=55, color="black", zorder=10)
    ax.scatter([11.8], [-0.20], marker="*", s=130, color="gold", edgecolor="black", zorder=10)
    ax.set_xlim(0.5, 13.0)
    ax.set_ylim(-3.2, 3.2)
    ax.set_title("A. Trap 1 Closed-Loop Flight: Corner Shear Pre-Compensation")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower left", framealpha=0.92)

    # Panel B: Trap 2 Closed-Loop Trajectories
    ax = axes[0, 1]
    xs2, ys2, occ2 = cl["t2_xs"], cl["t2_ys"], cl["t2_occ"]
    ext2 = [xs2[0], xs2[-1], ys2[0], ys2[-1]]
    w2 = cl["t2_wind"]
    ax.imshow(np.where(occ2, np.nan, np.linalg.norm(w2, axis=-1)), origin="lower", extent=ext2, cmap="Blues", vmin=0, vmax=9.0, alpha=0.55, aspect="auto")
    ax.streamplot(xs2, ys2, w2[..., 0], w2[..., 1], color="#6baed6", density=0.75, linewidth=0.65, arrowsize=0.7)
    _draw_obstacles(ax, xs2, ys2, occ2)
    for m_key, (col, ls, lbl) in palette.items():
        tr = cl[f"t2_{m_key}_xy"]
        lw = 2.5 if "fno" in m_key else 1.6
        ax.plot(tr[:, 0], tr[:, 1], ls=ls, color=col, lw=lw, label=lbl, zorder=7)
        if cl[f"t2_{m_key}_esdf"][-1] < R_PROT:
            ax.scatter([tr[-1, 0]], [tr[-1, 1]], marker="X", s=85, color="#d7191c", edgecolor="white", zorder=9)
    ax.scatter([1.4], [0.15], marker="o", s=55, color="black", zorder=10)
    ax.scatter([12.0], [0.65], marker="*", s=130, color="gold", edgecolor="black", zorder=10)
    ax.set_xlim(0.5, 13.0)
    ax.set_ylim(-3.2, 3.2)
    ax.set_title("B. Trap 2 Closed-Loop Flight: Narrow 1.50m Venturi Gate + Splitter")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # Panel C: Spatial Causal Lag Diagnostic on Trap 1 (Reactive DOB vs True Wind + Clearance)
    ax = axes[1, 0]
    dt = 0.02
    t_dob = np.arange(len(cl["t1_dob_wind_esdf_esdf"])) * dt
    t_fno = np.arange(len(cl["t1_local_fno_conformal_esdf"])) * dt
    w_true_dob = np.linalg.norm(cl["t1_dob_wind_esdf_wind_true"], axis=-1)
    w_est_dob = np.linalg.norm(cl["t1_dob_wind_esdf_wind_dob"], axis=-1)

    ax2 = ax.twinx()
    l1 = ax.plot(t_dob, cl["t1_dob_wind_esdf_esdf"], color="#ff7f00", lw=2.0, label="Clearance: Reactive-DOB ESDF")
    l2 = ax.plot(t_fno, cl["t1_local_fno_conformal_esdf"], color="#1b9e77", lw=2.2, label="Clearance: Local+FNO+Conformal")
    l3 = ax.axhline(R_PROT, color="#d7191c", ls="--", lw=1.3, label="Collision Radius r_prot = 0.42 m")
    l4 = ax2.plot(t_dob, w_true_dob, color="#1f78b4", ls=":", lw=1.5, label="True Wind Speed |w(x_t)| (DOB run)")
    l5 = ax2.plot(t_dob, w_est_dob, color="#6a3d9a", ls="-.", lw=1.5, label="Onboard DOB Wind |w_hat(t)| (Lag!)")

    ax.set_xlabel("Flight Time (s)")
    ax.set_ylabel("Geometric Obstacle Clearance d_ESDF (m)")
    ax2.set_ylabel("Wind Speed (m/s)", color="#1f78b4")
    ax.set_ylim(0.0, 2.5)
    ax2.set_ylim(0.0, 10.5)
    ax.grid(True, alpha=0.28)
    ax.set_title("C. Causal Lag Audit: Why Reactive Onboard Wind Sensing Crashes at Shear Exit")
    lines = l1 + l2 + [l3] + l4 + l5
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.8)

    # Panel D: Trap 1 Collision Rate vs Success Rate & Super-Res False-Safe Miss Rate
    ax = axes[1, 1]
    cl_sum = exp2["closed_loop_12seeds"]
    ol_sr = exp2["open_loop_zeroshot_superres_dx010"]
    method_order = [
        ("static_esdf", "Static\nESDF"),
        ("isotropic_esdf", "Isotropic\nInflated"),
        ("dob_wind_esdf", "Reactive\nDOB+ESDF"),
        ("freestream_wind_esdf", "Freestream\nEllip-ESDF"),
        ("pure_cnn", "Pure CNN\n(33.8k)"),
        ("local_fno", "Local+FNO\n(32.4k)"),
    ]
    x_pos = np.arange(len(method_order))
    width_b = 0.26
    coll_t1 = [100.0 * cl_sum["trap1_corner_shear"][m]["collision_rate"] for m, _ in method_order]
    fn_t1_sr = [100.0 * ol_sr["trap1_corner_shear"][m]["focus_false_safe_miss_rate"] for m, _ in method_order]
    fn_t2_sr = [100.0 * ol_sr["trap2_venturi_gate"][m]["focus_false_safe_miss_rate"] for m, _ in method_order]

    ax.bar(x_pos - width_b, coll_t1, width_b, label="Trap 1 Closed-Loop Collision Rate (%)", color="#d7191c")
    ax.bar(x_pos, fn_t1_sr, width_b, label="Trap 1 2x Super-Res False-Safe Miss (%)", color="#fdae61")
    ax.bar(x_pos + width_b, fn_t2_sr, width_b, label="Trap 2 2x Super-Res False-Safe Miss (%)", color="#2b83ba")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in method_order])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Failure / Miss Rate (%) [Lower is Better]")
    ax.set_title("D. Closed-Loop Collision & Zero-Shot 2x Super-Res False-Safe Miss Rates")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    out_path = FIG_DIR / "fig3_exp2_closed_loop_trajectories_and_conformal.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style_rc()
    p1 = make_fig1_exp1_deformation()
    p2 = make_fig2_superres_predictors()
    p3 = make_fig3_closed_loop_and_conformal()
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(" -", p)


if __name__ == "__main__":
    main()
