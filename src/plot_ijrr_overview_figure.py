"""Generate Publication-Grade IJRR Figure 1 (`fig0_system_overview.pdf` and `.png`) at 1:1 Print Scale:
Designed at exact IJRR two-column textwidth (`17.4 cm`) so 8pt-9.5pt LaTeX fonts suffer ZERO downscaling!
  Top Row (a): Physical Motivation (Non-Local Aerodynamic Clearance Erosion + Conceptual Contrast)
  Bottom Row (b): Clean, Logic-Driven 4-Stage Architecture (Zero clutter numbers, large readable typography,
                  explicit operator dataflow & dual closed-loop feedback).
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "paper_ijrr_latex" / "figures" / "overview_assets"
OUT_FIG_1 = ROOT / "figures" / "fig0_system_overview.png"
OUT_FIG_2 = ROOT / "paper_ijrr_latex" / "figures" / "fig0_system_overview.png"
OUT_PDF = ROOT / "paper_ijrr_latex" / "figures" / "fig0_system_overview.pdf"


def _compute_medial_ridge(esdf: np.ndarray, occ: np.ndarray, dx: float = 0.20) -> np.ndarray:
    """Scale-invariant medial-ridge shock detector kappa_ridge(xi) in [0, 1] via 5-point stencil."""
    p = np.pad(esdf, 1, mode="edge")
    lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * esdf) / max(dx, 1e-6)
    ridge = np.clip(-lap / 1.35, 0.0, 1.0) * np.exp(-np.maximum(0.0, esdf - 0.35) / 0.95)
    return np.where(occ, 0.0, ridge)


def generate_scientific_inlays() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
    })

    t2 = np.load(RES_DIR / "exp1_trap2_fields.npz")
    xs, ys, occ, esdf = t2["xs"], t2["ys"], t2["occ"], t2["esdf"]
    ext = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
    dx = float(xs[1] - xs[0])

    # -------------------------------------------------------------------------
    # 1. Panel (a) Wide Plot (matched aspect ratio for 9.65 cm x 3.76 cm slot)
    # -------------------------------------------------------------------------
    tr3 = np.load(RES_DIR / "stage3_dual_planner_trajs.npz")
    xy_ours_mppi = tr3["mppi_trap2_venturi_s_curve_ag_fno_rs_aci_cbf_xy"]
    xy_ours_nmpc = tr3["nmpc_trap2_venturi_s_curve_ag_fno_rs_aci_cbf_xy"]
    xy_dob = tr3["mppi_trap2_venturi_s_curve_dob_esdf_cbf_xy"]
    start_xy = tr3["trap2_venturi_s_curve_start"]
    goal_xy = tr3["trap2_venturi_s_curve_goal"]

    q_calm = np.where(occ, np.nan, t2["calm_q15_dmin"])
    q_vent = np.where(occ, np.nan, t2["venturi_oblique_q15_dmin"])
    delta_q = np.where(occ, np.nan, np.maximum(0.0, q_calm - q_vent))

    fig, ax = plt.subplots(figsize=(4.50, 1.84), dpi=300)
    im = ax.imshow(delta_q, origin="lower", extent=ext, cmap="YlOrRd", vmin=0.0, vmax=0.88, aspect="auto")

    obs_rgba = np.zeros((*occ.shape, 4))
    obs_rgba[occ] = [0.14, 0.18, 0.24, 0.98]
    ax.imshow(obs_rgba, origin="lower", extent=ext, zorder=5, aspect="auto")

    ax.contour(xs, ys, np.where(occ, -0.2, t2["calm_q15_dmin"]), levels=[0.42],
               colors=["#1d4ed8"], linewidths=1.35, linestyles="--", zorder=6)
    ax.contour(xs, ys, np.where(occ, -0.2, t2["venturi_oblique_q15_dmin"]), levels=[0.42],
               colors=["#b91c1c"], linewidths=1.65, linestyles="-", zorder=7)

    w_v = t2["venturi_oblique_wind_mean"] if "venturi_oblique_wind_mean" in t2.files else tr3["trap2_venturi_s_curve_wind"]
    ax.streamplot(
        xs, ys, w_v[:, :, 0], w_v[:, :, 1],
        color="#475569", linewidth=0.45, density=0.58, arrowsize=0.65, zorder=3,
    )

    ax.plot(xy_ours_mppi[:, 0], xy_ours_mppi[:, 1], "-", color="#047857", lw=1.95, zorder=8,
            label="AG-FNO + MPPI")
    ax.plot(xy_ours_nmpc[:, 0], xy_ours_nmpc[:, 1], "-.", color="#0369a1", lw=1.55, zorder=8,
            label="AG-FNO + NMPC")
    ax.plot(xy_dob[:, 0], xy_dob[:, 1], ":", color="#dc2626", lw=1.85, zorder=8,
            label="Static ESDF + DOB")
    ax.scatter([xy_dob[-1, 0]], [xy_dob[-1, 1]], marker="X", s=55, color="#dc2626",
               edgecolor="white", linewidth=0.7, zorder=10)
    ax.scatter([start_xy[0]], [start_xy[1]], marker="o", s=32, color="#0f172a",
               edgecolor="white", linewidth=0.6, zorder=10)
    ax.scatter([goal_xy[0]], [goal_xy[1]], marker="*", s=92, color="#facc15",
               edgecolor="#0f172a", linewidth=0.65, zorder=11)

    ax.set_xlim(1.2, 12.7)
    ax.set_ylim(-2.85, 2.85)
    ax.set_xlabel(r"$x$ (m)", labelpad=1.2)
    ax.set_ylabel(r"$y$ (m)", labelpad=1.0)

    ax.text(
        6.95, 2.34,
        "Blue -- : Calm Safe Boundary  |  Red — : Venturi Safe Boundary",
        ha="center", va="center", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#94a3b8", lw=0.6, alpha=0.94),
        zorder=12,
    )
    leg = ax.legend(loc="lower left", fontsize=7.4, framealpha=0.96, edgecolor="#cbd5e1",
                    handlelength=1.7, borderpad=0.26, labelspacing=0.18)
    leg.set_zorder(20)

    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.038, pad=0.024)
    cb.set_label(r"Clearance Loss $\Delta q$ (m)", fontsize=8.3, labelpad=3)
    cb.ax.tick_params(labelsize=7.6)
    for sp in ax.spines.values():
        sp.set_linewidth(0.7)
        sp.set_color("#334155")

    fig.savefig(ASSETS_DIR / "panel_a_motivation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. Thumbnails for Stage I, II, III
    # -------------------------------------------------------------------------
    kridge = _compute_medial_ridge(esdf, occ, dx=dx)
    fig, ax = plt.subplots(figsize=(2.0, 0.72), dpi=300)
    blend_geo = np.where(occ, np.nan, 0.55 * np.clip(esdf / 2.2, 0, 1) + 0.85 * kridge)
    ax.imshow(blend_geo, origin="lower", extent=ext, cmap="PuBuGn", vmin=0.0, vmax=1.15, aspect="auto")
    ax.contour(xs, ys, np.where(occ, 0.0, kridge), levels=[0.35], colors=["#f59e0b"], linewidths=0.9)
    ax.imshow(obs_rgba, origin="lower", extent=ext, zorder=5, aspect="auto")
    ax.set_xlim(3.2, 11.8)
    ax.set_ylim(-2.4, 2.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#1e3a5f")
    fig.savefig(ASSETS_DIR / "thumb_esdf_ridge.png", bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    s1 = np.load(RES_DIR / "stage1_probeflow_fields.npz")
    v_xs, v_ys, v_occ = s1["venturi_xs"], s1["venturi_ys"], s1["venturi_occ"]
    v_pred = s1["venturi_pred_wind"]
    v_pts = s1["venturi_probe_pts"]
    v_ext = [float(v_xs[0]), float(v_xs[-1]), float(v_ys[0]), float(v_ys[-1])]
    v_obs = np.zeros((*v_occ.shape, 4))
    v_obs[v_occ] = [0.14, 0.18, 0.24, 0.98]

    fig, ax = plt.subplots(figsize=(2.0, 0.72), dpi=300)
    spd_map = np.where(v_occ, np.nan, np.linalg.norm(v_pred, axis=-1))
    ax.imshow(spd_map, origin="lower", extent=v_ext, cmap="YlGnBu", vmin=1.0, vmax=11.5, aspect="auto")
    ax.streamplot(v_xs, v_ys, v_pred[:, :, 0], v_pred[:, :, 1],
                  color="#0f172a", linewidth=0.45, density=0.52, arrowsize=0.5)
    ax.scatter(v_pts[::2, 0], v_pts[::2, 1], s=5.5, c="#f97316", edgecolors="white", linewidths=0.25, zorder=7)
    ax.imshow(v_obs, origin="lower", extent=v_ext, zorder=6, aspect="auto")
    ax.set_xlim(1.2, 11.6)
    ax.set_ylim(-2.4, 2.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#92400e")
    fig.savefig(ASSETS_DIR / "thumb_probeflow.png", bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    g_ap = 1.0 / (1.0 + np.exp(5.2 * (kridge - 0.34) - 1.6 * np.maximum(0.0, esdf - 0.65)))
    g_ap = np.where(occ, np.nan, g_ap)
    fig, ax = plt.subplots(figsize=(1.35, 0.66), dpi=300)
    ax.imshow(g_ap, origin="lower", extent=ext, cmap="viridis", vmin=0.12, vmax=0.98, aspect="auto")
    ax.imshow(obs_rgba, origin="lower", extent=ext, zorder=5, aspect="auto")
    ax.set_xlim(4.8, 9.2)
    ax.set_ylim(-1.85, 1.85)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#0f766e")
    fig.savefig(ASSETS_DIR / "thumb_gate_gap.png", bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    modes_fields = [
        np.clip(t2["venturi_oblique_q15_dmin"] - 0.11, 0.0, 2.2),
        np.clip(0.55 * t2["calm_q15_dmin"] + 0.45 * t2["venturi_oblique_q15_dmin"] - 0.08, 0.0, 2.2),
        np.clip(0.80 * t2["calm_q15_dmin"] + 0.20 * t2["venturi_oblique_q15_dmin"] - 0.06, 0.0, 2.2),
    ]
    for idx_m, mf in enumerate(modes_fields, start=1):
        fig, ax = plt.subplots(figsize=(1.50, 0.64), dpi=300)
        arr_m = np.where(occ, np.nan, mf)
        ax.imshow(arr_m, origin="lower", extent=ext, cmap="RdYlGn", vmin=0.15, vmax=1.55, aspect="auto")
        ax.contour(xs, ys, np.where(occ, -0.2, mf), levels=[0.42], colors=["#991b1b"], linewidths=0.75)
        ax.imshow(obs_rgba, origin="lower", extent=ext, zorder=5, aspect="auto")
        ax.set_xlim(3.8, 11.6)
        ax.set_ylim(-2.1, 2.1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.7)
            sp.set_color("#312e81")
        fig.savefig(ASSETS_DIR / f"thumb_qcal_mode{idx_m}.png", bbox_inches="tight", pad_inches=0.0)
        plt.close(fig)


# =============================================================================
# Pure 1:1 Scale TikZ Document (Total Width = 17.40 cm = Exact IJRR \textwidth!)
# Every 8pt-9pt font renders at TRUE 8pt-9pt on the printed A4 page!
# =============================================================================
TIKZ_DOCUMENT = r"""\documentclass[tikz,border=1.5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{helvet}
\usepackage{courier}
\usepackage{amsmath,amssymb,bm}
\usepackage{graphicx}
\usetikzlibrary{arrows.meta,positioning,calc}

% Restrained Academic Palette
\definecolor{navyHdr}{HTML}{1B365D}
\definecolor{slateHdr}{HTML}{1E293B}
\definecolor{redFail}{HTML}{991B1B}
\definecolor{redBg}{HTML}{FEF2F2}
\definecolor{grnIdea}{HTML}{065F46}
\definecolor{grnBg}{HTML}{ECFDF5}

\definecolor{stage1Col}{HTML}{1E4E79}
\definecolor{stage1Bg}{HTML}{F4F8FC}
\definecolor{stage1Sub}{HTML}{E6F0FA}
\definecolor{amberCol}{HTML}{9A5B13}
\definecolor{amberSub}{HTML}{FDF3E1}

\definecolor{stage2Col}{HTML}{0D634F}
\definecolor{stage2Bg}{HTML}{F2FAF7}
\definecolor{stage2Sub}{HTML}{E1F4EE}
\definecolor{gateBg}{HTML}{FEF9E7}
\definecolor{gateBorder}{HTML}{B7791F}

\definecolor{stage3Col}{HTML}{433878}
\definecolor{stage3Bg}{HTML}{F6F5FC}
\definecolor{stage3Sub}{HTML}{ECE9FA}

\definecolor{stage4Col}{HTML}{8B2635}
\definecolor{stage4Bg}{HTML}{FCF5F6}
\definecolor{stage4Sub}{HTML}{FADEE2}
\definecolor{cbfCol}{HTML}{9C4221}
\definecolor{cbfBg}{HTML}{FFF5EB}

\definecolor{borderGray}{HTML}{CBD5E1}
\definecolor{busSlate}{HTML}{334155}
\definecolor{fbCol}{HTML}{475569}

\begin{document}
\begin{tikzpicture}[
    x=1cm, y=1cm,
    >= {Stealth[length=2.0mm, width=1.45mm]},
    panelFrame/.style={rounded corners=2pt, draw=slateHdr, line width=0.65pt, fill=white},
    stageLane/.style={rounded corners=2pt, line width=0.55pt},
    stageBanner/.style={rounded corners=1.5pt, minimum height=0.44cm, inner sep=1.5pt, font=\fontsize{7.8}{8.8}\selectfont\bfseries, text=white, align=center},
    moduleBox/.style={rounded corners=1.6pt, draw=busSlate, line width=0.5pt, fill=white},
    subBox/.style={rounded corners=1.4pt, line width=0.48pt, fill=white, align=center},
    opCircle/.style={circle, draw=stage2Col, line width=0.6pt, fill=white, inner sep=0pt, minimum size=0.36cm, font=\fontsize{8.2}{8.6}\selectfont\bfseries},
    busLine/.style={->, line width=0.75pt, color=busSlate},
    sigTag/.style={fill=white, draw=borderGray, line width=0.4pt, rounded corners=1.2pt, inner xsep=3pt, inner ysep=1.4pt, font=\fontsize{7.2}{8.2}\selectfont, text=slateHdr}
]

% =========================================================================
% TOP ROW: PANEL (a) PHYSICAL MOTIVATION & CORE PARADIGM SHIFT (y: 6.72..11.16)
% =========================================================================
\draw[panelFrame] (0.0, 6.72) rectangle (17.40, 11.16);
\fill[navyHdr, rounded corners=1.5pt] (0.02, 10.68) rectangle (17.38, 11.14);
\node[text=white, font=\fontsize{8.5}{9.6}\selectfont\bfseries] at (8.70, 10.91)
  {(a) Physical Motivation: Non-Local Clearance Erosion Over Fixed Geometry \& Core Paradigm Shift};

% Left side of (a): Real LBM Clearance Erosion Plot (fits cleanly inside y = 6.80..10.58)
\node[inner sep=0pt] at (5.02, 8.69)
  {\includegraphics[width=9.68cm, height=3.76cm, keepaspectratio]{panel_a_motivation.pdf}};

% Right side of (a): Clean Two-Box Conceptual Contrast (x: 10.05..17.22)
\draw[rounded corners=1.8pt, draw=redFail!75, line width=0.55pt, fill=redBg] (10.05, 8.92) rectangle (17.22, 10.50);
\node[anchor=north west, font=\fontsize{8.1}{9.3}\selectfont\bfseries, text=redFail] at (10.22, 10.40)
  {Why Decoupled ESDF + DOB Fails:};
\node[anchor=north west, align=left, font=\fontsize{7.6}{9.2}\selectfont, text=slateHdr] at (10.22, 9.95)
  {1. Static $\bm{d}_{\mathrm{ESDF}}$ ignores Venturi margin erosion.\\
   2. Causal \texttt{DOB} senses shear \emph{after} exit ($\to$ Crash).};

\draw[rounded corners=1.8pt, draw=grnIdea!80, line width=0.55pt, fill=grnBg] (10.05, 6.88) rectangle (17.22, 8.72);
\node[anchor=north west, font=\fontsize{8.1}{9.3}\selectfont\bfseries, text=grnIdea] at (10.22, 8.62)
  {Core Idea: Calibrated Clearance Operator};
\node[anchor=north west, align=left, font=\fontsize{7.6}{9.2}\selectfont, text=slateHdr] at (10.22, 8.17)
  {1. Infer ahead flow from exposed drag history.\\
   2. Map geometry, flow \& action into a calibrated\\
      dynamic clearance field for any planner.};

% =========================================================================
% BOTTOM ROW: PANEL (b) 4-STAGE LOGIC ARCHITECTURE (y: 0.00..6.52, Width = 17.40 cm)
% =========================================================================
\draw[panelFrame] (0.0, 0.00) rectangle (17.40, 6.52);
\fill[slateHdr, rounded corners=1.5pt] (0.02, 6.04) rectangle (17.38, 6.50);
\node[text=white, font=\fontsize{8.6}{9.8}\selectfont\bfseries] at (8.70, 6.27)
  {(b) Proposed Anemometer-Free Conformal Aperture-Gated Neural Operator (\texttt{AG-FNO}) Architecture};

% -------------------------------------------------------------------------
% STAGE I: SENSING & PROBEFLOW (x: 0.16..3.96, width = 3.80 cm)
% -------------------------------------------------------------------------
\draw[stageLane, draw=stage1Col!65, fill=stage1Bg] (0.16, 0.72) rectangle (3.96, 5.90);
\node[stageBanner, fill=stage1Col, minimum width=3.76cm] at (2.06, 5.66)
  {I. Sensing \& \texttt{ProbeFlow}};

% Card I-A: Occluded LiDAR Geometry
\draw[moduleBox, draw=stage1Col!85] (0.28, 3.42) rectangle (3.84, 5.32);
\fill[stage1Sub] (0.30, 4.94) rectangle (3.82, 5.30);
\node[font=\fontsize{7.7}{8.7}\selectfont\bfseries, text=stage1Col] at (2.06, 5.12)
  {Occluded LiDAR Geometry};
\node[align=center, font=\fontsize{7.3}{8.5}\selectfont, text=slateHdr] at (2.06, 4.58)
  {Perceived Distance $d_{\mathrm{ESDF}}^{\mathrm{obs}}$\\
   \& Medial Shock Ridge $\kappa_{\mathrm{ridge}}$};
\node[inner sep=0pt] at (2.06, 3.82)
  {\includegraphics[width=3.10cm, height=0.68cm]{thumb_esdf_ridge.png}};

% Card I-B: Proprioceptive ProbeFlow
\draw[moduleBox, draw=amberCol!85] (0.28, 0.84) rectangle (3.84, 3.24);
\fill[amberSub] (0.30, 2.86) rectangle (3.82, 3.22);
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=amberCol] at (2.06, 3.04)
  {Proprioceptive \texttt{ProbeFlow}};
\node[align=center, font=\fontsize{7.3}{8.5}\selectfont, text=slateHdr] at (2.06, 2.34)
  {Flight Drag Residuals\\
   $\to$ Wake-Debiased Ahead\\
   Flow Completion $\widehat{\bm{W}}(\bm{\xi})$};
\node[inner sep=0pt] at (2.06, 1.28)
  {\includegraphics[width=3.10cm, height=0.72cm]{thumb_probeflow.png}};

% -------------------------------------------------------------------------
% STAGE II: APERTURE-GATED FNO (x: 4.38..9.06, width = 4.68 cm)
% -------------------------------------------------------------------------
\draw[stageLane, draw=stage2Col!65, fill=stage2Bg] (4.38, 0.72) rectangle (9.06, 5.90);
\node[stageBanner, fill=stage2Col, minimum width=4.64cm] at (6.72, 5.66)
  {II. Aperture-Gated Operator (\texttt{AG-FNO})};

% Lifting Block
\draw[moduleBox, draw=stage2Col!85] (4.50, 4.46) rectangle (8.94, 5.32);
\fill[stage2Sub] (4.52, 4.96) rectangle (8.92, 5.30);
\node[font=\fontsize{7.7}{8.7}\selectfont\bfseries, text=stage2Col] at (6.72, 5.13)
  {Equivariant Incidence Lifting};
\node[font=\fontsize{7.3}{8.4}\selectfont, text=slateHdr] at (6.72, 4.69)
  {Wall-Normal Action \& Flow Incidence};

% Dashed Dual-Branch Core
\draw[rounded corners=1.8pt, dashed, draw=stage2Col!80, line width=0.55pt, fill=white!80]
  (4.50, 1.66) rectangle (8.94, 4.26);

% Left Branch: Local Conv
\draw[subBox, draw=stage2Col!85, fill=stage2Sub!55] (4.58, 2.48) rectangle (6.16, 3.96);
\node[align=center, font=\fontsize{7.3}{8.5}\selectfont, text=slateHdr] at (5.37, 3.22)
  {\textbf{Local Branch}\\
   Sharp Wall\\
   Boundaries};

% Right Branch Top: Masked Spectral
\draw[subBox, draw=stage2Col!85, fill=stage2Sub!55] (6.28, 3.30) rectangle (8.84, 4.06);
\node[align=center, font=\fontsize{7.3}{8.4}\selectfont, text=slateHdr] at (7.56, 3.68)
  {\textbf{Masked Spectral}\\
   Non-Local Wake FFT};

% Aperture Gate + Mini Thumbnail
\draw[subBox, draw=gateBorder, fill=gateBg] (6.28, 2.12) rectangle (8.24, 3.12);
\node[font=\fontsize{6.5}{7.5}\selectfont\bfseries, text=amberCol] at (7.26, 2.94)
  {Aperture Gate $g_{\mathrm{ap}}$};
\node[inner sep=0pt] at (7.26, 2.47)
  {\includegraphics[width=1.48cm, height=0.54cm]{thumb_gate_gap.png}};

% Operator Nodes: Mul & Add
\node[opCircle, draw=gateBorder, text=amberCol] (opMul) at (8.60, 2.62) {$\otimes$};
\node[opCircle] (opAdd) at (6.72, 1.90) {$\oplus$};

% Internal Wires in Stage II
\coordinate (splitH) at (6.72, 4.18);
\draw[-, line width=0.7pt, color=stage2Col] (6.72, 4.46) -- (splitH);
\draw[->, line width=0.7pt, color=stage2Col] (splitH) -| (5.37, 3.96);
\draw[->, line width=0.7pt, color=stage2Col] (splitH) -| (7.56, 4.06);
\draw[->, line width=0.7pt, color=stage2Col] (8.60, 3.30) -- (opMul.north);
\draw[->, line width=0.7pt, color=gateBorder] (8.24, 2.62) -- (opMul.west);
\draw[->, line width=0.7pt, color=stage2Col] (5.37, 2.48) |- (opAdd.west);
\draw[->, line width=0.7pt, color=stage2Col] (opMul.south) |- (opAdd.east);

% Quantile Output Block
\draw[moduleBox, draw=stage2Col!85] (4.50, 0.84) rectangle (8.94, 1.48);
\node[align=center, font=\fontsize{7.4}{8.5}\selectfont, text=slateHdr] at (6.72, 1.16)
  {\textbf{\textcolor{stage2Col}{Quantile Clearance Head}} $\widehat{Q}_{\mathrm{raw}}$};
\draw[->, line width=0.75pt, color=stage2Col] (opAdd.south) -- (6.72, 1.48);

% -------------------------------------------------------------------------
% STAGE III: RS-ACI & C^1 FIELD (x: 9.48..13.24, width = 3.76 cm)
% Planar zero-crossing layout: RS-ACI (bottom) -> (-) -> C^1 Field (top)
% -------------------------------------------------------------------------
\draw[stageLane, draw=stage3Col!65, fill=stage3Bg] (9.48, 0.72) rectangle (13.24, 5.90);
\node[stageBanner, fill=stage3Col, minimum width=3.72cm] at (11.36, 5.66)
  {III. \texttt{RS-ACI} \& Basis Field};

% Card III-A (Top): Piecewise-Smooth Velocity-Basis Field
\draw[moduleBox, draw=stage3Col!85] (9.60, 3.40) rectangle (13.12, 5.32);
\fill[stage3Sub] (9.62, 4.96) rectangle (13.10, 5.30);
\node[font=\fontsize{7.6}{8.6}\selectfont\bfseries, text=stage3Col] at (11.36, 5.13)
  {Velocity-Basis Field};

\node[draw=stage3Col!70, fill=white, inner sep=0.5pt] at (11.58, 4.62)
  {\includegraphics[width=1.58cm, height=0.46cm]{thumb_qcal_mode3.png}};
\node[draw=stage3Col!85, fill=white, inner sep=0.5pt] at (11.36, 4.52)
  {\includegraphics[width=1.58cm, height=0.46cm]{thumb_qcal_mode2.png}};
\node[draw=stage3Col, fill=white, inner sep=0.5pt] at (11.14, 4.42)
  {\includegraphics[width=1.58cm, height=0.46cm]{thumb_qcal_mode1.png}};

\node[align=center, font=\fontsize{7.2}{8.3}\selectfont, text=slateHdr] at (11.36, 3.79)
  {Calibrated $\hat{q}_{\mathrm{cal}}(\bm{p}, \bm{u})$\\
   \& Subgrads $(\nabla_{\bm{p}}\tilde{q}_{\mathrm{base}},\,\nabla_{\bm{u}}\tilde{q}_{\mathrm{base}})$};

% Subtraction Node (Calibrates Raw Quantile minus Conformal Margin)
\node[opCircle, draw=stage3Col, text=stage3Col, minimum size=0.34cm] (opSub) at (11.36, 2.98) {$\ominus$};
\draw[->, line width=0.7pt, color=stage3Col] (opSub.north) -- (11.36, 3.40);

% Card III-B (Bottom): Regime-Stratified RS-ACI
\draw[moduleBox, draw=stage3Col!85] (9.60, 0.84) rectangle (13.12, 2.56);
\fill[stage3Sub] (9.62, 2.20) rectangle (13.10, 2.54);
\node[font=\fontsize{7.6}{8.6}\selectfont\bfseries, text=stage3Col] at (11.36, 2.37)
  {Unclipped \texttt{RS-ACI}};
\node[align=center, font=\fontsize{7.2}{8.3}\selectfont, text=slateHdr] at (11.36, 1.52)
  {\textbf{Split Regime Prior} $q_0(c)$\\
   \textit{(Pre-Feedback $t \le L$)}\\[1.5pt]
   \textbf{Online Adaptation} $\delta q_t$\\
   \textit{(Unclipped OOD Tracking)}};
\draw[->, line width=0.7pt, color=stage3Col] (11.36, 2.56) -- (opSub.south);

% -------------------------------------------------------------------------
% STAGE IV: DUAL PLANNERS & SAFETY SHIELD (x: 13.66..17.24, width = 3.58 cm)
% -------------------------------------------------------------------------
\draw[stageLane, draw=stage4Col!65, fill=stage4Bg] (13.66, 0.72) rectangle (17.24, 5.90);
\node[stageBanner, fill=stage4Col, minimum width=3.54cm] at (15.45, 5.66)
  {IV. Planning \& Control};

% Card IV-A: Planner-Agnostic Synthesis
\draw[moduleBox, draw=stage4Col!85] (13.78, 2.66) rectangle (17.12, 5.32);
\fill[stage4Sub] (13.80, 4.94) rectangle (17.10, 5.30);
\node[font=\fontsize{7.7}{8.7}\selectfont\bfseries, text=stage4Col] at (15.45, 5.12)
  {Plug-and-Play Planners};

\draw[subBox, draw=stage4Col!55] (13.90, 4.30) rectangle (17.00, 4.84);
\node[font=\fontsize{7.4}{8.4}\selectfont, text=slateHdr] at (15.45, 4.57)
  {\textbf{Sampling \texttt{MPPI}} \textit{(Rollouts)}};

\draw[subBox, draw=stage4Col!55] (13.90, 3.60) rectangle (17.00, 4.14);
\node[font=\fontsize{7.4}{8.4}\selectfont, text=slateHdr] at (15.45, 3.87)
  {\textbf{Subgrad.\ \texttt{NMPC}} \textit{(Adjoint)}};

\draw[subBox, draw=stage4Col!55] (13.90, 2.86) rectangle (17.00, 3.42);
\node[align=center, font=\fontsize{7.4}{8.4}\selectfont, text=slateHdr] at (15.45, 3.14)
  {\textbf{\texttt{Hybrid}} \textit{(Homotopy)}};

% Card IV-B: Thin Emergency CBF + Plant
\draw[moduleBox, draw=cbfCol!85, fill=cbfBg] (13.78, 0.84) rectangle (17.12, 2.24);
\node[align=center, font=\fontsize{7.4}{8.6}\selectfont, text=slateHdr] at (15.45, 1.54)
  {\textbf{\textcolor{cbfCol}{Kinematic Thin-\texttt{CBF} Filter}}\\
   $\downarrow$\\
   \textbf{Quadrotor $SE(3)$ + \texttt{DOB}}};

\draw[->, line width=0.75pt, color=stage4Col] (15.45, 2.66) -- (15.45, 2.24);

% =========================================================================
% INTER-STAGE ORTHOGONAL FLOW ARROWS (ZERO WIRE CROSSINGS)
% =========================================================================
% Stage I -> Stage II
\draw[busLine, color=stage1Col] (3.84, 4.88) -- (4.50, 4.88);
\draw[busLine, color=amberCol] (3.84, 2.04) -- (4.16, 2.04) |- (4.50, 4.68);

% Stage II -> Stage III Subtraction Node
\draw[busLine, color=stage2Col] (8.94, 1.16) -- (9.26, 1.16) |- (opSub.west);

% Stage III -> Stage IV Planners
\draw[-, line width=0.8pt, color=stage3Col] (13.12, 4.36) -- (13.46, 4.36);
\draw[-, line width=0.8pt, color=stage3Col] (13.46, 3.14) -- (13.46, 4.57);
\draw[->, line width=0.75pt, color=stage3Col] (13.46, 4.57) -- (13.90, 4.57);
\draw[->, line width=0.75pt, color=stage3Col] (13.46, 3.87) -- (13.90, 3.87);
\draw[->, line width=0.75pt, color=stage3Col] (13.46, 3.14) -- (13.90, 3.14);

% =========================================================================
% BOTTOM CLOSED-LOOP FEEDBACK BUS (y = 0.30, Symmetrical & Crossing-Free)
% =========================================================================
\coordinate (fbStart) at (15.45, 0.84);
\coordinate (fbRailR) at (15.45, 0.30);
\coordinate (fbTapACI) at (11.36, 0.30);
\coordinate (fbRailL) at (2.06, 0.30);

\draw[-, line width=0.75pt, dashed, color=fbCol] (fbStart) -- (fbRailR) -- (fbRailL);
\draw[->, line width=0.75pt, dashed, color=stage3Col] (fbTapACI) -- (11.36, 0.84);
\draw[->, line width=0.75pt, dashed, color=amberCol] (fbRailL) -- (2.06, 0.84);

\node[sigTag, draw=stage3Col!45] at (13.42, 0.30)
  {Causal Perceived $d_{\min}^{\mathrm{obs}} \to$ \texttt{RS-ACI}};
\node[sigTag, draw=amberCol!50] at (6.70, 0.30)
  {Closed-Loop Flight Drag Residuals $\to$ \texttt{ProbeFlow}};

\end{tikzpicture}
\end{document}
"""


def compile_tikz_overview() -> None:
    tex_path = ASSETS_DIR / "fig0_system_overview.tex"
    tex_path.write_text(TIKZ_DOCUMENT, encoding="utf-8")

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=str(ASSETS_DIR),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    compiled_pdf = ASSETS_DIR / "fig0_system_overview.pdf"
    shutil.copy2(compiled_pdf, OUT_PDF)

    subprocess.run(
        ["sips", "-s", "format", "png", "-Z", "2800", str(OUT_PDF), "--out", str(OUT_FIG_1)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    shutil.copy2(OUT_FIG_1, OUT_FIG_2)
    print("Compiled 1:1 vector PDF:", OUT_PDF)
    print("Exported hi-res PNG:", OUT_FIG_1)


def main() -> None:
    generate_scientific_inlays()
    compile_tikz_overview()


if __name__ == "__main__":
    main()
