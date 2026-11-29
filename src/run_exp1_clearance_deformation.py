"""Experiment 1 (Gate-0 Dataset 1):
Quantify how identical 3D/2D obstacle geometry produces drastically different
closed-loop minimum swept clearance (`d_min`) and collision probability across
four wind regimes:
  1. Calm (0 m/s)
  2. Headwind (-6.8 m/s)
  3. Tailwind (+6.8 m/s)
  4. Canonical Non-Uniform Trap Flow (LBM Corner Crosswind Shear / Oblique Venturi Jet)

Saves `.npz` field tensors and `results/exp1_summary.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import (
    build_world_from_primitives,
    trap1_primitives,
    trap2_primitives,
)
from quadrotor_plant import R_PROT
from risk_predictors import predict_static_esdf_clearance, rollout_minimum_clearance_grid


def evaluate_scenario_four_winds(
    scenario_key: str,
    boxes: list,
    cylinders: list,
    regimes: dict[str, tuple[str, tuple[float, float]]],
    v0_xy: tuple[float, float],
    vcmd_xy: tuple[float, float],
    focus_box: tuple[float, float, float, float],
    dx: float = 0.15,
    horizon_s: float = 0.90,
    n_mc: int = 8,
) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.time()
    summary: dict = {
        "scenario": scenario_key,
        "dx_m": dx,
        "horizon_s": horizon_s,
        "n_mc": n_mc,
        "v0_xy_mps": list(v0_xy),
        "vcmd_xy_mps": list(vcmd_xy),
        "focus_box_xy": list(focus_box),
        "regimes": {},
    }
    arrays_to_save: dict[str, np.ndarray] = {}

    # Build base geometry once to get grid coordinates
    base_world = build_world_from_primitives(
        name=f"{scenario_key}_calm",
        boxes=boxes,
        cylinders=cylinders,
        w_inf=(0.0, 0.0),
        start_xy=(1.5, 0.0),
        goal_xy=(12.0, 0.0),
        dx=dx,
        flow_mode="calm",
    )
    ny, nx = base_world.shape
    xx, yy = np.meshgrid(base_world.xs, base_world.ys, indexing="xy")
    query_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    free_mask = ~base_world.occ
    focus_mask = (
        free_mask
        & (xx >= focus_box[0])
        & (xx <= focus_box[1])
        & (yy >= focus_box[2])
        & (yy <= focus_box[3])
    )
    # Critical geometric shell where static ESDF claims safe clearance [0.65, 1.35] m (well above r_prot=0.42m)
    iso_shell_mask = free_mask & (base_world.esdf >= 0.65) & (base_world.esdf <= 1.35)
    focus_iso_mask = focus_mask & (base_world.esdf >= 0.55) & (base_world.esdf <= 1.45)

    static_brake_field = predict_static_esdf_clearance(
        base_world.esdf, base_world, np.asarray(v0_xy), horizon_s=horizon_s
    )
    static_unsafe = free_mask & (static_brake_field < R_PROT)

    arrays_to_save["occ"] = base_world.occ
    arrays_to_save["esdf"] = base_world.esdf
    arrays_to_save["xs"] = base_world.xs
    arrays_to_save["ys"] = base_world.ys
    arrays_to_save["static_brake_dmin"] = static_brake_field

    q15_stack = []
    mean_stack = []

    for reg_name, (f_mode, w_vec) in regimes.items():
        w_world = build_world_from_primitives(
            name=f"{scenario_key}_{reg_name}",
            boxes=boxes,
            cylinders=cylinders,
            w_inf=w_vec,
            start_xy=(1.5, 0.0),
            goal_xy=(12.0, 0.0),
            dx=dx,
            flow_mode=f_mode,
            lbm_steps=1600,
        )
        # In Trap 1 corner shear, a drone flying out of the sheltered alley enters the corner
        # trimmed to the UPSTREAM alley wind (~calm), NOT pre-trimmed to the exterior crosswind!
        # Setting trim_to_local_wind=True naturally initializes calm trim inside shadow and local trim elsewhere,
        # while trajectory evolution crosses the shear boundary dynamically!
        out = rollout_minimum_clearance_grid(
            w_world,
            query_xy=query_xy,
            init_vel_xy=np.asarray(v0_xy),
            cmd_vel_xy=np.asarray(vcmd_xy),
            horizon_s=horizon_s,
            n_mc=n_mc,
            trim_to_local_wind=True,
            seed=2026,
        )
        mean_map = out["mean_dmin"].reshape(ny, nx)
        q15_map = out["q15_dmin"].reshape(ny, nx)
        pcoll_map = out["coll_prob"].reshape(ny, nx)
        cvar_map = out["cvar_viol"].reshape(ny, nx)

        q15_stack.append(q15_map)
        mean_stack.append(mean_map)

        arrays_to_save[f"{reg_name}_wind_mean"] = w_world.wind_mean
        arrays_to_save[f"{reg_name}_wind_turb"] = w_world.wind_turb
        arrays_to_save[f"{reg_name}_mean_dmin"] = mean_map
        arrays_to_save[f"{reg_name}_q15_dmin"] = q15_map
        arrays_to_save[f"{reg_name}_coll_prob"] = pcoll_map
        arrays_to_save[f"{reg_name}_cvar_viol"] = cvar_map

        unsafe_reg = free_mask & (q15_map < R_PROT)
        inter = float(np.sum(unsafe_reg & static_unsafe))
        union = float(np.sum(unsafe_reg | static_unsafe))
        iou_vs_static = inter / max(union, 1.0)
        # False-safe miss rate: fraction of truly unsafe cells (q15 < R_PROT) where static kinematic ESDF says safe!
        true_unsafe_cnt = max(int(np.sum(unsafe_reg)), 1)
        static_false_safe_rate = float(np.sum(unsafe_reg & (~static_unsafe))) / true_unsafe_cnt

        cell_area = dx * dx
        summary["regimes"][reg_name] = {
            "flow_mode": f_mode,
            "w_inf_mps": list(w_vec),
            "unsafe_area_m2": round(float(np.sum(unsafe_reg)) * cell_area, 3),
            "iou_with_static_esdf_unsafe": round(iou_vs_static, 4),
            "static_esdf_false_safe_miss_rate": round(static_false_safe_rate, 4),
            "iso_esdf_shell_0p65_1p35_coll_rate": round(float(np.mean(pcoll_map[iso_shell_mask])), 4),
            "iso_esdf_shell_0p65_1p35_mean_q15_m": round(float(np.mean(q15_map[iso_shell_mask])), 4),
            "focus_zone_coll_rate": round(float(np.mean(pcoll_map[focus_mask])), 4),
            "focus_zone_iso_shell_coll_rate": round(float(np.mean(pcoll_map[focus_iso_mask])), 4),
            "focus_zone_mean_q15_m": round(float(np.mean(q15_map[focus_mask])), 4),
        }

    q15_arr = np.stack(q15_stack, axis=0)  # (4, ny, nx)
    spread_q15 = np.max(q15_arr, axis=0) - np.min(q15_arr, axis=0)
    arrays_to_save["q15_wind_spread"] = spread_q15

    summary["cross_regime_spread"] = {
        "global_free_mean_q15_spread_m": round(float(np.mean(spread_q15[free_mask])), 4),
        "global_free_p95_q15_spread_m": round(float(np.quantile(spread_q15[free_mask], 0.95)), 4),
        "focus_zone_mean_q15_spread_m": round(float(np.mean(spread_q15[focus_mask])), 4),
        "focus_zone_max_q15_spread_m": round(float(np.max(spread_q15[focus_mask])), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return summary, arrays_to_save


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trap 1: Sheltered urban alley shadow -> street crosswind shear + downwind pole
    b1, c1 = trap1_primitives()
    regimes_t1 = {
        "calm": ("calm", (0.0, 0.0)),
        "headwind": ("lbm", (-6.8, 0.0)),
        "tailwind": ("lbm", (6.8, 0.0)),
        "corner_shear": ("lbm", (0.5, -7.6)),
    }
    sum_t1, arr_t1 = evaluate_scenario_four_winds(
        scenario_key="trap1_corner_shear",
        boxes=b1,
        cylinders=c1,
        regimes=regimes_t1,
        v0_xy=(2.9, 0.0),
        vcmd_xy=(2.9, 0.0),
        focus_box=(4.6, 8.2, -0.92, 0.78),  # Alley mouth -> crosswind shear zone before street pole
        dx=0.15,
        horizon_s=0.90,
        n_mc=8,
    )
    np.savez_compressed(out_dir / "exp1_trap1_fields.npz", **arr_t1)

    # 2. Trap 2: Narrow 1.50m Venturi gate + post-gate splitter pillar
    b2, c2 = trap2_primitives()
    regimes_t2 = {
        "calm": ("calm", (0.0, 0.0)),
        "headwind": ("lbm", (-6.8, 0.0)),
        "tailwind": ("lbm", (6.8, 0.0)),
        "venturi_oblique": ("lbm", (6.8, -1.3)),
    }
    sum_t2, arr_t2 = evaluate_scenario_four_winds(
        scenario_key="trap2_venturi_gate",
        boxes=b2,
        cylinders=c2,
        regimes=regimes_t2,
        v0_xy=(2.8, 0.0),
        vcmd_xy=(1.2, 0.0),
        focus_box=(5.2, 10.8, -0.85, 0.85),  # Gate approach, Venturi throat & splitter braking zone
        dx=0.15,
        horizon_s=0.90,
        n_mc=8,
    )
    np.savez_compressed(out_dir / "exp1_trap2_fields.npz", **arr_t2)

    full_summary = {"trap1": sum_t1, "trap2": sum_t2}
    (out_dir / "exp1_summary.json").write_text(json.dumps(full_summary, indent=2))
    print(json.dumps(full_summary, indent=2))


if __name__ == "__main__":
    main()
