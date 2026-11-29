"""Stage 2 End-to-End Core Architecture Validation Script:
1. Build full-envelope `[0.5, 3.0] m/s` 2D-heading procedural LBM + 17D rollout dataset
   (90 training pairs + 18 independent Split-Conformal calibration pairs, strictly holding out Trap 1 & Trap 2).
2. Train 4 matched-parameter (`~32k-35k`) architectures:
   - `pure_cnn`     (Local 3x3 Conv + 1x1 + FiLM)
   - `vanilla_fno`  (Unmasked Spectral FNO + 1x1 + FiLM, no local conv)
   - `additive_fno` (Gate-0 baseline: unmasked `1x1 + 3x3 + FNO`)
   - `ag_fno`       (Stage-2 Ours: obstacle-masked FNO + Medial-Aperture Gate + bounded erosion + `L_grad`)
3. Evaluate:
   - Test A: Trap 2 Narrow `1.50 m` Gate Speed-Bifurcation Curve (`v in [0.8, 1.1, 1.5, 2.0, 2.8] m/s`)
   - Test B: Zero-Shot Multi-Resolution Generalization (`dx = 0.33 m` coarse, `0.20 m` native, `0.10 m` 2x super-res)
   - Test C: 12-Seed 17D Closed-Loop Flight on Trap 1, Trap 2, OOD `-9.8 m/s` Gust (Split+Online Conformal),
             and Anemometer-Free Proprioceptive Trajectory-Probe Wind (`ag_fno_probe`)
   - Test D: Single-frame operator inference latency
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import (
    FlowWorld,
    build_trap1_corner_shear,
    build_trap2_venturi_gate,
    build_world_from_primitives,
    trap1_primitives,
    trap2_primitives,
)
from quadrotor_plant import R_PROT
from risk_predictors import (
    _compute_geodesic_goal_field,
    predict_isotropic_inflated_action_field,
    predict_static_esdf_action_field,
    predict_wind_shifted_ellipsoidal_action_field,
    rollout_minimum_clearance_grid,
    run_closed_loop_navigation,
)
from run_exp2_operator_and_closed_loop import binary_auroc_auprc
from stage2_ag_fno import (
    Stage2AeroOperatorNet,
    StratifiedSplitOnlineConformal,
    build_stage2_inputs,
    run_stage2_closed_loop,
)


def generate_stage2_dataset(
    n_train_worlds: int = 15,
    n_cal_worlds: int = 3,
    dx_train: float = 0.20,
    horizon_s: float = 0.80,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate procedural LBM + 17D dataset spanning cautious `[0.6, 1.2] m/s` gate threading,
    high-speed `[2.3, 3.0] m/s` rush, braking, and full `[-1.35, +1.35] rad` lateral dodging.
    """
    rng = np.random.default_rng(seed)
    total_w = n_train_worlds + n_cal_worlds

    def empty_bucket():
        return {k: [] for k in ("field_x", "cond_c", "esdf_raw", "kappa", "free_mask", "target_mean", "target_q15", "target_dxy")}

    tr_b = empty_bucket()
    cal_b = empty_bucket()

    for idx in range(total_w):
        if idx % 2 == 0:
            # Sheltered urban alley + street pole family (strictly distinct from canonical Trap 1 wall_x_end=5.8)
            wall_x_end = float(rng.choice([4.6, 5.1, 6.4, 6.9]))
            alley_hi = float(rng.uniform(0.58, 1.15))
            alley_lo = float(alley_hi - rng.uniform(1.55, 2.05))
            pole_dx = float(rng.uniform(1.75, 2.55))
            pole_y = float(rng.uniform(alley_lo + 0.18, alley_hi - 0.52))
            pole_r = float(rng.uniform(0.24, 0.34))
            boxes, cyls = trap1_primitives(wall_x_end, alley_hi, alley_lo, pole_dx, pole_y, pole_r)
            w_mag = float(rng.uniform(5.0, 8.5))
            w_ang = float(rng.uniform(-1.80, -1.25)) if rng.random() < 0.78 else float(rng.uniform(1.25, 1.80))
            w_inf = (w_mag * math.cos(w_ang), w_mag * math.sin(w_ang))
        else:
            # Narrow Venturi gate + splitter family (strictly distinct from canonical Trap 2 gate_width=1.50, cy=0.0)
            gate_cy = float(rng.choice([-0.65, -0.32, 0.32, 0.65]))
            gate_w = float(rng.uniform(1.38, 1.82))
            sp_dx = float(rng.uniform(2.85, 3.85))
            sp_r = float(rng.uniform(0.30, 0.40))
            boxes, cyls = trap2_primitives(gate_cy, gate_w, sp_dx, sp_r)
            w_mag = float(rng.uniform(4.8, 8.2))
            w_ang = float(rng.uniform(-0.38, 0.38)) if rng.random() < 0.82 else float(rng.uniform(2.75, 3.5))
            w_inf = (w_mag * math.cos(w_ang), w_mag * math.sin(w_ang))

        w_scene = build_world_from_primitives(
            name=f"s2_world_{idx:02d}",
            boxes=boxes,
            cylinders=cyls,
            w_inf=w_inf,
            start_xy=(1.5, 0.0),
            goal_xy=(12.0, 0.0),
            dx=dx_train,
            flow_mode="lbm",
            lbm_steps=950,
        )
        ny, nx = w_scene.shape
        xx, yy = np.meshgrid(w_scene.xs, w_scene.ys, indexing="xy")
        q_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1)

        # 6 full-envelope 2D velocity/action regimes per world:
        cautious_spd = float(rng.uniform(0.65, 1.15))
        rush_spd = float(rng.uniform(2.35, 3.00))
        turn_up_ang = float(rng.uniform(0.60, 1.28))
        turn_dn_ang = float(rng.uniform(-1.28, -0.60))
        turn_spd = float(rng.uniform(1.15, 2.35))
        sidestep_ang = float(rng.choice([1.78, -1.78]))

        regimes = [
            # 1. Cautious narrow-gate threading (low v0, low vcmd -> gate stays OPEN!)
            (np.array([cautious_spd, float(rng.uniform(-0.2, 0.2))]), np.array([cautious_spd, 0.0])),
            # 2. High-speed forward rush (high v0, high vcmd -> tailwind splitter danger!)
            (np.array([rush_spd, float(rng.uniform(-0.25, 0.25))]), np.array([rush_spd, 0.0])),
            # 3. Deceleration / braking transition
            (np.array([float(rng.uniform(2.2, 2.9)), 0.0]), np.array([float(rng.uniform(0.6, 1.1)), 0.0])),
            # 4. Upwind / +y oblique maneuver
            (
                np.array([float(rng.uniform(0.8, 2.1)), float(rng.uniform(-0.3, 0.9))]),
                np.array([turn_spd * math.cos(turn_up_ang), turn_spd * math.sin(turn_up_ang)]),
            ),
            # 5. Downwind / -y oblique maneuver
            (
                np.array([float(rng.uniform(0.8, 2.1)), float(rng.uniform(-0.9, 0.3))]),
                np.array([turn_spd * math.cos(turn_dn_ang), turn_spd * math.sin(turn_dn_ang)]),
            ),
            # 6. Slow lateral splitter dodge
            (
                np.array([float(rng.uniform(0.5, 1.3)), float(rng.uniform(-0.8, 0.8))]),
                np.array([1.25 * math.cos(sidestep_ang), 1.25 * math.sin(sidestep_ang)]),
            ),
        ]

        dst = tr_b if idx < n_train_worlds else cal_b
        for a_i, (v0_vec, vc_vec) in enumerate(regimes):
            roll = rollout_minimum_clearance_grid(
                w_scene,
                query_xy=q_xy,
                init_vel_xy=v0_vec,
                cmd_vel_xy=vc_vec,
                horizon_s=horizon_s,
                n_mc=4,
                trim_to_local_wind=True,
                seed=3000 + idx * 10 + a_i,
            )
            fx, cc, eraw, kap, fmask = build_stage2_inputs(w_scene, v0_vec, vc_vec, np.asarray(w_inf))
            dst["field_x"].append(fx[0])
            dst["cond_c"].append(cc[0])
            dst["esdf_raw"].append(eraw[0])
            dst["kappa"].append(kap[0])
            dst["free_mask"].append(fmask[0])
            dst["target_mean"].append(roll["mean_dmin"].reshape(ny, nx))
            dst["target_q15"].append(roll["q15_dmin"].reshape(ny, nx))
            dst["target_dxy"].append(np.moveaxis(roll["mean_dxy"].reshape(ny, nx, 2), -1, 0))

    pack = lambda b: {k: np.stack(v, axis=0) for k, v in b.items()}
    return pack(tr_b), pack(cal_b)


def train_stage2_model(
    arch: str,
    train_data: dict[str, np.ndarray],
    epochs: int = 135,
    batch_size: int = 10,
    seed: int = 21,
) -> tuple[Stage2AeroOperatorNet, list[float]]:
    net = Stage2AeroOperatorNet(arch=arch, seed=seed)
    rng = np.random.default_rng(seed)
    N = len(train_data["field_x"])
    losses: list[float] = []
    # Only AG-FNO uses explicit L_grad + medial ridge loss as part of Stage-2 method design
    lam_grad = 0.08 if arch == "ag_fno" else 0.0

    for ep in range(epochs):
        perm = rng.permutation(N)
        lr = 3.5e-4 + 0.5 * (4.2e-3 - 3.5e-4) * (1.0 + math.cos(math.pi * ep / epochs))
        ep_loss = 0.0
        nb = 0
        for i in range(0, N, batch_size):
            b_idx = perm[i : i + batch_size]
            loss, grads = net.loss_and_grads(
                train_data["field_x"][b_idx],
                train_data["cond_c"][b_idx],
                train_data["esdf_raw"][b_idx],
                train_data["kappa"][b_idx],
                train_data["free_mask"][b_idx],
                train_data["target_mean"][b_idx],
                train_data["target_q15"][b_idx],
                train_data["target_dxy"][b_idx],
                dx=0.20,
                lambda_grad=lam_grad,
            )
            net.adam_step(grads, lr=lr, weight_decay=8e-5)
            ep_loss += loss
            nb += 1
        losses.append(ep_loss / max(nb, 1))
    return net, losses


def calibrate_split_q0(model: Stage2AeroOperatorNet, cal_data: dict[str, np.ndarray]) -> float:
    pred, _ = model.forward(
        cal_data["field_x"],
        cal_data["cond_c"],
        cal_data["esdf_raw"],
        cal_data["kappa"],
        cal_data["free_mask"],
    )
    pred_q15 = pred[:, 1]
    true_q15 = cal_data["target_q15"]
    near_mask = (cal_data["free_mask"] > 0.5) & (cal_data["esdf_raw"] <= 1.8)
    residuals = (pred_q15 - true_q15)[near_mask]
    return StratifiedSplitOnlineConformal.fit_split_q0(residuals, target_alpha=0.14)


def eval_narrow_gate_speed_bifurcation(
    models: dict[str, Stage2AeroOperatorNet],
) -> dict:
    """Test A: Evaluate predicted vs ground-truth peak navigable clearance inside Trap 2's
    `1.50 m` Venturi gate throat across speeds `[0.8, 1.1, 1.5, 2.0, 2.8] m/s`.
    """
    w2 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=0.12, lbm_steps=1600)
    xx, yy = np.meshgrid(w2.xs, w2.ys, indexing="xy")
    throat = (~w2.occ) & (xx >= 6.7) & (xx <= 7.3) & (np.abs(yy) <= 0.35)
    q_pts = np.stack([xx[throat], yy[throat]], axis=-1)

    speeds = [0.8, 1.1, 1.5, 2.0, 2.8]
    curves: dict[str, list[float]] = {
        "ground_truth": [],
        "static_esdf": [],
        "isotropic_esdf": [],
        "pure_cnn": [],
        "vanilla_fno": [],
        "additive_fno": [],
        "ag_fno": [],
    }

    for spd in speeds:
        v_vec = np.array([spd, 0.0], dtype=np.float64)
        gt = rollout_minimum_clearance_grid(
            w2, q_pts, v_vec, v_vec, horizon_s=0.80, n_mc=8, seed=700
        )
        curves["ground_truth"].append(round(float(np.max(gt["q15_dmin"])), 4))

        st_f = predict_static_esdf_action_field(w2.esdf, w2, v_vec, v_vec, horizon_s=0.80)[0]
        iso_f = predict_isotropic_inflated_action_field(w2.esdf, w2, v_vec, v_vec, w2.w_inf, horizon_s=0.80)[0]
        curves["static_esdf"].append(round(float(np.max(st_f[throat])), 4))
        curves["isotropic_esdf"].append(round(float(np.max(iso_f[throat])), 4))

        fx, cc, eraw, kap, fmask = build_stage2_inputs(w2, v_vec, v_vec, w2.w_inf)
        for m_name, net in models.items():
            pred, _ = net.forward(fx, cc, eraw, kap, fmask)
            curves[m_name].append(round(float(np.max(pred[0, 1][throat])), 4))

    # Compute Bifurcation Tracking MAE against Ground Truth across the 5 speeds
    gt_arr = np.array(curves["ground_truth"])
    mae_vs_gt = {
        k: round(float(np.mean(np.abs(np.array(v) - gt_arr))), 4)
        for k, v in curves.items()
        if k != "ground_truth"
    }
    return {"speeds_mps": speeds, "throat_peak_q15_m": curves, "bifurcation_curve_mae_m": mae_vs_gt}


def eval_multiresolution_transfer(
    models: dict[str, Stage2AeroOperatorNet],
) -> tuple[dict, dict[str, np.ndarray]]:
    """Test B: Zero-shot evaluation across `dx = 0.35 m` (coarse low-compute), `0.20 m` (native),
    and `0.10 m` (fine 2x super-resolution) on held-out Trap 1 & Trap 2.
    """
    resolutions = [("coarse_0p35", 0.35, 900), ("native_0p20", 0.20, 1400), ("superres_0p10", 0.10, 1800)]
    results: dict = {}
    saved_010: dict[str, np.ndarray] = {}

    for res_tag, dx_val, lbm_it in resolutions:
        results[res_tag] = {}
        w_t1 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=dx_val, lbm_steps=lbm_it)
        w_t2 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=dx_val, lbm_steps=lbm_it)

        for sc_tag, world, v0, vc, fbox in [
            ("trap1", w_t1, np.array([2.8, 0.0]), np.array([2.8, 0.0]), (4.6, 8.2, -0.92, 0.78)),
            ("trap2_cautious", w_t2, np.array([1.1, 0.0]), np.array([1.1, 0.0]), (6.2, 10.8, -0.80, 0.80)),
            ("trap2_fast", w_t2, np.array([2.7, 0.0]), np.array([2.7, 0.0]), (5.2, 10.8, -0.85, 0.85)),
        ]:
            ny, nx = world.shape
            xx, yy = np.meshgrid(world.xs, world.ys, indexing="xy")
            q_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1)
            gt = rollout_minimum_clearance_grid(
                world, q_xy, v0, vc, horizon_s=0.80, n_mc=6, seed=888
            )
            gt_q15 = gt["q15_dmin"].reshape(ny, nx)
            gt_unsafe = gt_q15 < R_PROT
            free = ~world.occ
            near = free & (world.esdf <= 2.2)
            focus = free & (xx >= fbox[0]) & (xx <= fbox[1]) & (yy >= fbox[2]) & (yy <= fbox[3])

            fx, cc, eraw, kap, fmask = build_stage2_inputs(world, v0, vc, world.w_inf)
            sc_res = {}
            if res_tag == "superres_0p10":
                saved_010[f"{sc_tag}_gt_q15"] = gt_q15
                saved_010[f"{sc_tag}_occ"] = world.occ
                saved_010[f"{sc_tag}_xs"] = world.xs
                saved_010[f"{sc_tag}_ys"] = world.ys
                saved_010[f"{sc_tag}_kappa"] = kap[0]

            for m_name, net in models.items():
                pred, cache = net.forward(fx, cc, eraw, kap, fmask)
                pq = pred[0, 1]
                auroc, _ = binary_auroc_auprc(gt_unsafe[near], (R_PROT - pq)[near])
                mae_f = float(np.mean(np.abs(pq[focus] - gt_q15[focus])))
                f_unsafe = focus & gt_unsafe
                fn_rate = float(np.sum(f_unsafe & (pq >= R_PROT))) / max(int(np.sum(f_unsafe)), 1)
                sc_res[m_name] = {
                    "focus_mae_m": round(mae_f, 4),
                    "near_auroc": round(auroc, 4),
                    "focus_fn_rate": round(fn_rate, 4),
                }
                if res_tag == "superres_0p10":
                    saved_010[f"{sc_tag}_pred_{m_name}"] = pq
                    if m_name == "ag_fno":
                        # Also save learned layer-1 aperture gate map `g_eff_1` mean across channels!
                        saved_010[f"{sc_tag}_gate_map"] = np.mean(cache["g_eff_1"][0], axis=0)

            results[res_tag][sc_tag] = sc_res

    return results, saved_010


def benchmark_closed_loop_and_latency(
    models: dict[str, Stage2AeroOperatorNet],
    q0_ag_fno: float,
    n_seeds: int = 12,
) -> tuple[dict, dict[str, np.ndarray], dict]:
    # Use native 0.20 m onboard perception grid for fast closed-loop planning (~6x faster!)
    t1 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.20, lbm_steps=1400)
    t2 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=0.20, lbm_steps=1400)
    t1_ood = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.7, -9.8), dx=0.20, lbm_steps=1400)

    geo_t1 = _compute_geodesic_goal_field(t1)
    geo_t2 = _compute_geodesic_goal_field(t2)
    geo_ood = _compute_geodesic_goal_field(t1_ood)

    cl_summary: dict = {"trap1": {}, "trap2": {}, "trap1_ood_9p8mps": {}}
    saved_trajs: dict[str, np.ndarray] = {
        "t1_occ": t1.occ, "t1_wind": t1.wind_mean, "t1_xs": t1.xs, "t1_ys": t1.ys,
        "t2_occ": t2.occ, "t2_wind": t2.wind_mean, "t2_xs": t2.xs, "t2_ys": t2.ys,
    }

    for sc_key, w_env, geo_c in [
        ("trap1", t1, geo_t1),
        ("trap2", t2, geo_t2),
        ("trap1_ood_9p8mps", t1_ood, geo_ood),
    ]:
        # 1. Analytical baselines (`static_esdf`, `dob_wind_esdf`, `isotropic_esdf`)
        for base_m in ("static_esdf", "isotropic_esdf", "dob_wind_esdf"):
            succ, coll, margins = [], [], []
            for s_i in range(n_seeds):
                r = run_closed_loop_navigation(
                    w_env, base_m, max_time_s=12.5, seed=600 + s_i, geodesic_cache=geo_c
                )
                succ.append(r["success"])
                coll.append(r["collided"])
                margins.append(r["min_margin_over_rprot_m"])
                if s_i == 0:
                    saved_trajs[f"{sc_key}_{base_m}_xy"] = r["traj_xy"]
                    saved_trajs[f"{sc_key}_{base_m}_esdf"] = r["traj_esdf"]
            cl_summary[sc_key][base_m] = {
                "success_rate": round(float(np.mean(succ)), 4),
                "collision_rate": round(float(np.mean(coll)), 4),
                "mean_min_margin_m": round(float(np.mean(margins)), 4),
            }

        # 2. Four Stage-2 Operator Ablations + Split+Online Conformal + Anemometer-Free Probe Wind
        eval_arms = [
            ("pure_cnn", models["pure_cnn"], 0.0, False, False),
            ("vanilla_fno", models["vanilla_fno"], 0.0, False, False),
            ("additive_fno", models["additive_fno"], 0.0, False, False),
            ("ag_fno", models["ag_fno"], 0.0, False, False),
            ("ag_fno_split_aci", models["ag_fno"], q0_ag_fno, True, False),
            ("ag_fno_probe_wind", models["ag_fno"], q0_ag_fno, True, True),
        ]
        for label, net, q0_val, use_c, use_p in eval_arms:
            succ, coll, margins = [], [], []
            rng_p = np.random.default_rng(91)
            for s_i in range(n_seeds):
                # Simulate noisy upstream trajectory wind probe (~15% estimation error from takeoff/approach segment)
                noisy_probe = w_env.w_inf * rng_p.uniform(0.82, 1.12) + rng_p.normal(0.0, 0.55, size=2)
                r = run_stage2_closed_loop(
                    w_env,
                    model=net,
                    split_q0=q0_val,
                    use_conformal=use_c,
                    use_probe_wind=use_p,
                    probe_wind_prior=noisy_probe,
                    max_time_s=12.5,
                    seed=600 + s_i,
                    geodesic_cache=geo_c,
                )
                succ.append(r["success"])
                coll.append(r["collided"])
                margins.append(r["min_margin_m"])
                if s_i == 0:
                    saved_trajs[f"{sc_key}_{label}_xy"] = r["traj_xy"]
                    saved_trajs[f"{sc_key}_{label}_esdf"] = r["traj_esdf"]
                    saved_trajs[f"{sc_key}_{label}_q"] = r["traj_q"]
            cl_summary[sc_key][label] = {
                "success_rate": round(float(np.mean(succ)), 4),
                "collision_rate": round(float(np.mean(coll)), 4),
                "mean_min_margin_m": round(float(np.mean(margins)), 4),
            }

    # Test D: Single-frame CPU NumPy latency benchmark on 50x70 (dx=0.20m) grid
    w_lat = build_trap2_venturi_gate(flow_mode="calm", dx=0.20)
    fx, cc, eraw, kap, fmask = build_stage2_inputs(w_lat, np.array([2.0, 0.0]), np.array([2.0, 0.0]), np.array([6.8, -1.3]))
    latency_ms: dict = {}
    for m_name, net in models.items():
        # Warmup
        for _ in range(5):
            net.forward(fx, cc, eraw, kap, fmask)
        t0 = time.perf_counter()
        n_rep = 80
        for _ in range(n_rep):
            net.forward(fx, cc, eraw, kap, fmask)
        latency_ms[m_name] = round(1000.0 * (time.perf_counter() - t0) / n_rep, 3)

    return cl_summary, saved_trajs, latency_ms


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cache = out_dir / "stage2_dataset_v2.npz"
    if ds_cache.exists():
        print("[Stage2] 1/4 Loading cached Stage-2 dataset...")
        z = np.load(ds_cache)
        tr_data = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
        cal_data = {k[4:]: z[k] for k in z.files if k.startswith("cal_")}
    else:
        print("[Stage2] 1/4 Generating full-envelope LBM + 17D training (90) & split-calibration (18) pairs...")
        tr_data, cal_data = generate_stage2_dataset(n_train_worlds=15, n_cal_worlds=3, dx_train=0.20, seed=2026)
        np.savez_compressed(
            ds_cache,
            **{f"tr_{k}": v for k, v in tr_data.items()},
            **{f"cal_{k}": v for k, v in cal_data.items()},
        )

    print("[Stage2] 2/4 Training 4 matched-parameter Stage-2 architectures (`pure_cnn`, `vanilla_fno`, `additive_fno`, `ag_fno`)...")
    archs = ("pure_cnn", "vanilla_fno", "additive_fno", "ag_fno")
    models: dict[str, Stage2AeroOperatorNet] = {}
    loss_hist: dict[str, list[float]] = {}
    for arch in archs:
        t_m = time.time()
        net, l_curve = train_stage2_model(arch, tr_data, epochs=135, batch_size=10, seed=31)
        models[arch] = net
        loss_hist[arch] = [round(l_curve[0], 4), round(l_curve[-1], 4)]
        print(f"   - {arch:13s} ({net.num_parameters()} params): loss {l_curve[0]:.4f} -> {l_curve[-1]:.4f} ({time.time()-t_m:.1f}s)")

    q0_split = calibrate_split_q0(models["ag_fno"], cal_data)
    print(f"[Stage2] Calibrated Split-Conformal finite-sample baseline offset q0 = {q0_split:.4f} m")

    print("[Stage2] 3/4 Running Narrow-Gate Speed Bifurcation & Multi-Resolution (`0.35m / 0.20m / 0.10m`) benchmarks...")
    bifurcation = eval_narrow_gate_speed_bifurcation(models)
    multires, saved_010 = eval_multiresolution_transfer(models)
    np.savez_compressed(out_dir / "stage2_superres_fields.npz", **saved_010)

    print("[Stage2] 4/4 Running 12-seed 17D Closed-Loop Navigation (Trap 1, Trap 2, OOD Gust & Probe-Wind)...")
    cl_summary, saved_trajs, latency_ms = benchmark_closed_loop_and_latency(models, q0_split, n_seeds=12)
    np.savez_compressed(out_dir / "stage2_closedloop_trajs.npz", **saved_trajs)

    summary = {
        "parameter_counts": {k: v.num_parameters() for k, v in models.items()},
        "train_loss_start_end": loss_hist,
        "split_conformal_q0_m": round(q0_split, 4),
        "cpu_numpy_single_frame_latency_ms_dx020": latency_ms,
        "testA_narrow_gate_speed_bifurcation": bifurcation,
        "testB_multiresolution_transfer": multires,
        "testC_closed_loop_12seeds": cl_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
