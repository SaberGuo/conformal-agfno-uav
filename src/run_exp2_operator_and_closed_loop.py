"""Experiment 2 (Gate-0 Dataset 2):
1. Procedural LBM + 17D action-conditioned training set (14 randomized LBM scenes x 4 diverse
   2D velocity/heading commands = 56 field-action pairs at `dx_train = 0.20 m`, strictly
   holding out Trap 1 & Trap 2 geometries).
2. Train parameter-matched PureLocalCNN (~33.5k params) vs. LocalSpectralFNO (~32.3k params).
3. Evaluate open-loop risk prediction accuracy on held-out Trap 1 & Trap 2 at BOTH
   `dx = 0.20 m` (native) and `dx = 0.10 m` (Zero-Shot 2x Super-Resolution).
4. Run 12-seed closed-loop 17D rigid-body + SO(3) + DOB navigation across Trap 1, Trap 2,
   and an OOD `-9.6 m/s` Extreme Gust stress test (verifying Online Conformal Risk Calibration).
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
    AeroRiskOperatorNet,
    _compute_geodesic_goal_field,
    build_operator_inputs,
    predict_isotropic_inflated_action_field,
    predict_static_esdf_action_field,
    predict_wind_shifted_ellipsoidal_action_field,
    rollout_minimum_clearance_grid,
    run_closed_loop_navigation,
)


def binary_auroc_auprc(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, float(n_pos) / max(len(y), 1)

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    tpr = np.concatenate([[0.0], tp / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fp / n_neg, [1.0]])
    auroc = float(np.trapezoid(tpr, fpr))

    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    rec_ext = np.concatenate([[0.0], rec])
    prec_ext = np.concatenate([[prec[0]], prec])
    auprc = float(np.sum((rec_ext[1:] - rec_ext[:-1]) * prec_ext[1:]))
    return auroc, auprc


def generate_procedural_training_set(
    n_worlds: int = 16,
    actions_per_world: int = 4,
    dx_train: float = 0.20,
    horizon_s: float = 0.80,
    seed: int = 77,
) -> dict[str, np.ndarray]:
    """Generate 16 randomized LBM worlds (strictly distinct from held-out Trap 1 & Trap 2)
    and query 4 diverse 2D velocity commands `(v0, vcmd)` per world (64 training pairs total).
    """
    rng = np.random.default_rng(seed)
    fields_x, conds_c, esdfs_raw, t_means, t_q15s, t_dxys, masks = [], [], [], [], [], [], []

    for idx in range(n_worlds):
        if idx % 2 == 0:
            # Randomized sheltered urban alley + exterior street pole family (distinct from wall_x_end=5.8)
            wall_x_end = float(rng.choice([4.6, 5.1, 6.4, 6.9]))
            alley_hi = float(rng.uniform(0.55, 1.15))
            alley_lo = float(alley_hi - rng.uniform(1.55, 2.05))
            pole_dx = float(rng.uniform(1.75, 2.55))
            pole_y = float(rng.uniform(alley_lo + 0.15, alley_hi - 0.55))
            pole_r = float(rng.uniform(0.24, 0.34))
            boxes, cyls = trap1_primitives(wall_x_end, alley_hi, alley_lo, pole_dx, pole_y, pole_r)
            w_mag = float(rng.uniform(5.2, 8.4))
            w_ang = float(rng.uniform(-1.80, -1.25)) if rng.random() < 0.75 else float(rng.uniform(1.25, 1.80))
            w_inf = (w_mag * math.cos(w_ang), w_mag * math.sin(w_ang))
        else:
            # Randomized Venturi gate + splitter family (distinct from gate_width=1.50, center=0.0)
            gate_cy = float(rng.choice([-0.70, -0.35, 0.35, 0.70]))
            gate_w = float(rng.uniform(1.36, 1.85))
            sp_dx = float(rng.uniform(2.70, 3.85))
            sp_r = float(rng.uniform(0.30, 0.42))
            boxes, cyls = trap2_primitives(gate_cy, gate_w, sp_dx, sp_r)
            w_mag = float(rng.uniform(4.8, 8.2))
            w_ang = float(rng.uniform(-0.40, 0.40)) if rng.random() < 0.80 else float(rng.uniform(2.7, 3.5))
            w_inf = (w_mag * math.cos(w_ang), w_mag * math.sin(w_ang))

        w_scene = build_world_from_primitives(
            name=f"train_{idx:02d}",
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

        # Sample 4 diverse action modes: agile forward, cautious slow, upwind/left turn, downwind/right turn
        action_modes = [
            (float(rng.uniform(2.2, 3.0)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(2.3, 3.0)), 0.0),
            (float(rng.uniform(1.6, 2.8)), float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.7, 1.4)), 0.0),
            (float(rng.uniform(1.2, 2.4)), float(rng.uniform(-0.5, 0.8)), float(rng.uniform(1.4, 2.5)), float(rng.uniform(0.65, 1.25))),
            (float(rng.uniform(1.2, 2.4)), float(rng.uniform(-0.8, 0.5)), float(rng.uniform(1.4, 2.5)), float(rng.uniform(-1.25, -0.65))),
        ]
        for a_i in range(actions_per_world):
            v0_x, v0_y, vc_spd, vc_ang = action_modes[a_i % len(action_modes)]
            v0_vec = np.array([v0_x, v0_y], dtype=np.float64)
            vc_vec = np.array([vc_spd * math.cos(vc_ang), vc_spd * math.sin(vc_ang)], dtype=np.float64)

            roll = rollout_minimum_clearance_grid(
                w_scene,
                query_xy=q_xy,
                init_vel_xy=v0_vec,
                cmd_vel_xy=vc_vec,
                horizon_s=horizon_s,
                n_mc=4,
                trim_to_local_wind=True,
                seed=1000 + idx * 10 + a_i,
            )
            fx, cc, eraw = build_operator_inputs(w_scene, v0_vec, vc_vec, np.asarray(w_inf))
            fields_x.append(fx[0])
            conds_c.append(cc[0])
            esdfs_raw.append(eraw[0])
            t_means.append(roll["mean_dmin"].reshape(ny, nx))
            t_q15s.append(roll["q15_dmin"].reshape(ny, nx))
            dxy_map = np.moveaxis(roll["mean_dxy"].reshape(ny, nx, 2), -1, 0)  # (2, ny, nx)
            t_dxys.append(dxy_map)
            masks.append((~w_scene.occ).astype(np.float64))

    return {
        "field_x": np.stack(fields_x, axis=0),
        "cond_c": np.stack(conds_c, axis=0),
        "esdf_raw": np.stack(esdfs_raw, axis=0),
        "target_mean": np.stack(t_means, axis=0),
        "target_q15": np.stack(t_q15s, axis=0),
        "target_dxy": np.stack(t_dxys, axis=0),
        "valid_mask": np.stack(masks, axis=0),
    }


def train_operator(
    arch: str,
    dataset: dict[str, np.ndarray],
    epochs: int = 120,
    batch_size: int = 8,
    seed: int = 42,
) -> tuple[AeroRiskOperatorNet, list[float]]:
    # Matched parameter budget (~32.4k FNO vs ~33.6k CNN)
    net = AeroRiskOperatorNet(arch=arch, width=8, modes_y=5, modes_x=6, cnn_width=40, seed=seed)
    rng = np.random.default_rng(seed)
    N = len(dataset["field_x"])
    losses: list[float] = []

    for ep in range(epochs):
        perm = rng.permutation(N)
        lr = 3.5e-4 + 0.5 * (4.0e-3 - 3.5e-4) * (1.0 + math.cos(math.pi * ep / epochs))
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, N, batch_size):
            b_idx = perm[i : i + batch_size]
            loss, grads = net.loss_and_grads(
                dataset["field_x"][b_idx],
                dataset["cond_c"][b_idx],
                dataset["esdf_raw"][b_idx],
                dataset["target_mean"][b_idx],
                dataset["target_q15"][b_idx],
                dataset["valid_mask"][b_idx],
                target_dxy=dataset["target_dxy"][b_idx],
            )
            net.adam_step(grads, lr=lr, weight_decay=8e-5)
            ep_loss += loss
            n_batches += 1
        losses.append(ep_loss / max(n_batches, 1))
    return net, losses


def evaluate_open_loop_predictors(
    world: FlowWorld,
    v0_xy: np.ndarray,
    vcmd_xy: np.ndarray,
    focus_box: tuple[float, float, float, float],
    cnn_net: AeroRiskOperatorNet,
    fno_net: AeroRiskOperatorNet,
    horizon_s: float = 0.80,
    gate_throat_box: tuple[float, float, float, float] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    ny, nx = world.shape
    xx, yy = np.meshgrid(world.xs, world.ys, indexing="xy")
    q_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1)

    gt = rollout_minimum_clearance_grid(
        world,
        query_xy=q_xy,
        init_vel_xy=v0_xy,
        cmd_vel_xy=vcmd_xy,
        horizon_s=horizon_s,
        n_mc=8,
        trim_to_local_wind=True,
        seed=909,
    )
    gt_q15 = gt["q15_dmin"].reshape(ny, nx)
    gt_unsafe = gt_q15 < R_PROT

    free = ~world.occ
    near_obs = free & (world.esdf <= 2.4)
    focus = (
        free
        & (xx >= focus_box[0])
        & (xx <= focus_box[1])
        & (yy >= focus_box[2])
        & (yy <= focus_box[3])
    )

    fx, cc, eraw = build_operator_inputs(world, v0_xy, vcmd_xy, world.w_inf)
    pred_cnn, _ = cnn_net.forward(fx, cc, eraw)
    pred_fno, _ = fno_net.forward(fx, cc, eraw)

    preds = {
        "static_esdf": predict_static_esdf_action_field(world.esdf, world, v0_xy, vcmd_xy, horizon_s=horizon_s)[0],
        "isotropic_esdf": predict_isotropic_inflated_action_field(
            world.esdf, world, v0_xy, vcmd_xy, world.w_inf, horizon_s=horizon_s
        )[0],
        "dob_wind_esdf": predict_wind_shifted_ellipsoidal_action_field(
            world.esdf, world, v0_xy, vcmd_xy, world.wind_mean, world.wind_mean, horizon_s=horizon_s
        )[0],
        "freestream_wind_esdf": predict_wind_shifted_ellipsoidal_action_field(
            world.esdf, world, v0_xy, vcmd_xy, world.w_inf, world.w_inf, horizon_s=horizon_s
        )[0],
        "pure_cnn": pred_cnn[0, 1],
        "local_fno": pred_fno[0, 1],
    }

    metrics: dict = {}
    for name, p_q15 in preds.items():
        risk_score = R_PROT - p_q15
        auroc, auprc = binary_auroc_auprc(gt_unsafe[near_obs], risk_score[near_obs])
        mae_near = float(np.mean(np.abs(p_q15[near_obs] - gt_q15[near_obs])))
        mae_focus = float(np.mean(np.abs(p_q15[focus] - gt_q15[focus])))

        focus_true_unsafe = focus & gt_unsafe
        fn_rate_focus = (
            float(np.sum(focus_true_unsafe & (p_q15 >= R_PROT)))
            / max(int(np.sum(focus_true_unsafe)), 1)
        )
        m_entry = {
            "near_obs_q15_mae_m": round(mae_near, 4),
            "focus_q15_mae_m": round(mae_focus, 4),
            "near_obs_auroc": round(auroc, 4),
            "near_obs_auprc": round(auprc, 4),
            "focus_false_safe_miss_rate": round(fn_rate_focus, 4),
        }
        if gate_throat_box is not None:
            throat_mask = (
                free
                & (xx >= gate_throat_box[0])
                & (xx <= gate_throat_box[1])
                & (yy >= gate_throat_box[2])
                & (yy <= gate_throat_box[3])
            )
            v_caut = np.array([1.1, 0.0])
            if name == "static_esdf":
                p_caut = predict_static_esdf_action_field(world.esdf, world, v_caut, v_caut, horizon_s=horizon_s)[0]
            elif name == "isotropic_esdf":
                p_caut = predict_isotropic_inflated_action_field(
                    world.esdf, world, v_caut, v_caut, world.w_inf, horizon_s=horizon_s
                )[0]
            elif name == "dob_wind_esdf":
                p_caut = predict_wind_shifted_ellipsoidal_action_field(
                    world.esdf, world, v_caut, v_caut, world.wind_mean, world.wind_mean, horizon_s=horizon_s
                )[0]
            elif name == "freestream_wind_esdf":
                p_caut = predict_wind_shifted_ellipsoidal_action_field(
                    world.esdf, world, v_caut, v_caut, world.w_inf, world.w_inf, horizon_s=horizon_s
                )[0]
            elif name == "pure_cnn":
                fx_c, cc_c, er_c = build_operator_inputs(world, v_caut, v_caut, world.w_inf)
                p_caut = cnn_net.forward(fx_c, cc_c, er_c)[0][0, 1]
            else:
                fx_c, cc_c, er_c = build_operator_inputs(world, v_caut, v_caut, world.w_inf)
                p_caut = fno_net.forward(fx_c, cc_c, er_c)[0][0, 1]

            m_entry["gate_throat_passable_at_1p1mps"] = bool(np.max(p_caut[throat_mask]) >= R_PROT + 0.03)
            m_entry["gate_throat_peak_q15_1p1mps_m"] = round(float(np.max(p_caut[throat_mask])), 4)

        metrics[name] = m_entry

    saved = {"gt_q15": gt_q15, "esdf": world.esdf, "occ": world.occ, "xs": world.xs, "ys": world.ys}
    for k, v in preds.items():
        saved[f"pred_{k}"] = v
    return metrics, saved


def run_multi_seed_closed_loop(
    world: FlowWorld,
    cnn_net: AeroRiskOperatorNet,
    fno_net: AeroRiskOperatorNet,
    n_seeds: int = 12,
    record_corner_x: float | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    geo_cache = _compute_geodesic_goal_field(world)
    methods = [
        ("static_esdf", None, False),
        ("isotropic_esdf", None, False),
        ("dob_wind_esdf", None, False),
        ("freestream_wind_esdf", None, False),
        ("pure_cnn", cnn_net, False),
        ("local_fno", fno_net, False),
        ("local_fno_conformal", fno_net, True),
    ]
    summary: dict = {}
    rep_trajs: dict[str, np.ndarray] = {}

    for label, model_ref, use_conf in methods:
        pl_key = "local_fno" if label == "local_fno_conformal" else label
        succ, coll, tout, min_margins, times, corner_ys = [], [], [], [], [], []
        for s_idx in range(n_seeds):
            res = run_closed_loop_navigation(
                world,
                method_name=pl_key,
                operator_model=model_ref,
                use_conformal=use_conf,
                max_time_s=12.0,
                seed=500 + s_idx,
                geodesic_cache=geo_cache,
            )
            succ.append(res["success"])
            coll.append(res["collided"])
            tout.append(res["timed_out"])
            min_margins.append(res["min_margin_over_rprot_m"])
            times.append(res["flight_time_s"])
            if record_corner_x is not None and len(res["traj_xy"]) > 2:
                xs_tr = res["traj_xy"][:, 0]
                idx_c = int(np.argmin(np.abs(xs_tr - record_corner_x)))
                corner_ys.append(float(res["traj_xy"][idx_c, 1]))
            if s_idx == 0:
                rep_trajs[f"{label}_xy"] = res["traj_xy"]
                rep_trajs[f"{label}_esdf"] = res["traj_esdf"]
                rep_trajs[f"{label}_wind_true"] = res["traj_wind_true"]
                rep_trajs[f"{label}_wind_dob"] = res["traj_wind_dob"]
                rep_trajs[f"{label}_q_offset"] = res["traj_q_offset"]

        entry = {
            "n_seeds": n_seeds,
            "success_rate": round(float(np.mean(succ)), 4),
            "collision_rate": round(float(np.mean(coll)), 4),
            "timeout_freeze_rate": round(float(np.mean(tout)), 4),
            "mean_min_margin_m": round(float(np.mean(min_margins)), 4),
            "p10_min_margin_m": round(float(np.quantile(min_margins, 0.10)), 4),
            "mean_flight_time_s": round(float(np.mean(times)), 3),
        }
        if corner_ys:
            entry["mean_y_at_corner_exit_m"] = round(float(np.mean(corner_ys)), 4)
        summary[label] = entry

    return summary, rep_trajs


def main() -> None:
    t_start = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Exp2] 1/4 Generating 16 LBM worlds x 4 2D actions = 64 training pairs (dx=0.20 m)...")
    train_data = generate_procedural_training_set(
        n_worlds=16, actions_per_world=4, dx_train=0.20, horizon_s=0.80, seed=77
    )
    np.savez_compressed(out_dir / "exp2_train_dataset_v2.npz", **train_data)

    print("[Exp2] 2/4 Training parameter-matched PureLocalCNN and LocalSpectralFNO operators...")
    cnn_net, cnn_losses = train_operator("pure_cnn", train_data, epochs=120, batch_size=8, seed=11)
    fno_net, fno_losses = train_operator("local_fno", train_data, epochs=120, batch_size=8, seed=11)

    print("[Exp2] 3/4 Evaluating held-out Trap 1 & Trap 2 at dx=0.20m (native) and dx=0.10m (Zero-Shot 2x Super-Res)...")
    t1_020 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.20, lbm_steps=1400)
    t2_020 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=0.20, lbm_steps=1400)
    ol_t1_020, _ = evaluate_open_loop_predictors(
        t1_020, np.array([2.9, 0.0]), np.array([2.9, 0.0]), (4.6, 8.2, -0.92, 0.78), cnn_net, fno_net
    )
    ol_t2_020, _ = evaluate_open_loop_predictors(
        t2_020,
        np.array([2.8, 0.0]),
        np.array([1.8, 0.0]),
        (5.2, 10.8, -0.85, 0.85),
        cnn_net,
        fno_net,
        gate_throat_box=(6.7, 7.3, -0.35, 0.35),
    )

    t1_010 = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.10, lbm_steps=1800)
    t2_010 = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=0.10, lbm_steps=1800)
    ol_t1_010, arr_ol_t1 = evaluate_open_loop_predictors(
        t1_010, np.array([2.9, 0.0]), np.array([2.9, 0.0]), (4.6, 8.2, -0.92, 0.78), cnn_net, fno_net
    )
    ol_t2_010, arr_ol_t2 = evaluate_open_loop_predictors(
        t2_010,
        np.array([2.8, 0.0]),
        np.array([1.8, 0.0]),
        (5.2, 10.8, -0.85, 0.85),
        cnn_net,
        fno_net,
        gate_throat_box=(6.7, 7.3, -0.35, 0.35),
    )
    np.savez_compressed(out_dir / "exp2_openloop_trap1_010.npz", **arr_ol_t1)
    np.savez_compressed(out_dir / "exp2_openloop_trap2_010.npz", **arr_ol_t2)

    print("[Exp2] 4/4 Running 12-seed closed-loop 17D navigation (dx=0.15 m) on Trap 1, Trap 2, and OOD Gust...")
    t1_cl = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.5, -7.6), dx=0.15, lbm_steps=1600)
    t2_cl = build_trap2_venturi_gate(flow_mode="lbm", w_inf=(6.8, -1.3), dx=0.15, lbm_steps=1600)
    t1_ood = build_trap1_corner_shear(flow_mode="lbm", w_inf=(0.7, -9.6), dx=0.15, lbm_steps=1600)

    cl_t1, traj_t1 = run_multi_seed_closed_loop(t1_cl, cnn_net, fno_net, n_seeds=12, record_corner_x=5.8)
    cl_t2, traj_t2 = run_multi_seed_closed_loop(t2_cl, cnn_net, fno_net, n_seeds=12)
    cl_t1_ood, traj_t1_ood = run_multi_seed_closed_loop(t1_ood, cnn_net, fno_net, n_seeds=12, record_corner_x=5.8)

    np.savez_compressed(
        out_dir / "exp2_closedloop_trajs.npz",
        t1_occ=t1_cl.occ,
        t1_wind=t1_cl.wind_mean,
        t1_turb=t1_cl.wind_turb,
        t1_xs=t1_cl.xs,
        t1_ys=t1_cl.ys,
        t2_occ=t2_cl.occ,
        t2_wind=t2_cl.wind_mean,
        t2_turb=t2_cl.wind_turb,
        t2_xs=t2_cl.xs,
        t2_ys=t2_cl.ys,
        **{f"t1_{k}": v for k, v in traj_t1.items()},
        **{f"t2_{k}": v for k, v in traj_t2.items()},
        **{f"ood_{k}": v for k, v in traj_t1_ood.items()},
    )

    exp2_summary = {
        "model_params": {
            "pure_cnn_params": cnn_net.num_parameters(),
            "local_fno_params": fno_net.num_parameters(),
            "cnn_train_loss_start_end": [round(cnn_losses[0], 4), round(cnn_losses[-1], 4)],
            "fno_train_loss_start_end": [round(fno_losses[0], 4), round(fno_losses[-1], 4)],
        },
        "open_loop_native_dx020": {
            "trap1_corner_shear": ol_t1_020,
            "trap2_venturi_gate": ol_t2_020,
        },
        "open_loop_zeroshot_superres_dx010": {
            "trap1_corner_shear": ol_t1_010,
            "trap2_venturi_gate": ol_t2_010,
        },
        "closed_loop_12seeds": {
            "trap1_corner_shear": cl_t1,
            "trap2_venturi_gate": cl_t2,
            "trap1_ood_9p6mps_gust": cl_t1_ood,
        },
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "exp2_summary.json").write_text(json.dumps(exp2_summary, indent=2))
    print(json.dumps(exp2_summary, indent=2))


if __name__ == "__main__":
    main()
