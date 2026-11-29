#!/usr/bin/env python3
"""Phase P1 In-Flight Airframe Aerodynamic Drag Calibration Tool (`calibrate_airframe_aero.py`).

Fits `(imu_roll_bias_rad, imu_pitch_bias_rad, c1_rotor_drag, c2_fuselage_drag)` from:
  1. One `20-30 s` calm-air hover `.jsonl` log (`--calm_log`)
  2. One or more `20-30 s` steady-fan-wind hover `.jsonl` logs (`--wind_logs path1:speed1 path2:speed2`)

Outputs ready-to-paste parameters for `config/px4_real_robot_params.yaml`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import yaml


def load_hover_accels(log_path: Path, mass_kg: float) -> np.ndarray:
    """Recover steady hover horizontal specific-force acceleration residuals from logged w_dob or velocity."""
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 20:
        raise ValueError(f"Log {log_path} has too few samples ({len(rows)} < 20).")
    # Trim first & last 15% transient segments
    i0, i1 = int(0.15 * len(rows)), int(0.85 * len(rows))
    sub = rows[i0:i1]
    # Reconstruct raw aerodynamic force magnitude estimated with default c1=0.34, c2=0.048
    c1_def, c2_def = 0.34, 0.048
    forces = []
    for r in sub:
        w = np.asarray(r.get("w_dob_xy", [0.0, 0.0]), dtype=np.float64)
        v = np.asarray(r.get("vel_enu", [0.0, 0.0, 0.0]), dtype=np.float64)[:2]
        u_rel = w - v
        um = float(np.linalg.norm(u_rel))
        f_vec = (c1_def * um + c2_def * um * um) * (u_rel / max(um, 1e-8))
        forces.append(f_vec / mass_kg)
    return np.asarray(forces, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate quadrotor H-drag & fuselage drag from hover logs.")
    ap.add_argument("--mass_kg", type=float, default=1.10, help="Measured takeoff mass [kg]")
    ap.add_argument("--calm_log", type=Path, required=True, help="Calm-air hover .jsonl file")
    ap.add_argument(
        "--wind_logs",
        nargs="+",
        required=True,
        help="List of path:wind_mps pairs, e.g., wind5.jsonl:5.5 wind8.jsonl:7.8",
    )
    ap.add_argument("--out_yaml", type=Path, default=Path("airframe_calibrated.yaml"))
    args = ap.parse_args()

    acc_calm = load_hover_accels(args.calm_log, args.mass_kg)
    bias_acc_xy = np.mean(acc_calm, axis=0)
    # Small-angle tilt bias corresponding to residual calm horizontal acceleration
    pitch_bias = float(-bias_acc_xy[0] / 9.81)
    roll_bias = float(bias_acc_xy[1] / 9.81)

    w_refs, f_meas = [], []
    for item in args.wind_logs:
        p_str, w_str = item.rsplit(":", 1)
        w_true = float(w_str)
        acc_w = load_hover_accels(Path(p_str), args.mass_kg) - bias_acc_xy[None, :]
        f_mag = args.mass_kg * float(np.linalg.norm(np.mean(acc_w, axis=0)))
        w_refs.append(w_true)
        f_meas.append(f_mag)

    w_arr = np.asarray(w_refs, dtype=np.float64)
    f_arr = np.asarray(f_meas, dtype=np.float64)

    # Solve non-negative least squares for `f = c1 * w + c2 * w^2`
    if len(w_arr) >= 2:
        A = np.column_stack([w_arr, w_arr * w_arr])
        sol, _, _, _ = np.linalg.lstsq(A, f_arr, rcond=None)
        c1 = float(max(0.05, sol[0]))
        c2 = float(max(0.008, sol[1]))
    else:
        # Single wind speed: scale default ratio proportionally
        scale = float(f_arr[0] / max(0.34 * w_arr[0] + 0.048 * (w_arr[0] ** 2), 1e-4))
        c1, c2 = 0.34 * scale, 0.048 * scale

    # Compute inverted wind RMSE
    w_pred = (-c1 + np.sqrt(c1 * c1 + 4.0 * c2 * f_arr)) / (2.0 * c2)
    rmse = float(np.sqrt(np.mean((w_pred - w_arr) ** 2)))

    out_dict = {
        "mass_kg": round(args.mass_kg, 4),
        "imu_roll_bias_rad": round(roll_bias, 5),
        "imu_pitch_bias_rad": round(pitch_bias, 5),
        "c1_rotor_drag": round(c1, 5),
        "c2_fuselage_drag": round(c2, 5),
        "calibration_wind_rmse_mps": round(rmse, 4),
    }
    args.out_yaml.write_text(yaml.safe_dump(out_dict, sort_keys=False), encoding="utf-8")
    print("=" * 68)
    print("Stage-5 P1 Airframe Aerodynamic Calibration Complete")
    print("=" * 68)
    for k, v in out_dict.items():
        print(f"  {k:<28s}: {v}")
    print(f"Saved calibrated parameters to: {args.out_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
