"""Isolated UNIX-Domain Socket RPC Inference Server (`ag_fno_ros2_rpc_service.py`) for Gazebo/PX4 SITL.

Drop-in replacement backend for `run_v8_ros2.py` (`V8_BACKEND=rpc`, `ROS_DOMAIN_ID=146`,
`GZ_PARTITION=ijrr46-$CASE_ID`, socket `/tmp/ijrr_ag_fno_infer.sock`):
  - Receives `10 Hz` `16x100` Livox Mid-360 spherical point cloud + causally aligned IMU/body-rate
    telemetry from ROS 2 without touching any T-RO (`ROS_DOMAIN_ID=132`) container or checkpoint.
  - Updates `TrajectoryWindProbeBuffer` (`3.5 s` sliding history, anemometer-free!) and persistent
    local ESDF map (`50 x 70`, `dx = 0.20 m`).
  - Evaluates `AG-FNO + RS-ACI + Hybrid MPPI-Adjoint + Thin CBF` and returns a `5 x 20 ms` world-ENU
    acceleration/velocity action rollout matching `Forward20Node`'s exact wire contract!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow_worlds import FlowWorld, compute_esdf
from quadrotor_plant import HOVER_OM, MASS, R_PROT, SPEC
from stage1_wind_probe_estimator import TrajectoryWindProbeBuffer
from stage2_ag_fno import Stage2AeroOperatorNet
from stage3_conformal_and_planners import (
    RegimeStratifiedConformalCalibrator,
    apply_cbf_safety_shield,
    build_basis_risk_fields,
    precompute_static_operator_tensors,
)
from stage4_livox_longrange_sitl import HybridMPPIAdjointPlanner


class IsolatedAGFNORPCBackend:
    """Stateful RPC policy session maintaining causal wind probes, online `RS-ACI`, and `AG-FNO`."""

    def __init__(self, weights_npz: Path, q0_buckets: dict[int, float] | None = None):
        self.net = Stage2AeroOperatorNet(arch="ag_fno", seed=31)
        if weights_npz.exists():
            ck = np.load(weights_npz)
            for k in self.net.params:
                self.net.params[k] = ck[f"ag_fno__{k}"].copy()
        self.q0_template = q0_buckets or {0: 0.0703, 1: 0.1033, 2: 0.0501, 3: 0.1277}
        self.rng = np.random.default_rng(202611)
        self.reset()

    def reset(self) -> None:
        self.probe_buf = TrajectoryWindProbeBuffer(window_s=3.5, min_sample_dt=0.04)
        self.cal = RegimeStratifiedConformalCalibrator(q0_buckets=dict(self.q0_template), target_alpha=0.10, gamma_lr=0.065)
        self.planner = HybridMPPIAdjointPlanner(horizon_steps=14, n_samples=180, polish_iters=3)
        self.u_prev = np.zeros(2, dtype=np.float64)
        self.prev_vel: np.ndarray | None = None
        self.prev_stamp: float = -1.0
        self.d_hat_xy = np.zeros(2, dtype=np.float64)

    def infer_step(
        self,
        points_body_xyz: np.ndarray,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        rot_wb: np.ndarray,
        goal_w: np.ndarray,
        stamp_s: float,
        target_speed: float = 2.8,
    ) -> tuple[np.ndarray, float]:
        """Convert 3D Livox Mid-360 point cloud `(N, 3)` in body frame -> `50x70` world-aligned
        `dx = 0.20 m` ESDF patch, update proprioceptive wind probes, and output `(5, 3)` world-ENU
        acceleration commands (`norm <= 3.0 m/s^2`).
        """
        t0 = time.perf_counter()

        # 1. Update proprioceptive wind residual from velocity finite difference & tilt thrust
        if self.prev_vel is not None and 0.005 < (stamp_s - self.prev_stamp) < 0.25:
            dt = stamp_s - self.prev_stamp
            v_dot_xy = (vel_w[:2] - self.prev_vel[:2]) / dt
            b3_w = rot_wb[:, 2]
            thrust_acc_xy = (SPEC["gravity_control_mps2"] / max(b3_w[2], 0.45)) * b3_w[:2]
            d_raw = v_dot_xy - thrust_acc_xy
            alpha = 1.0 - np.exp(-dt / 0.18)
            self.d_hat_xy = (1.0 - alpha) * self.d_hat_xy + alpha * d_raw

            f_mag = MASS * float(np.linalg.norm(self.d_hat_xy))
            c1 = 4.0 * SPEC["rotor_drag"] * HOVER_OM
            c2 = SPEC["fuselage_cda_half_rho"][0]
            u_rel = (-c1 + np.sqrt(c1 * c1 + 4.0 * c2 * f_mag)) / (2.0 * c2)
            dir_d = self.d_hat_xy / max(float(np.linalg.norm(self.d_hat_xy)), 1e-8)
            w_dob_xy = vel_w[:2] + u_rel * dir_d
            self.probe_buf.push(stamp_s, pos_w[:2], vel_w[:2], w_dob_xy)

        self.prev_vel = vel_w.copy()
        self.prev_stamp = stamp_s

        # 2. Project 3D Livox slice (`|z_w - pos_z| <= 0.85 m`) onto `50 x 70` (`dx = 0.20 m`) patch
        pts_w = (rot_wb @ points_body_xyz.T).T + pos_w[None, :]
        z_band = np.abs(pts_w[:, 2] - pos_w[2]) <= 0.85
        pts_xy = pts_w[z_band, :2]

        ny, nx, dx = 50, 70, 0.20
        x0, y0 = float(pos_w[0]) - 2.6, float(pos_w[1]) - 5.0
        occ = np.zeros((ny, nx), dtype=bool)
        if len(pts_xy) > 0:
            ix = np.floor((pts_xy[:, 0] - x0) / dx).astype(np.int64)
            iy = np.floor((pts_xy[:, 1] - y0) / dx).astype(np.int64)
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            occ[iy[valid], ix[valid]] = True

        esdf, grad = compute_esdf(occ, dx) if np.any(occ) else (np.full((ny, nx), 4.5), np.zeros((ny, nx, 2)))
        w_amb, _ = self.probe_buf.estimate_ambient_wind(esdf_obs=esdf, occ_obs=occ, x_min=x0, y_min=y0, dx=dx)

        xs = x0 + (np.arange(nx) + 0.5) * dx
        ys = y0 + (np.arange(ny) + 0.5) * dx
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        geo_local = np.hypot(xx - goal_w[0], yy - goal_w[1])

        local_w = FlowWorld(
            name="ros2_rpc_patch", x_min=x0, x_max=x0 + nx * dx, y_min=y0, y_max=y0 + ny * dx,
            dx=dx, occ=occ, esdf=esdf, grad_esdf=grad, w_inf=w_amb,
            wind_mean=np.zeros((ny, nx, 2)), wind_turb=np.zeros((ny, nx)),
            start_xy=pos_w[:2].copy(), goal_xy=goal_w[:2].copy(), ref_speed=target_speed,
            description="ROS2 Livox RPC local patch",
        )

        st_t = precompute_static_operator_tensors(local_w)
        rb, vd = build_basis_risk_fields(
            local_w, "ag_fno", vel_w[:2], w_amb, ag_model=self.net, calibrator=self.cal, w_probe_override=w_amb, static_tensors=st_t
        )
        u_cmd, _ = self.planner.plan(pos_w[:2], vel_w[:2], self.u_prev, rb, vd, geo_local, local_w, self.rng)
        u_safe, _ = apply_cbf_safety_shield(local_w, pos_w[:2], u_cmd)
        self.u_prev = u_safe.copy()

        # Convert desired horizontal velocity + altitude hold into `5 x 20ms` ENU acceleration rollout
        acc_xy = 2.0 * (u_safe - vel_w[:2])
        acc_z = 1.6 * (goal_w[2] - pos_w[2]) - 2.0 * vel_w[2]
        acc_3d = np.array([acc_xy[0], acc_xy[1], acc_z], dtype=np.float64)
        anorm = float(np.linalg.norm(acc_3d))
        if anorm > 3.0:
            acc_3d *= 3.0 / anorm
        actions = np.tile(acc_3d[None, :], (5, 1))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return actions, elapsed_ms


def serve_unix_rpc(sock_path: str = "/tmp/ijrr_ag_fno_infer.sock") -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    backend = IsolatedAGFNORPCBackend(ROOT / "results" / "stage3_operator_weights.npz")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    print(f"[IJRR AG-FNO RPC] Listening on isolated socket {sock_path} (ROS_DOMAIN_ID=146)...")
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                raw = b""
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                    if b"\n" in raw:
                        line, raw = raw.split(b"\n", 1)
                        req = json.loads(line.decode("utf-8"))
                        if req.get("cmd") == "reset":
                            backend.reset()
                            conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                        elif req.get("cmd") == "infer":
                            acts, ms = backend.infer_step(
                                points_body_xyz=np.asarray(req["points"], dtype=np.float64),
                                pos_w=np.asarray(req["pos"], dtype=np.float64),
                                vel_w=np.asarray(req["vel"], dtype=np.float64),
                                rot_wb=np.asarray(req["rot"], dtype=np.float64),
                                goal_w=np.asarray(req["goal"], dtype=np.float64),
                                stamp_s=float(req["stamp"]),
                                target_speed=float(req.get("speed", 2.8)),
                            )
                            conn.sendall((json.dumps({"actions": acts.tolist(), "elapsed_ms": ms}) + "\n").encode("utf-8"))
    finally:
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


if __name__ == "__main__":
    serve_unix_rpc()
