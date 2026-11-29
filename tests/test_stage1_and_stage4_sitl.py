"""Unit tests for Stage 1 (`ProbeFlowOperatorNet` & `TrajectoryWindProbeBuffer`) and
Stage 4 (`46.5 m` Gazebo SDF parser, Livox Mid-360 streaming mapper, binary 3D wind exporter,
and isolated ROS 2 RPC backend).
"""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "gpu_pipeline"))
sys.path.insert(0, str(ROOT / "gazebo_sitl"))

from ag_fno_ros2_rpc_service import IsolatedAGFNORPCBackend
from flow_worlds import build_trap1_corner_shear
from stage1_wind_probe_estimator import ProbeFlowOperatorNet, simulate_3s_approach_probes
from stage4_livox_longrange_sitl import (
    TRO_WORLDS_DIR,
    StreamingLivoxMid360Mapper,
    build_longrange_46m_lbm_world,
    compute_fast_global_geodesic,
    parse_g31_sdf_obstacles,
)
from train_3d_ag_fno_pytorch import export_wind_tensor_for_gazebo_cpp


def test_probe_flow_operator_exact_analytical_gradients():
    rng = np.random.default_rng(71)
    net = ProbeFlowOperatorNet(width=10, w_sp=4, m1=3, m2=3, seed=5)
    B, H, W = 2, 10, 12
    fx = rng.normal(0.0, 0.6, (B, 9, H, W))
    cc = rng.normal(0.0, 0.5, (B, 4))
    fmask = (rng.uniform(0.0, 1.0, (B, H, W)) > 0.25).astype(np.float64)
    target_w = rng.normal(0.0, 4.0, (B, 2, H, W)) * fmask[:, None]
    fw = rng.uniform(0.5, 2.0, (B, H, W))

    _, grads = net.loss_and_grads(fx, cc, fmask, target_w, focus_weights=fw)
    eps = 1e-6
    for key in ("lift_w", "w1x1_1", "conv_1", "sp_wr_1", "sp_wi_1", "sp_up_2", "film_w_2", "head_w2"):
        p_arr = net.params[key]
        flat_idx = int(rng.integers(0, p_arr.size))
        orig = float(p_arr.flat[flat_idx])
        p_arr.flat[flat_idx] = orig + eps
        lp, _ = net.loss_and_grads(fx, cc, fmask, target_w, focus_weights=fw)
        p_arr.flat[flat_idx] = orig - eps
        lm, _ = net.loss_and_grads(fx, cc, fmask, target_w, focus_weights=fw)
        p_arr.flat[flat_idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        ag = float(grads[key].flat[flat_idx])
        assert abs(ag - fd) < 1e-6, f"Grad mismatch on {key}: {ag} vs {fd}"


def test_wake_debiased_probe_buffer_recovery():
    # Build alley with an upwind gap (`x in [1.8, 3.0]` exposed before entering `x in [3.0, 5.8]` sheltered alley)
    from flow_worlds import build_world_from_primitives
    boxes = [(3.0, 5.8, 0.85, 4.8), (3.0, 5.8, -4.8, -0.90)]
    w1 = build_world_from_primitives("gap_to_alley", boxes, [(7.6, -0.55, 0.30)], (0.6, -7.6), (1.0, 0.0), (11.5, 0.0), dx=0.20, flow_mode="lbm", lbm_steps=900)
    rng = np.random.default_rng(19)
    # Drone flies from exposed gap (x=1.2..2.6) into deep calm sheltered alley (x=3.2..5.0)
    wps = np.array([[1.2, 0.1], [2.5, 0.05]])
    buf = simulate_3s_approach_probes(w1, np.array([4.8, 0.0]), wps, rng, duration_s=3.0)
    w_amb, conf = buf.estimate_ambient_wind(esdf_obs=w1.esdf, occ_obs=w1.occ, x_min=w1.x_min, y_min=w1.y_min, dx=w1.dx)
    cos_sim = float(np.dot(w_amb, w1.w_inf) / (np.linalg.norm(w_amb) * np.linalg.norm(w1.w_inf) + 1e-9))
    assert conf > 0.85
    assert cos_sim > 0.92, f"Expected high wind direction cosine similarity, got {cos_sim}"
    assert np.linalg.norm(w_amb - w1.w_inf) < 1.8, f"Expected wake-debiased ambient close to w_inf, got {w_amb}"


def test_g31_sdf_parser_livox_mapper_and_binary_exporter(tmp_path: Path):
    sdf_file = TRO_WORLDS_DIR / "g31_dense60_311961.sdf"
    assert sdf_file.exists()
    obs = parse_g31_sdf_obstacles(sdf_file)
    # 60 interior obstacles + 14 flank guards = 74 3D solids
    assert len(obs) >= 70

    gw, _ = build_longrange_46m_lbm_world(sdf_file, w_inf=(2.0, -6.8), dx_global=0.35, lbm_steps=180)
    geo = compute_fast_global_geodesic(gw)
    mapper = StreamingLivoxMid360Mapper(gw, dx_local=0.20)
    rng = np.random.default_rng(3)
    mapper.scan_10hz(np.array([2.0, 0.0]), rng)
    lw, lgeo, unk = mapper.extract_local_patch(np.array([2.0, 0.0]), geo, np.array([2.0, -6.8]))
    assert lw.shape == (50, 70)
    assert lgeo.shape == (50, 70)
    assert np.any(unk > 0.5)  # Unseen occluded shadows exist behind pillars!

    # Check binary C++ wind tensor export struct alignment (`<iiidddddd` = 3*4 + 6*8 = 60 bytes)
    bin_out = tmp_path / "test_wind_3d.bin"
    nbytes = export_wind_tensor_for_gazebo_cpp(bin_out, gw.wind_mean, gw.wind_turb, gw.x_min, gw.y_min, gw.dx, nz=4)
    ny, nx = gw.shape
    assert nbytes == 60 + nx * ny * 4 * 4 * 4
    hdr = struct.unpack("<iiidddddd", bin_out.read_bytes()[:60])
    assert hdr[0] == nx and hdr[1] == ny and hdr[2] == 4

    # Smoke-check isolated ROS2 RPC backend inference contract
    rpc = IsolatedAGFNORPCBackend(ROOT / "results" / "stage3_operator_weights.npz")
    fake_pts = rng.uniform(-5.0, 8.0, (160, 3))
    acts, ms = rpc.infer_step(
        fake_pts,
        pos_w=np.array([1.0, 0.0, 1.5]),
        vel_w=np.array([1.2, 0.0, 0.0]),
        rot_wb=np.eye(3),
        goal_w=np.array([46.5, 0.0, 1.5]),
        stamp_s=1.0,
    )
    assert acts.shape == (5, 3)
    assert np.all(np.linalg.norm(acts, axis=-1) <= 3.00001)
    assert ms > 0.0

    # Smoke-check full Stage-4 closed-loop episode runner with `ag_fno_hybrid_ours` + `lidar_obs`
    from stage4_livox_longrange_sitl import run_stage4_longrange_episode
    ep = run_stage4_longrange_episode(
        gw, geo, method="ag_fno_hybrid_ours", ag_model=rpc.net, rs_cal_template=rpc.cal, max_time_s=0.60, seed=901
    )
    assert ep["traj_xy"].shape[1] == 2
    assert ep["operator_p50_ms"] > 0.0
