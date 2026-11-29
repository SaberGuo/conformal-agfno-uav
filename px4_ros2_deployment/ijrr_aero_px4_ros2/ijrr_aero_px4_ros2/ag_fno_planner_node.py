#!/usr/bin/env python3
"""ROS 2 Humble `10 Hz` Onboard Aerodynamic Clearance Operator & Trajectory Planner Node.

Subscribes:
  - `/fmu/out/vehicle_odometry` (`px4_msgs/msg/VehicleOdometry` in NED/FRD) OR `/Odometry` (`nav_msgs/msg/Odometry` in ENU/FLU)
  - `/livox/lidar` (`sensor_msgs/msg/PointCloud2`, 10 Hz 3D LiDAR point cloud)
  - `/ijrr_aero/goal_pose` (`geometry_msgs/msg/PoseStamped`, target mission goal in ENU)

Publishes:
  - `/ijrr_aero/cmd_vel_acc` (`geometry_msgs/msg/TwistStamped`: `linear.{x,y,z}` = ENU velocity setpoint,
    `angular.{x,y}` = feedforward horizontal acceleration, `angular.z` = desired ENU yaw)
  - `/ijrr_aero/esdf_patch_f32` (`std_msgs/msg/Float32MultiArray`: exact float32 `50x70` local ESDF for `50 Hz` CBF)
  - `/ijrr_aero/risk_heatmap` (`nav_msgs/msg/OccupancyGrid`: live calibrated `AG-FNO` clearance field for RViz2)
  - `/ijrr_aero/planned_path` (`nav_msgs/msg/Path`: 14-step planned rollout for RViz2)
  - `/ijrr_aero/wind_marker` (`visualization_msgs/msg/Marker`: wake-debiased `ProbeFlow` wind vector arrow in RViz2)
  - `/ijrr_aero/planner_diag` (`std_msgs/msg/String`: JSON diagnostics for safety bridge & black-box flight logger)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, String
from visualization_msgs.msg import Marker

from ijrr_aero_px4_ros2.frame_utils import (
    frd_to_flu_vec,
    ned_to_enu_vec,
    parse_pointcloud2_xyz_fast,
    px4_quat_ned_frd_to_rot_enu_flu,
    quat_xyzw_to_rotmat,
    rotmat_to_rpy,
)
from ijrr_aero_px4_ros2.onboard_mission_core import OnboardAeroRiskEngine, OnboardConfig


class AGFNOPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("ag_fno_planner_node")
        self._declare_all_parameters()
        self.cfg = self._load_config()

        weights_dir = self._resolve_weights_dir()
        self.engine = OnboardAeroRiskEngine(self.cfg, weights_dir=weights_dir)

        self.bridge_mode = str(self.get_parameter("bridge_mode").value)
        self.lidar_is_body = bool(self.get_parameter("lidar_frame_is_body").value)
        self.align_yaw = bool(self.get_parameter("align_yaw_to_velocity").value)
        self.goal_radius = float(self.get_parameter("goal_reach_radius_m").value)

        # Live state in ENU / FLU
        self.have_odom = False
        self.last_odom_mono = 0.0
        self.last_lidar_mono = 0.0
        self.pos_enu = np.zeros(3, dtype=np.float64)
        self.vel_enu = np.zeros(3, dtype=np.float64)
        self.rot_wb = np.eye(3, dtype=np.float64)
        self.yaw_enu = 0.0
        self.goal_enu: np.ndarray | None = None
        self.op_lat_ring: list[float] = []
        self.plan_lat_ring: list[float] = []

        # QoS profiles (PX4 uXRCE-DDS publishes BEST_EFFORT)
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        qos_rel = QoSProfile(depth=10)

        # Subscriptions
        if self.bridge_mode == "px4_uxrce":
            try:
                from px4_msgs.msg import VehicleOdometry
                px4_odom_topic = str(self.get_parameter("px4_odom_topic").value)
                self.create_subscription(VehicleOdometry, px4_odom_topic, self._cb_px4_odom, qos_sensor)
                self.get_logger().info(f"Subscribed to PX4 uXRCE-DDS odometry: {px4_odom_topic} (NED -> ENU active)")
            except ImportError:
                self.get_logger().warn(
                    "px4_msgs not found in workspace; falling back to nav_msgs/Odometry on odom_topic_mavros!"
                )
                odom_topic = str(self.get_parameter("odom_topic_mavros").value)
                self.create_subscription(Odometry, odom_topic, self._cb_ros_odom, qos_sensor)
        else:
            odom_topic = str(self.get_parameter("odom_topic_mavros").value)
            self.create_subscription(Odometry, odom_topic, self._cb_ros_odom, qos_sensor)
            self.get_logger().info(f"Subscribed to ROS ENU odometry: {odom_topic}")

        lidar_topic = str(self.get_parameter("lidar_topic").value)
        self.create_subscription(PointCloud2, lidar_topic, self._cb_lidar, qos_sensor)
        self.create_subscription(PoseStamped, "/ijrr_aero/goal_pose", self._cb_goal, qos_rel)

        # Publishers
        self.pub_cmd = self.create_publisher(TwistStamped, "/ijrr_aero/cmd_vel_acc", qos_rel)
        self.pub_esdf = self.create_publisher(Float32MultiArray, "/ijrr_aero/esdf_patch_f32", qos_rel)
        self.pub_grid = self.create_publisher(OccupancyGrid, "/ijrr_aero/risk_heatmap", qos_rel)
        self.pub_path = self.create_publisher(NavPath, "/ijrr_aero/planned_path", qos_rel)
        self.pub_wind = self.create_publisher(Marker, "/ijrr_aero/wind_marker", qos_rel)
        self.pub_diag = self.create_publisher(String, "/ijrr_aero/planner_diag", qos_rel)

        replan_hz = max(2.0, float(self.get_parameter("replan_rate_hz").value))
        self.create_timer(1.0 / replan_hz, self._timer_replan)
        self.create_timer(2.0, self._timer_status_log)

        self.get_logger().info(
            f"[READY] AGFNOPlannerNode started | mode={self.cfg.planner_mode} | "
            f"device={self.engine.cuda_ag.device_name} | rate={replan_hz:.1f} Hz"
        )

    def _declare_all_parameters(self) -> None:
        defaults = {
            "planner_mode": "ag_fno_hybrid_ours",
            "shadow_mode": False,
            "bridge_mode": "px4_uxrce",
            "lidar_topic": "/livox/lidar",
            "lidar_frame_is_body": True,
            "odom_topic_mavros": "/Odometry",
            "px4_odom_topic": "/fmu/out/vehicle_odometry",
            "mass_kg": 1.10,
            "r_prot_m": 0.42,
            "c1_rotor_drag": 0.34,
            "c2_fuselage_drag": 0.048,
            "dob_tau_s": 0.18,
            "imu_roll_bias_rad": 0.0,
            "imu_pitch_bias_rad": 0.0,
            "lidar_extrinsics_flu": [0.06, 0.0, 0.05, 0.0, 0.0, 0.0],
            "lidar_self_filter_radius_m": 0.44,
            "lidar_z_band_half_height_m": 0.75,
            "lidar_max_range_m": 14.0,
            "replan_rate_hz": 10.0,
            "flight_altitude_enu_m": 1.35,
            "ref_cruise_speed_mps": 1.80,
            "max_xy_speed_mps": 2.60,
            "max_xy_accel_mps2": 3.20,
            "causal_delay_comp_s": 0.056,
            "goal_reach_radius_m": 0.55,
            "align_yaw_to_velocity": False,
            "thin_cbf_activation_h_m": 0.22,
            "wide_cbf_activation_h_m": 0.65,
            "cbf_d_margin_m": 0.055,
            "cbf_gamma": 4.2,
            "prefer_cuda_fp16": True,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

    def _load_config(self) -> OnboardConfig:
        ext = tuple(float(x) for x in self.get_parameter("lidar_extrinsics_flu").value)
        return OnboardConfig(
            planner_mode=str(self.get_parameter("planner_mode").value),
            mass_kg=float(self.get_parameter("mass_kg").value),
            r_prot_m=float(self.get_parameter("r_prot_m").value),
            c1_rotor_drag=float(self.get_parameter("c1_rotor_drag").value),
            c2_fuselage_drag=float(self.get_parameter("c2_fuselage_drag").value),
            dob_tau_s=float(self.get_parameter("dob_tau_s").value),
            imu_roll_bias_rad=float(self.get_parameter("imu_roll_bias_rad").value),
            imu_pitch_bias_rad=float(self.get_parameter("imu_pitch_bias_rad").value),
            lidar_extrinsics_flu=ext,
            lidar_self_filter_radius_m=float(self.get_parameter("lidar_self_filter_radius_m").value),
            lidar_z_band_half_height_m=float(self.get_parameter("lidar_z_band_half_height_m").value),
            lidar_max_range_m=float(self.get_parameter("lidar_max_range_m").value),
            flight_altitude_enu_m=float(self.get_parameter("flight_altitude_enu_m").value),
            ref_cruise_speed_mps=float(self.get_parameter("ref_cruise_speed_mps").value),
            max_xy_speed_mps=float(self.get_parameter("max_xy_speed_mps").value),
            max_xy_accel_mps2=float(self.get_parameter("max_xy_accel_mps2").value),
            causal_delay_comp_s=float(self.get_parameter("causal_delay_comp_s").value),
            thin_cbf_activation_h_m=float(self.get_parameter("thin_cbf_activation_h_m").value),
            wide_cbf_activation_h_m=float(self.get_parameter("wide_cbf_activation_h_m").value),
            cbf_d_margin_m=float(self.get_parameter("cbf_d_margin_m").value),
            cbf_gamma=float(self.get_parameter("cbf_gamma").value),
            prefer_cuda_fp16=bool(self.get_parameter("prefer_cuda_fp16").value),
        )

    def _resolve_weights_dir(self) -> Path:
        try:
            share = Path(get_package_share_directory("ijrr_aero_px4_ros2")) / "weights"
            if share.exists():
                return share
        except Exception:
            pass
        return Path(__file__).resolve().parents[1] / "weights"

    def _cb_px4_odom(self, msg) -> None:
        now_s = time.monotonic()
        self.pos_enu = ned_to_enu_vec(np.array(msg.position, dtype=np.float64))
        self.vel_enu = ned_to_enu_vec(np.array(msg.velocity, dtype=np.float64))
        self.rot_wb = px4_quat_ned_frd_to_rot_enu_flu(np.array(msg.q, dtype=np.float64))
        _, _, self.yaw_enu = rotmat_to_rpy(self.rot_wb)
        ang_flu = frd_to_flu_vec(np.array(msg.angular_velocity, dtype=np.float64))
        self.have_odom = True
        self.last_odom_mono = now_s
        self.engine.ingest_odometry_50hz(now_s, self.pos_enu, self.vel_enu, self.rot_wb, float(np.linalg.norm(ang_flu)))

    def _cb_ros_odom(self, msg: Odometry) -> None:
        now_s = time.monotonic()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        self.pos_enu = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.vel_enu = np.array([v.x, v.y, v.z], dtype=np.float64)
        self.rot_wb = quat_xyzw_to_rotmat(np.array([q.x, q.y, q.z, q.w], dtype=np.float64))
        _, _, self.yaw_enu = rotmat_to_rpy(self.rot_wb)
        # Note: if nav_msgs/Odometry twist is in child_frame_id (body FLU), rotate to world ENU if needed
        if msg.child_frame_id and ("body" in msg.child_frame_id.lower() or "base" in msg.child_frame_id.lower()):
            self.vel_enu = self.rot_wb @ self.vel_enu
        ang_norm = math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)
        self.have_odom = True
        self.last_odom_mono = now_s
        self.engine.ingest_odometry_50hz(now_s, self.pos_enu, self.vel_enu, self.rot_wb, ang_norm)

    def _cb_lidar(self, msg: PointCloud2) -> None:
        if not self.have_odom:
            return
        offs = [0, 4, 8]
        for f in msg.fields:
            if f.name == "x":
                offs[0] = int(f.offset)
            elif f.name == "y":
                offs[1] = int(f.offset)
            elif f.name == "z":
                offs[2] = int(f.offset)
        n_pts = int(msg.width) * int(msg.height)
        pts = parse_pointcloud2_xyz_fast(
            msg.data,
            point_step=int(msg.point_step),
            n_points=n_pts,
            offsets_xyz=(offs[0], offs[1], offs[2]),
            is_bigendian=bool(msg.is_bigendian),
        )
        self.engine.mapper.integrate_scan(pts, self.pos_enu, self.rot_wb, frame_is_body=self.lidar_is_body)
        self.last_lidar_mono = time.monotonic()

    def _cb_goal(self, msg: PoseStamped) -> None:
        gp = msg.pose.position
        z_goal = gp.z if abs(gp.z) > 0.2 else self.cfg.flight_altitude_enu_m
        self.goal_enu = np.array([gp.x, gp.y, z_goal], dtype=np.float64)
        self.engine.reset_episode(clear_map=False)
        self.get_logger().info(f"New ENU mission goal locked: ({gp.x:.2f}, {gp.y:.2f}, {z_goal:.2f}) m")

    def _timer_replan(self) -> None:
        if not self.have_odom:
            return
        now_mono = time.monotonic()
        stamp_ros = self.get_clock().now().to_msg()

        # Default hover-hold goal if operator hasn't published `/ijrr_aero/goal_pose` yet
        goal_active = self.goal_enu is not None
        target_goal = self.goal_enu if goal_active else np.array([self.pos_enu[0], self.pos_enu[1], self.cfg.flight_altitude_enu_m])

        out = self.engine.step_10hz_plan(now_mono, self.pos_enu, self.vel_enu, target_goal)
        self.op_lat_ring.append(out.operator_ms)
        self.plan_lat_ring.append(out.total_plan_ms)
        if len(self.op_lat_ring) > 100:
            self.op_lat_ring.pop(0)
            self.plan_lat_ring.pop(0)

        # Check goal arrival
        dist_goal = float(np.linalg.norm(target_goal[:2] - self.pos_enu[:2]))
        if (not goal_active) or dist_goal <= self.goal_radius:
            u_xy = np.zeros(2, dtype=np.float64)
            a_ff = np.zeros(2, dtype=np.float64)
        else:
            u_xy = out.u_cmd_xy_enu
            a_ff = out.a_ff_xy_enu

        vz_cmd = float(np.clip(1.4 * (target_goal[2] - self.pos_enu[2]), -0.8, 0.8))
        yaw_des = math.atan2(u_xy[1], u_xy[0]) if (self.align_yaw and np.linalg.norm(u_xy) > 0.35) else 0.0

        # 1. Publish planned velocity + wind feedforward acceleration
        cmd = TwistStamped()
        cmd.header.stamp = stamp_ros
        cmd.header.frame_id = "odom"
        cmd.twist.linear.x = float(u_xy[0])
        cmd.twist.linear.y = float(u_xy[1])
        cmd.twist.linear.z = vz_cmd
        cmd.twist.angular.x = float(a_ff[0])
        cmd.twist.angular.y = float(a_ff[1])
        cmd.twist.angular.z = float(yaw_des)
        self.pub_cmd.publish(cmd)

        # 2. Publish exact float32 ESDF patch for 50 Hz Safety Bridge CBF
        lw = out.local_world
        ny, nx = lw.esdf.shape
        esdf_msg = Float32MultiArray()
        header_meta = np.array([lw.x_min, lw.y_min, lw.dx, float(ny), float(nx)], dtype=np.float32)
        esdf_msg.data = np.concatenate([header_meta, lw.esdf.astype(np.float32).ravel()]).tolist()
        self.pub_esdf.publish(esdf_msg)

        # 3. Publish RViz2 risk heatmap, rollout path, wind arrow, and JSON telemetry
        self._publish_rviz(stamp_ros, out)
        diag = {
            "t_mono": now_mono,
            "mode": self.cfg.planner_mode,
            "goal_active": goal_active,
            "dist_goal_m": round(dist_goal, 3),
            "w_dob_xy": [round(float(out.w_dob_xy_enu[0]), 3), round(float(out.w_dob_xy_enu[1]), 3)],
            "w_amb_xy": [round(float(out.w_amb_xy_enu[0]), 3), round(float(out.w_amb_xy_enu[1]), 3)],
            "w_ahead_peak_mps": round(out.w_ahead_peak_mps, 3),
            "pred_q_min_m": round(out.pred_q_min_m, 4),
            "q_aci_m": round(out.q_aci_offset_m, 4),
            "d_esdf_m": round(out.d_esdf_here_m, 4),
            "op_ms": round(out.operator_ms, 2),
            "plan_ms": round(out.total_plan_ms, 2),
            "device": out.backend_device,
        }
        s_msg = String()
        s_msg.data = json.dumps(diag)
        self.pub_diag.publish(s_msg)

    def _publish_rviz(self, stamp_ros, out) -> None:
        lw = out.local_world
        ny, nx = out.risk_mode0_grid.shape

        grid = OccupancyGrid()
        grid.header.stamp = stamp_ros
        grid.header.frame_id = "odom"
        grid.info.resolution = float(lw.dx)
        grid.info.width = nx
        grid.info.height = ny
        grid.info.origin.position.x = float(lw.x_min)
        grid.info.origin.position.y = float(lw.y_min)
        grid.info.origin.position.z = float(self.pos_enu[2] - 0.15)
        grid.info.origin.orientation.w = 1.0
        # Map clearance [r_prot .. r_prot + 1.2m] -> risk [100 .. 0]
        risk_pct = np.clip((1.0 - (out.risk_mode0_grid - self.cfg.r_prot_m) / 1.20) * 100.0, 0.0, 100.0).astype(np.int8)
        grid.data = risk_pct.ravel().tolist()
        self.pub_grid.publish(grid)

        path_msg = NavPath()
        path_msg.header.stamp = stamp_ros
        path_msg.header.frame_id = "odom"
        for pt in out.traj_xy_enu:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(pt[0])
            ps.pose.position.y = float(pt[1])
            ps.pose.position.z = float(self.pos_enu[2])
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.pub_path.publish(path_msg)

        mk = Marker()
        mk.header.stamp = stamp_ros
        mk.header.frame_id = "odom"
        mk.ns = "probeflow_wind"
        mk.id = 1
        mk.type = Marker.ARROW
        mk.action = Marker.ADD
        w_mag = float(np.linalg.norm(out.w_amb_xy_enu))
        yaw_w = math.atan2(out.w_amb_xy_enu[1], out.w_amb_xy_enu[0]) if w_mag > 0.1 else 0.0
        mk.pose.position.x = float(self.pos_enu[0])
        mk.pose.position.y = float(self.pos_enu[1])
        mk.pose.position.z = float(self.pos_enu[2] + 0.45)
        mk.pose.orientation.z = math.sin(0.5 * yaw_w)
        mk.pose.orientation.w = math.cos(0.5 * yaw_w)
        mk.scale.x = max(0.15, 0.25 * w_mag)
        mk.scale.y = 0.06
        mk.scale.z = 0.06
        mk.color.a = 0.9
        mk.color.r = 0.15
        mk.color.g = 0.85
        mk.color.b = 0.95
        self.pub_wind.publish(mk)

    def _timer_status_log(self) -> None:
        now_m = time.monotonic()
        odom_ok = self.have_odom and (now_m - self.last_odom_mono) < 0.25
        lidar_ok = (now_m - self.last_lidar_mono) < 0.40
        op_p50 = float(np.median(self.op_lat_ring)) if self.op_lat_ring else 0.0
        pl_p50 = float(np.median(self.plan_lat_ring)) if self.plan_lat_ring else 0.0
        pl_p99 = float(np.quantile(self.plan_lat_ring, 0.99)) if self.plan_lat_ring else 0.0
        w_amb = self.engine.latest_local_world.w_inf if self.engine.latest_local_world is not None else np.zeros(2)
        self.get_logger().info(
            f"[STATUS] Odom={'OK' if odom_ok else 'WAIT'} | LiDAR={'OK' if lidar_ok else 'WAIT'} | "
            f"pos=({self.pos_enu[0]:.2f},{self.pos_enu[1]:.2f},{self.pos_enu[2]:.2f})m | "
            f"w_amb=({w_amb[0]:.1f},{w_amb[1]:.1f})m/s | q_aci={self.engine.cal.q_aci:+.3f}m | "
            f"Op P50={op_p50:.1f}ms | Loop P50/P99={pl_p50:.1f}/{pl_p99:.1f}ms"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AGFNOPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
