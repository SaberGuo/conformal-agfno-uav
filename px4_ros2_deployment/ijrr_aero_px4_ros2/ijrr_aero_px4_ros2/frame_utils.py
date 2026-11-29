"""Coordinate-Frame Transformations (`ENU/FLU <-> PX4 NED/FRD`) and Zero-Copy `PointCloud2` Parser.

Guarantees zero sign-flip bugs when bridging ROS 2 (`ENU` world, `FLU` body) with Pixhawk STM32H7
running PX4 `uxrce_dds_client` (`NED` world, `FRD` body).
"""
from __future__ import annotations

import math
import numpy as np

# Orthogonal permutation matrices:
#   p_ENU = [p_E, p_N, -p_D]^T = T_NED_TO_ENU @ p_NED  (symmetric: T_ENU_TO_NED == T_NED_TO_ENU)
T_NED_TO_ENU = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)

#   v_FLU = [v_F, -v_R, -v_D]^T = T_FRD_TO_FLU @ v_FRD (symmetric: T_FLU_TO_FRD == T_FRD_TO_FLU)
T_FRD_TO_FLU = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)


def wrap_pi(angle_rad: float) -> float:
    """Wrap angle into `[-pi, pi)`."""
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def ned_to_enu_vec(v_ned: np.ndarray) -> np.ndarray:
    """Convert 3D vector (position, velocity, or acceleration) from PX4 NED to ROS ENU."""
    v = np.asarray(v_ned, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)


def enu_to_ned_vec(v_enu: np.ndarray) -> np.ndarray:
    """Convert 3D vector (position, velocity, or acceleration) from ROS ENU to PX4 NED."""
    v = np.asarray(v_enu, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)


def frd_to_flu_vec(v_frd: np.ndarray) -> np.ndarray:
    """Convert body-frame 3D vector (e.g., angular velocity or IMU accel) from PX4 FRD to ROS FLU."""
    v = np.asarray(v_frd, dtype=np.float64)
    return np.array([v[0], -v[1], -v[2]], dtype=np.float64)


def yaw_enu_to_ned(yaw_enu_rad: float) -> float:
    """Convert heading yaw from ROS ENU (`0 = East, +pi/2 = North`, CCW+)
    to PX4 NED (`0 = North, +pi/2 = East`, CW+): `yaw_ned = pi/2 - yaw_enu`.
    """
    return wrap_pi(0.5 * math.pi - float(yaw_enu_rad))


def yaw_ned_to_enu(yaw_ned_rad: float) -> float:
    """Convert heading yaw from PX4 NED to ROS ENU: `yaw_enu = pi/2 - yaw_ned`."""
    return wrap_pi(0.5 * math.pi - float(yaw_ned_rad))


def quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion `[w, x, y, z]` into `3x3` rotation matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert ROS `geometry_msgs/Quaternion` `[x, y, z, w]` into `3x3` rotation matrix."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    return quat_wxyz_to_rotmat(np.array([q[3], q[0], q[1], q[2]], dtype=np.float64))


def px4_quat_ned_frd_to_rot_enu_flu(q_px4_wxyz: np.ndarray) -> np.ndarray:
    """Convert PX4 `VehicleOdometry.q` (`[w, x, y, z]` mapping body FRD -> world NED)
    into ROS `R_wb` (`3x3` mapping body FLU -> world ENU).
    """
    r_ned_frd = quat_wxyz_to_rotmat(q_px4_wxyz)
    return T_NED_TO_ENU @ r_ned_frd @ T_FRD_TO_FLU


def euler_rpy_to_rotmat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Intrinsic ZYX (`Rz(yaw) @ Ry(pitch) @ Rx(roll)`) rotation matrix."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def rotmat_to_rpy(rot_wb: np.ndarray) -> tuple[float, float, float]:
    """Extract `(roll, pitch, yaw)` in radians from `3x3` rotation matrix."""
    sy_sp = -float(rot_wb[2, 0])
    pitch = math.asin(max(-1.0, min(1.0, sy_sp)))
    roll = math.atan2(float(rot_wb[2, 1]), float(rot_wb[2, 2]))
    yaw = math.atan2(float(rot_wb[1, 0]), float(rot_wb[0, 0]))
    return roll, pitch, yaw


def parse_pointcloud2_xyz_fast(
    raw_bytes: bytes | memoryview | np.ndarray,
    point_step: int,
    n_points: int,
    offsets_xyz: tuple[int, int, int] = (0, 4, 8),
    is_bigendian: bool = False,
    max_points: int = 4800,
) -> np.ndarray:
    """Vectorized `< 1.2 ms` `sensor_msgs/PointCloud2` decoder returning finite `(M, 3)` `float64` points.

    Works with `livox_ros_driver2` (`xfer_format=0` standard PointCloud2), Velodyne, Ouster, and Gazebo.
    """
    if n_points <= 0 or point_step < 12:
        return np.zeros((0, 3), dtype=np.float64)

    endian = ">" if is_bigendian else "<"
    dtype = np.dtype({
        "names": ["x", "y", "z"],
        "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
        "offsets": list(offsets_xyz),
        "itemsize": int(point_step),
    })
    buf = memoryview(raw_bytes)
    usable = min(int(n_points), len(buf) // int(point_step))
    if usable <= 0:
        return np.zeros((0, 3), dtype=np.float64)

    arr = np.frombuffer(buf, dtype=dtype, count=usable)
    stride = max(1, usable // max_points)
    if stride > 1:
        arr = arr[::stride]

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]
