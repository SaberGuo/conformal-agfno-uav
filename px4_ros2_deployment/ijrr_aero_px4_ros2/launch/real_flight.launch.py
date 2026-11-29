"""ROS 2 Humble Launch File for Real-World PX4 (STM32H7) + Livox Mid-360 Flight Validation."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("ijrr_aero_px4_ros2")
    default_cfg = os.path.join(pkg_share, "config", "px4_real_robot_params.yaml")

    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value=default_cfg,
        description="Absolute path to px4_real_robot_params.yaml",
    )
    mode_arg = DeclareLaunchArgument(
        "planner_mode",
        default_value="ag_fno_hybrid_ours",
        description="ag_fno_hybrid_ours | ag_fno_wide_cbf_ablation | pure_cnn_hybrid | dob_wind_mppi | ego_static",
    )
    bridge_arg = DeclareLaunchArgument(
        "bridge_mode",
        default_value="px4_uxrce",
        description="px4_uxrce (px4_msgs NED) or mavros2 (ENU)",
    )
    shadow_arg = DeclareLaunchArgument(
        "shadow_mode",
        default_value="false",
        description="If true, runs perception/AG-FNO/RS-ACI and logs telemetry without commanding actuators",
    )

    cfg = LaunchConfiguration("config_file")
    planner_node = Node(
        package="ijrr_aero_px4_ros2",
        executable="ag_fno_planner_node",
        name="ag_fno_planner_node",
        output="screen",
        parameters=[
            cfg,
            {
                "planner_mode": LaunchConfiguration("planner_mode"),
                "bridge_mode": LaunchConfiguration("bridge_mode"),
                "shadow_mode": LaunchConfiguration("shadow_mode"),
            },
        ],
    )

    safety_bridge_node = Node(
        package="ijrr_aero_px4_ros2",
        executable="px4_safety_bridge_node",
        name="px4_safety_bridge_node",
        output="screen",
        parameters=[
            cfg,
            {
                "planner_mode": LaunchConfiguration("planner_mode"),
                "bridge_mode": LaunchConfiguration("bridge_mode"),
                "shadow_mode": LaunchConfiguration("shadow_mode"),
            },
        ],
    )

    return LaunchDescription([
        config_arg,
        mode_arg,
        bridge_arg,
        shadow_arg,
        planner_node,
        safety_bridge_node,
    ])
