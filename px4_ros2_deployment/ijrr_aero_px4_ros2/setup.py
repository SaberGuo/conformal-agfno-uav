from glob import glob
import os
from setuptools import find_packages, setup

package_name = "ijrr_aero_px4_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "weights"), glob("weights/*.npz")),
    ],
    install_requires=["setuptools", "numpy", "PyYAML"],
    zip_safe=True,
    maintainer="Autonomous Aerial Robotics Group",
    maintainer_email="saber.guo@gmail.com",
    description="Onboard PX4 (STM32H7) + ROS 2 Humble deployment package for AG-FNO + RS-ACI wind-aware quadrotor navigation.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "ag_fno_planner_node = ijrr_aero_px4_ros2.ag_fno_planner_node:main",
            "px4_safety_bridge_node = ijrr_aero_px4_ros2.px4_safety_bridge_node:main",
        ],
    },
)
