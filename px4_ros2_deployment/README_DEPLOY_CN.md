# IJRR 机载实机部署包快速说明（`px4_ros2_deployment`）

目标平台：**Pixhawk STM32H7（PX4 v1.14 / v1.15） + 机载电脑（Ubuntu 22.04 LTS + ROS 2 Humble） + Livox Mid-360**

完整五阶段试飞规程与 PX4 参数整定表请查阅同目录下的 `STAGE5_REAL_ROBOT_VALIDATION_PLAN.md`。

---

## 1. 目录结构一览

```text
px4_ros2_deployment/
├── README_DEPLOY_CN.md                   # 本快速部署指南
├── STAGE5_REAL_ROBOT_VALIDATION_PLAN.md  # P0-P4 五阶段实机验证方案与 PX4 参数表
├── scripts/
│   ├── self_test_onboard_loopback.py     # P0 上机前免桨闭环、坐标极性与实时性一键自检
│   ├── calibrate_airframe_aero.py        # P1 2分钟静风/风扇悬停气动阻力系数标定工具
│   └── analyze_flight_logs.py            # P3/P4 黑匣子日志统计 + IJRR 图10 & LaTeX 表生成
└── ijrr_aero_px4_ros2/                   # 标准 ROS 2 Humble 功能包 (ament_python)
    ├── config/px4_real_robot_params.yaml # 全套飞控话题、电子围栏与五种对比算法配置
    ├── launch/real_flight.launch.py      # 一键启动 10Hz 规划器 + 50Hz 安全桥接器
    ├── weights/                          # 内置已训练好的 ProbeFlow (v2) 与 AG-FNO/CNN (v3) 权重
    └── ijrr_aero_px4_ros2/
        ├── core/                         # 完整气动算子、共形校准与混合伴随规划核心库
        ├── frame_utils.py                # 严格验证的 ENU/FLU <-> PX4 NED/FRD 变换 + 零拷贝点云解析
        ├── onboard_mission_core.py       # CUDA FP16 / CPU NumPy 自适应推理与持久实心障碍建图核心
        ├── ag_fno_planner_node.py        # 10 Hz 在线算子规划与 RViz2 热力图/风矢可视化节点
        └── px4_safety_bridge_node.py     # 50 Hz 延迟前向补偿 + 薄层 CBF + 电子围栏 + 双协议飞控桥
```

---

## 2. 三步上机流程

### 第一步：在机载电脑编译并运行免桨自检
```bash
mkdir -p ~/ijrr_ws/src
cp -r px4_ros2_deployment/ijrr_aero_px4_ros2 ~/ijrr_ws/src/
cd ~/ijrr_ws && colcon build --symlink-install
source install/setup.bash

# 跑通四项离线预检（验证极性、点云解码、5种算法模式与本机 P50/P99 耗时）
python3 px4_ros2_deployment/scripts/self_test_onboard_loopback.py
```

### 第二步：启动本文导航栈（支持命令行一键切换对比基线）
```bash
# 1) 本文完整方法 (ProbeFlow + AG-FNO + RS-ACI + Hybrid MPPI-Adjoint + Thin CBF)
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ag_fno_hybrid_ours

# 2) P2 阶段影子模式（飞手手飞，仅后台跑算子与在线共形校准记录日志，不发控制指令）
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ag_fno_hybrid_ours shadow_mode:=true

# 3) P3 阶段同场地对比基线切换：
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=dob_wind_mppi
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=pure_cnn_hybrid
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ego_static
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ag_fno_wide_cbf_ablation
```

### 第三步：发送终点并切入 Offboard
飞手在 `Position` 模式手动起飞悬停稳定后，发布目标点并拨动遥控器 `Offboard` 拨杆（任意时刻拨回 `Position` 立即人工接管）：
```bash
ros2 topic pub --once /ijrr_aero/goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'odom'}, pose: {position: {x: 7.8, y: 0.0, z: 1.35}, orientation: {w: 1.0}}}"
```
