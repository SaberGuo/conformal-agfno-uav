# Stage-5 实机闭环验证完整实施方案（Pixhawk STM32H7 + Ubuntu 22.04 ROS 2 Humble）

本文档面向 IJRR 论文 **Stage-5 真机飞行实验（Real-World Flight Validation）**，针对您的目标硬件平台 **PX4 飞控（Pixhawk STM32H7 系列，如 Pixhawk 6C / 6X / Cube Orange+）+ 机载电脑（Ubuntu 22.04 LTS + ROS 2 Humble）+ 机载三维激光雷达（如 Livox Mid-360）**，提供从硬件链路、PX4 参数整定、坐标系严格对齐、气动参数在轨标定，到 **P0–P4 五阶段零炸机风险渐进试飞矩阵** 与 **IJRR 论文实机图表产出** 的完整可执行方案。

配套可直接上机编译运行的 ROS 2 功能包位于：`px4_ros2_deployment/ijrr_aero_px4_ros2/`。

---

## 1. 机载硬件与软件系统拓扑

### 1.1 硬件连接架构

```text
+-----------------------------------------------------------------------------------+
|                        机载电脑 (Ubuntu 22.04 + ROS 2 Humble)                      |
|  Jetson Orin NX/Nano (CUDA FP16 ~4ms) 或 x86 i7/NUC (单核 CPU NumPy ~28ms < 100ms) |
|                                                                                   |
|  [livox_ros_driver2] ---> [FAST-LIO2 / VIO] ---> /Odometry (50-100Hz, ENU/FLU)    |
|         | (10Hz PointCloud2)        |                                             |
|         v                           v                                             |
|  +-----------------------------------------------------------------------------+  |
|  | ag_fno_planner_node (8.3-10 Hz 规划主节点, Python/PyTorch/NumPy 自动切换)   |  |
|  |  1) 零拷贝 PointCloud2 体素滤波 + 实心障碍栅格累积 + 0.20m 晶格对齐局部 ESDF |  |
|  |  2) 本体比力/倾角气动阻力反演 -> TrajectoryWindProbeBuffer (无风速计!)      |  |
|  |  3) ProbeFlow 盲区流场补全 + 5 模态 AG-FNO 净空算子 + RS-ACI 在线共形校准   |  |
|  |  4) Hybrid MPPI + 精确离散伴随梯度精修 -> 发布 14 步前瞻速度/加速度参考轨迹  |  |
|  +-----------------------------------------------------------------------------+  |
|                                     | /ijrr_aero/cmd_trajectory (10 Hz)           |
|                                     v                                             |
|  +-----------------------------------------------------------------------------+  |
|  | px4_safety_bridge_node (50 Hz 实时安全桥接与有限状态机监督器)               |  |
|  |  - 56ms 因果前向状态预测: p_hat = p_meas + tau_tot * v_meas                  |  |
|  |  - 50 Hz 薄层应急几何 CBF 护盾 (h <= 0.22 m，避免窄门壁面震荡)               |  |
|  |  - 三维电子围栏 (Geofence) + 看门狗超时自动刹车悬停 + ENU <-> NED 严格变换  |  |
|  +-----------------------------------------------------------------------------+  |
+-------------------------------------|---------------------------------------------+
                                      | UART (TELEM2 @ 921600/3000000) 或 Ethernet UDP 8888
                                      | Micro-XRCE-DDS-Agent (推荐) 或 MAVROS2
                                      v
+-----------------------------------------------------------------------------------+
|                Pixhawk STM32H7 (PX4 v1.14 / v1.15, EKF2 + SE(3)/INDI 内环)         |
|  - 接收 50 Hz TrajectorySetpoint (NED 速度 + 风前馈加速度 + 高度保持 + 偏航)       |
|  - 遥控器拨杆一键切入/切出 Offboard (RC_MAP_OFFB_SW)，飞手随时可一键夺权回 Position |
+-----------------------------------------------------------------------------------+
```

### 1.2 推荐传感器与起飞重量区间
- **机架规格**：轴距 `250–380 mm` 带全包桨保（Propeller Guards）四旋翼，外包保护半径实测值写入 `config/px4_real_robot_params.yaml` 中的 `r_prot_m`（例如桨保外径 `76 cm` 则设 `r_prot_m: 0.38`；与论文一致可设 `0.42`）。**强烈建议实机试飞全系配备全包桨保 + EPP 泡沫立柱障碍物**，使基线算法碰撞实验做到**零损桨、零伤机**。
- **激光雷达与里程计**：`Livox Mid-360`（`10 Hz` 点云，内置 IMU 直接运行 `FAST-LIO2` 输出高频无漂移局部里程计 `/Odometry`，并通过外部视觉里程计接口喂给 PX4 `EKF2`）。室内亦可兼容 OptiTrack/Vicon 动捕（但注意：动捕仅作为真值记录与里程计源，**严禁给本算法传入任何环境地图或外部风速计信号**，以保持论文“零风速计、纯在线感知”的核心卖点）。

---

## 2. PX4（STM32H7）关键固件参数配置表

在 QGroundControl（QGC）中连接 Pixhawk STM32H7，在试飞前核对以下关键参数：

| 参数分类 | PX4 参数名 | 推荐设置值 | 物理与安全作用说明 |
| :--- | :--- | :---: | :--- |
| **DDS 通信桥接** | `UXRCE_DDS_CFG` | `102` (`TELEM2`) 或以太网 | STM32H7 原生支持高速 `uxrce_dds_client` |
| **串口波特率** | `SER_TEL2_BAUD` | `921600` 或 `3000000` | 保证 `50–100 Hz` 里程计与 `50 Hz` 控制指令零丢包 |
| **时间戳同步** | `UXRCE_DDS_SYNCC` | `1` | 开启机载电脑与 STM32H7 微秒级时钟偏移同步 |
| **外部里程计融合** | `EKF2_EV_CTRL` | `15` (Pos+Vel+Yaw) | 融合 `FAST-LIO2` 视觉/激光里程计（写入 `/fmu/in/vehicle_visual_odometry`） |
| **高度基准源** | `EKF2_HGT_REF` | `3` (Vision/LiDAR) | 避免强横风/风扇射流引起气压计静压突变导致掉高！**（极关键）** |
| **最大水平速度** | `MPC_XY_VEL_MAX` | `3.0` m/s | 限制硬件实验安全速度上限（P2–P3 阶段建议先设 `2.2` m/s） |
| **最大水平加速度** | `MPC_ACC_HOR` | `4.0` m/s² | 匹配规划器与安全桥接器的加速度饱和限幅 |
| **空中最大倾角** | `MPC_TILTMAX_AIR` | `35.0` deg | 允许无人机在 `8–9 m/s` 强风下建立足够抗风横滚配平角 |
| **Offboard 超时** | `COM_OF_LOSS_T` | `0.3` s | 机载电脑断连超过 `0.3 s` 飞控底层立即切出 Offboard 进入 Hold |
| **Offboard 失联动作** | `COM_OBL_RC_ACT` | `0` (`Position` 模式) | 遥控器在线时失联立即退回定点悬停模式 |
| **遥控器切模式通道** | `RC_MAP_OFFB_SW` | 绑定独立三段/二段拨杆 | **严禁代码自动解锁电机！** 一律由安全员起飞悬停稳后拨杆切入 Offboard |

> **关键防坑提醒（气压计风压效应）**：工业强风扇或街角强剪切气流吹过机身时，伯努利效应会导致飞控气压计读数瞬间跳变 `0.5–1.5 m`！务必将 `EKF2_HGT_REF` 设为激光/视觉里程计或下视测距仪（Rangefinder），切勿在强风风扇前使用纯气压定高。

---

## 3. 坐标系严格映射契约（杜绝实机首飞方向反相！）

本部署包内部计算统一采用论文中的 **ROS 标准世界系 `ENU`（东 $x$-北 $y$-天 $z$）与机体系 `FLU`（前 $x$-左 $y$-上 $z$）**。当 `bridge_mode: "px4_uxrce"` 直连 PX4 原生 `px4_msgs` 时，`px4_safety_bridge_node` 自动执行严格正交变换：

1. **位置与速度（`ENU` $\leftrightarrow$ `NED`）**：
   $$\mathbf{p}_{\mathrm{NED}} = \begin{bmatrix} p_{y,\mathrm{ENU}} \\ p_{x,\mathrm{ENU}} \\ -p_{z,\mathrm{ENU}} \end{bmatrix}, \qquad \mathbf{v}_{\mathrm{NED}} = \begin{bmatrix} v_{y,\mathrm{ENU}} \\ v_{x,\mathrm{ENU}} \\ -v_{z,\mathrm{ENU}} \end{bmatrix}$$
2. **姿态四元数与偏航角**：
   $$\psi_{\mathrm{NED}} = \mathrm{wrap}_{[-\pi, \pi]}\!\left(\frac{\pi}{2} - \psi_{\mathrm{ENU}}\right), \qquad \mathbf{R}_{W,\mathrm{ENU}}^{B,\mathrm{FLU}} = \mathbf{T}_{\mathrm{NED}\to\mathrm{ENU}}\,\mathbf{R}_{W,\mathrm{NED}}^{B,\mathrm{FRD}}\,\mathbf{T}_{\mathrm{FLU}\to\mathrm{FRD}}$$
3. **上电免装桨必做手检（P0-Check）**：部署包内置命令行诊断模式，不装螺旋桨手举飞机向前倾、向左倾、靠近前方纸箱时，终端实时打印 `d_esdf`、`w_dob_enu` 与 `CBF` 推斥速度矢量方向，**100% 肉眼确认方向正确后再装桨起飞**。

---

## 4. 五阶段零风险渐进实机验证规程（P0 $\to$ P4）

为兼顾实验绝对安全与 IJRR 审稿人看重的严谨定量消融，按以下五个阶段推进（总计约 **4–6 个实验日**即可拿齐全部实机数据）：

### 阶段 P0：桌面卸桨闭环与坐标极性核验（0.5 天）
1. **卸下全部四支螺旋桨**，启动 `Micro-XRCE-DDS-Agent`（或 `MAVROS2`）、`livox_ros_driver2`、`FAST-LIO2` 与本部署包 `real_flight.launch.py`（默认 `auto_arm: false`、`enable_actuator_output: true`）。
2. 检查三项硬指标：
   - `ros2 topic hz /fmu/in/trajectory_setpoint` 稳定在 **`49–51 Hz`**；
   - `ag_fno_planner_node` 单帧推理耗时（终端每 `2 s` 打印 P50/P99）：Orin GPU FP16 `< 10 ms`，x86/ARM 纯 CPU NumPy `< 45 ms`（严格小于 `100 ms` 预算）；
   - **极性手检**：在飞机正前方 `0.55 m` 处放置一块纸板，确认日志中 `cbf_intervened = True` 且输出的 `u_safe_enu.x < 0`（向后推离障碍物），转换成 `NED` 后对应的俯仰动作为机头上仰后退。
3. **断连故障注入测试**：手动 `Ctrl+C` 杀掉 `ag_fno_planner_node`，验证 `px4_safety_bridge_node` 在 `250 ms` 内自动跳转至 `FAILSAFE_BRAKE` 状态并持续向 PX4 发送零速原地悬停指令。

---

### 阶段 P1：2 分钟悬停与单风扇气动阻力系数在轨标定（0.5 天）
不同真机的质量 $m$、悬停油门比 $T_{\mathrm{hover}}$、桨盘 H-drag 系数 $c_1$ 与机身迎风阻尼 $c_2$ 与仿真机存在差异。无需风洞，只需在室内做两组各 `25 s` 的定点悬停：
1. **静风悬停 `25 s`**：开启黑匣子日志，飞手在 `Position` 模式下离地 `1.35 m` 稳定悬停，标定真实悬停比力偏置与 IMU 安装微倾角 $(\Delta\phi_0, \Delta\theta_0)$。
2. **已知风速定点抗风悬停 `25 s`**：开启工业轴流鼓风机对准悬停点（用手持叶轮风速计在悬停位置测一次真值风速 $W_{\mathrm{ref}}$，如 `5.5 m/s` 和 `7.5 m/s` 两档；**注意手持风速计仅用于此次离线标定和论文真值对照，正式飞行全程撤除！**），无人机自动横滚配平顶风悬停。
3. 运行部署包自带的一键标定脚本：
   ```bash
   python3 scripts/calibrate_airframe_aero.py \
     --calm_log ~/ijrr_flight_logs/p1_calm_hover.jsonl \
     --wind_logs ~/ijrr_flight_logs/p1_wind_5p5.jsonl:5.5 ~/ijrr_flight_logs/p1_wind_7p5.jsonl:7.5 \
     --out_yaml config/airframe_calibrated.yaml
   ```
   脚本自动最小二乘拟合 $(c_1, c_2, \Delta\phi_0, \Delta\theta_0)$ 并输出风速反演 RMSE（目标 `< 0.55 m/s`）。

---

### 阶段 P2：Shadow-Mode（影子模式）盲角流场反演与在线共形验证（0.5 天）
在把控制权交给神经算子前，将参数设为 `shadow_mode: true`：
- **实验方式**：安全员用遥控器以 `1.2–1.8 m/s` 手动操纵无人机从挡风隔板后方飞出，穿过工业风扇制造的横风剪切区及 `1.50 m` 窄门；此时 `ag_fno_planner_node` 实时运行 `ProbeFlow + AG-FNO + RS-ACI` 并记录预测的动态净空 $\hat{q}_{\mathrm{cal}}$，但不接管飞控。
- **直接产出的 IJRR 实机结果（对应论文 Stage-1 & Stage-3 真机复现）**：
  1. 实测验证无人机在屏风后静风区仅靠过去 `3.5–9.0 s` 轨迹探针与雷达几何，提前重构前方盲角横风射流的精度；
  2. 实测验证真实传感器噪声与地面效应下 `RS-ACI` 在线共形越界率是否收敛在目标 $\alpha = 10\%$ 附近（验证 **Proposition 1 & 2** 在真实物理世界的有效性！）。

---

### 阶段 P3：室内可控风扇阵列双陷阱对比基准实验（2 天 —— IJRR 实机核心主表）
用轻质 KT 板 / 挡风布 + **2 台工业大功率鼓风机（出口风速 `7.5–9.0 m/s`）** + **直径 `30 cm` 高 `2.0 m` 的软质 EPP 泡沫圆柱**（即使擦碰也绝不伤桨），1:1 物理复现论文中的两大标志性气动陷阱：

#### 场景 A：物理 `Trap 1`（屏风盲角静风 $\to$ `7.5 m/s` 强横风剪切 + 下风侧泡沫立柱）
- **场地布置**（`10 m × 5 m` 室内场地即可）：
  - `x = 0.0 m` 起点悬停在 `3.5 m` 长挡风墙后（实测静风 `< 0.6 m/s`）；
  - `x = 3.5 m` 盲角出口右侧架设 2 台并联工业鼓风机，产生沿 `-y` 方向宽 `2.2 m`、核心风速 `7.5 m/s` 的强横风剪切带；
  - 在盲角出口下风侧 `(x = 4.9 m, y = -0.55 m)` 竖立一根软质 EPP 泡沫圆柱，终点设于 `(x = 7.8 m, y = 0.0 m)`。
- **预期物理现象（高速摄像机俯拍/侧拍极具视觉冲击力！）**：
  - `Static ESDF (EGO-style)` 与 `Reactive DOB + MPPI`：在墙后 `DOB` 估计风速接近 `0`，贴着中心线直冲出盲角，跨过剪切线瞬间尚未建立横滚角，产生 `30–40 cm` 下风向突防漂移直接撞向泡沫柱；
  - `AG-FNO + ProbeFlow + RS-ACI + Thin CBF (Ours)`：依靠起飞前/入巷前暴露探针记忆与 `AG-FNO` 盲角净空侵蚀预测，在**尚未飞出挡风墙前 `0.8–1.2 m` 处自动向上风侧（`+y`）预偏航/预蟹行（Upwind Pre-Crabbing）**，出墙瞬间稳稳切过剪切层绕开泡沫柱！

#### 场景 B：物理 `Trap 2`（`1.45–1.50 m` 窄门顺风/斜风射流 + 门后 `2.2 m` 分流泡沫柱）
- **场地布置**：两扇泡沫屏风构成宽 `1.48 m` 窄门（对保护半径 `0.40 m` 的飞机单侧几何余量仅 `0.34 m`），门前顺偏斜风鼓风机加速穿过门洞，门后 `2.2 m` 正中央放置一根泡沫分流柱。
- **对比方法与重复次数**（同电池电压区间 `3.85–4.15V/cell` 控制变量）：
  1. `Baseline 1`: `Static ESDF + Hybrid/EGO`（零风场感知，`config` 中设 `mode: "ego_static"`）× `8` 架次
  2. `Baseline 2`: `Reactive DOB + Wind-ESDF + MPPI + Thin CBF`（`mode: "dob_wind_mppi"`）× `8` 架次
  3. `Ablation`: `AG-FNO + Wide CBF (h <= 0.65m)` × `5` 架次（实机展示窄门内宽层 CBF 推斥震荡现象！）
  4. `Proposed`: `AG-FNO + ProbeFlow + RS-ACI + Hybrid + Thin CBF`（`mode: "ag_fno_hybrid_ours"`）× `8` 架次
- **速度阶梯**：先以 `v_ref = 1.3 m/s` 跑通全组，再升至 `v_ref = 2.0–2.4 m/s` 拉开显著性能差距。

---

### 阶段 P4：室外真实建筑转角 / 树林自然阵风穿行演示（1 天 —— IJRR 封神外场视频）
- **场地选择**：校园/园区两栋楼宇之间的狭长风道出口（自然狭管效应阵风 `4–8 m/s`）或包含 `15–30` 棵树干的自然小树林（`25–35 m` 航程）。
- **配置**：纯机载 `Livox Mid-360` + `FAST-LIO2` + `ag_fno_hybrid_ours`，零外部定位、零风速计、零先验地图，连续自动穿行 `5` 架次，录制机载第一视角 RViz2 实时 `5` 模态气动净空场热力图叠加第三视角无人机抗风机动高清视频作为 IJRR Multimedia Extension 附件。

---

## 5. 上机编译、启动与一键数据分析操作手册

### 5.1 机载电脑（Ubuntu 22.04 + ROS 2 Humble）环境准备
将打包好的 `ijrr_px4_ros2_deployment.zip` 拷贝至机载电脑并解压：

```bash
mkdir -p ~/ijrr_ws/src
unzip ijrr_px4_ros2_deployment.zip -d ~/ijrr_ws/src/

# 安装系统依赖（ROS 2 Humble 基础消息与 Python 科学计算库）
sudo apt update && sudo apt install -y \
  ros-humble-sensor-msgs ros-humble-nav-msgs ros-humble-geometry-msgs \
  ros-humble-visualization-msgs ros-humble-tf2-ros python3-numpy python3-yaml

# 若使用 PX4 原生 uXRCE-DDS 模式，确保工作区中包含同固件版本的 px4_msgs；
# 若使用 MAVROS2 模式，安装 ros-humble-mavros ros-humble-mavros-msgs 即可。
cd ~/ijrr_ws
colcon build --symlink-install
source install/setup.bash
```

### 5.2 上机前自检（无需真机飞控即可验证全链路推理耗时与输出）
在机载电脑上直接运行内置自检脚本（验证本机 CPU / Orin GPU 推理延迟、权重完整性、`ENU <-> NED` 变换及故障保护状态机）：
```bash
python3 ~/ijrr_ws/src/px4_ros2_deployment/scripts/self_test_onboard_loopback.py
```
确认输出 `ALL HARDWARE PREFLIGHT CHECKS PASSED` 且单帧总耗时 `< 60 ms`。

### 5.3 实飞四终端标准启动流程
- **终端 1（飞控通信桥）**：
  ```bash
  # 模式 A: Micro-XRCE-DDS (串口 TELEM2)
  MicroXRCEAgent serial --dev /dev/ttyTHS0 -b 921600
  # （或模式 B: ros2 launch mavros px4.launch fcu_url:=/dev/ttyACM0:921600）
  ```
- **终端 2（激光雷达与里程计）**：
  ```bash
  ros2 launch livox_ros_driver2 msg_MID360_launch.py xfer_format:=0
  # 并在另一标签页启动 FAST-LIO2 输出 /Odometry 并转发给 PX4 EKF2
  ```
- **终端 3（启动本文气动净空算子规划器与 50 Hz 安全桥接器）**：
  ```bash
  source ~/ijrr_ws/install/setup.bash
  ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py \
    config_file:=/home/$USER/ijrr_ws/src/px4_ros2_deployment/ijrr_aero_px4_ros2/config/px4_real_robot_params.yaml
  ```
- **终端 4（起飞与触发任务）**：
  1. 飞手用遥控器在 `Position` 模式下手动起飞悬停在起点 `(0, 0, 1.35 m)`；
  2. 确认终端 3 打印 `[READY] LiDAR OK | Odom OK | Operator P50 = XX.X ms`；
  3. 触发任务起点锁定并拨动遥控器 `Offboard` 拨杆（任意时刻拨回 `Position` 即可人工接管）：
     ```bash
     ros2 topic pub --once /ijrr_aero/goal_pose geometry_msgs/msg/PoseStamped \
       "{header: {frame_id: 'odom'}, pose: {position: {x: 7.8, y: 0.0, z: 1.35}, orientation: {w: 1.0}}}"
     ```

### 5.4 落地后一键生成 IJRR 论文实机统计表与轨迹对比图
每次飞行自动在 `~/ijrr_flight_logs/` 生成时间戳命名的 `.jsonl` 高频黑匣子文件。飞行结束后直接运行：
```bash
python3 ~/ijrr_ws/src/px4_ros2_deployment/scripts/analyze_flight_logs.py \
  --log_dir ~/ijrr_flight_logs \
  --out_dir ~/ijrr_flight_logs/report
```
自动汇总各基线方法的 **成功率、碰撞率、最小障碍净空 $d_{\min}$、盲角横风最大侧偏 $\Delta y_{\max}$、`RS-ACI` 实测覆盖率、机载算子 P50/P99 延迟**，并直接导出高分辨率论文配图 `fig10_stage5_real_world_flights.pdf/.png` 与 LaTeX `booktabs` 表格代码！
