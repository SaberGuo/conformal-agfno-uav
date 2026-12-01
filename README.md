# Conformal AG-FNO: Planner-Agnostic Aerodynamic Clearance Operators for Quadrotors in Non-Uniform Winds

**Xiao Guo, Zilong Zhang, Xuyang Fan, and Weijie Lou**  
*Institute of Unmanned System, Beihang University*

<p align="center">
  <img src="figures/fig0_system_overview.png" width="96%" alt="System Overview"/>
</p>

Official open-source implementation, pretrained operator checkpoints, Gazebo Harmonic 3D wind-plugin SITL suite, and onboard **PX4 + ROS 2 Humble (`Livox Mid-360` + Jetson Orin NX)** flight deployment package for **Planner-Agnostic Aerodynamic Clearance Operators**.

---

## Highlights

- **Anemometer-Free Proprioceptive Flow Completion (`ProbeFlow`)**: Reconstructs unseen ahead blind-corner shear layers and Venturi doorway jets purely from wake-debiased flight drag history and occluded LiDAR geometry (`20.7k` parameters, `88.8%` ahead wind MAE reduction over reactive DOBs).
- **Aperture-Gated Masked Local-Spectral Operator (`AG-FNO`)**: Eliminates narrow-doorway Fourier wall-smearing via a medial-ridge shock detector $\kappa_{\mathrm{ridge}}(\boldsymbol{\xi})$ and learnable medial-aperture gate $g_{\mathrm{ap}}$, halving narrow-throat spectral smearing bias and cutting zero-shot twofold fine-grid false-safe misses by `37.8%` over metric-receptive-field dilated CNNs (`~32.9k` parameters).
- **Regime-Stratified Adaptive Conformal Inference (`RS-ACI`)**: Operates directly on unclipped kinematic residuals to guarantee finite-sample pre-feedback conditional coverage and deterministic $\mathcal{O}(1/T)$ online adaptation under $L$-step delayed receding-horizon feedback across out-of-distribution storm gusts (`10.16 ± 0.37%` empirical miscoverage).
- **Planner-Agnostic Piecewise-Smooth Velocity-Basis Synthesis**: A single batched forward pass serves derivative-free **MPPI**, discrete-adjoint **NMPC**, and an aperture-gated bottleneck-clearance trust-region **Hybrid** planner (`75.0%` six-trap completion; `50.0%` [`18/36`] overall completion across `46.5 m` occluded 3D LiDAR forest corridors within a `95.1 ms` CPU P99 loop) above a non-oscillatory `50 Hz` thin **CBF** velocity filter (`0.22 m` skin).
- **Turnkey PX4 + ROS 2 Humble Deployment (`px4_ros2_deployment/`)**: Ready-to-fly `ament_python` package with strict ENU/FLU $\leftrightarrow$ PX4 NED/FRD transforms, `Livox Mid-360` solid-core raycasting, causal latency compensation, preflight loopback self-tests, and hover drag calibration scripts.

---

## Repository Structure

```text
conformal-agfno-uav/
├── src/                                  # Core 17D quadrotor + DOB plant, LBM-LES wind solver, ProbeFlow, AG-FNO, RS-ACI & planners
│   ├── quadrotor_plant.py                # Full-order rigid-body + 4-rotor ESC dynamics & SE(3)+DOB inner loop
│   ├── flow_worlds.py                    # D2Q9-LES Lattice-Boltzmann obstacle-modulated wind solver & ESDF engine
│   ├── stage1_wind_probe_estimator.py    # Wake-debiased trajectory probe ring buffer & ProbeFlowOperatorNet
│   ├── stage2_ag_fno.py                  # Aperture-Gated Masked Local-Spectral Neural Operator (AG-FNO)
│   ├── stage3_conformal_and_planners.py  # RS-ACI calibrator, 5-mode C1 velocity basis, MPPI / Adjoint NMPC / Hybrid + Thin CBF
│   ├── stage4_livox_longrange_sitl.py    # 46.5 m streaming 10 Hz Livox Mid-360 occluded forest SITL benchmark
│   └── run_*.py / plot_*.py              # End-to-end validation & figure reproduction scripts
├── results/                              # Pretrained ProbeFlow & AG-FNO weights (.npz) and benchmark summary JSONs
├── gpu_pipeline/                         # PyTorch GPU 3D AG-FNO training pipeline & binary Gazebo wind exporter
├── gazebo_sitl/                          # C++ Gazebo Harmonic SpatialAeroWindPlugin, ROS 2 RPC server & 9 3D SDF forest worlds
├── px4_ros2_deployment/                  # Onboard ROS 2 Humble + PX4 uXRCE-DDS package (`ijrr_aero_px4_ros2`) & flight tools
├── tests/                                # Unit & integration test suite (analytical gradients, ProbeFlow, RS-ACI, SITL mapper)
└── figures/                              # Overview and benchmark figures
```

---

## Quickstart & Verification

### 1. Environment Setup

```bash
git clone https://github.com/SaberGuo/conformal-agfno-uav.git
cd conformal-agfno-uav
pip install -r requirements.txt
```

### 2. Run Full Unit & Closed-Loop Integration Tests

```bash
pytest -q tests/
```

### 3. Run Onboard PX4/ROS 2 Loopback & Frame-Polarity Preflight Self-Test

```bash
python3 px4_ros2_deployment/scripts/self_test_onboard_loopback.py
```

### 4. Reproduce Simulation Benchmarks

```bash
# 1) Clearance erosion across calm / headwind / tailwind / shear-Venturi regimes
python3 src/run_exp1_clearance_deformation.py

# 2) Matched-budget (~33k) AG-FNO aperture-gating & zero-shot super-resolution ablation
python3 src/run_stage2_validation.py

# 3) RS-ACI delayed OOD conformal stream & 1,008-flight MPPI / Adjoint NMPC benchmark
python3 src/run_stage3_validation.py

# 4) Anemometer-free ProbeFlow inversion & 46.5 m 100-obstacle Livox Mid-360 SITL benchmark
python3 src/run_stage1_and_stage4_validation.py
```

---

## Real-Robot PX4 + ROS 2 Humble Deployment

Target onboard hardware: **Pixhawk STM32H7 (`PX4 v1.14 / v1.15`) + NVIDIA Jetson Orin NX (`Ubuntu 22.04 + ROS 2 Humble`) + `Livox Mid-360` (`10 Hz`)**.

```bash
mkdir -p ~/ijrr_ws/src
cp -r px4_ros2_deployment/ijrr_aero_px4_ros2 ~/ijrr_ws/src/
cd ~/ijrr_ws && colcon build --symlink-install
source install/setup.bash

# Launch full conformal AG-FNO + ProbeFlow + Hybrid planner + 50 Hz Thin-CBF safety bridge
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ag_fno_hybrid_ours

# Shadow-logging mode (manual pilot flight, online ProbeFlow + RS-ACI telemetry only)
ros2 launch ijrr_aero_px4_ros2 real_flight.launch.py planner_mode:=ag_fno_hybrid_ours shadow_mode:=true
```

Detailed Chinese preflight checklist, hover aerodynamic drag calibration (`calibrate_airframe_aero.py`), and PX4 parameter settings are documented in [`px4_ros2_deployment/README_DEPLOY_CN.md`](px4_ros2_deployment/README_DEPLOY_CN.md).

---

## License

Released under the [MIT License](LICENSE).
