// Isolated IJRR Spatial Non-Uniform LBM Wind Tensor + Dryden Gust Wrench Plugin for Gazebo Harmonic.
// Extends uniform time-sinusoid wind injection (`native_disturbance.cpp`) to full 3D position-dependent
// wake/Venturi/shear tensor trilinear interpolation + colored Dryden turbulence + parasitic CP torque.
// Transport & partition isolated (`GZ_PARTITION=ijrr46-*`, `/ijrr_aero/wind_audit`) — zero overlap with T-RO.

#include <gz/sim/System.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/LinearVelocity.hh>
#include <gz/sim/components/AngularVelocity.hh>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ijrr_aero {

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

struct WindTensorHeader {
  std::int32_t nx{0}, ny{0}, nz{0};
  double x0{0.0}, y0{0.0}, z0{0.0};
  double dx{0.25}, dy{0.25}, dz{0.25};
};

class SpatialAeroWindPlugin final
    : public gz::sim::System,
      public gz::sim::ISystemConfigure,
      public gz::sim::ISystemPreUpdate,
      public gz::sim::ISystemPostUpdate {
 private:
  gz::sim::Model model_{gz::sim::kNullEntity};
  gz::sim::Link base_{gz::sim::kNullEntity};
  gz::transport::Node node_;
  gz::transport::Node::Publisher audit_pub_;

  WindTensorHeader hdr_{};
  // Flattened [iz * ny * nx + iy * nx + ix] * 4 -> (Wx, Wy, Wz, sigma_turb)
  std::vector<float> field_data_;
  bool tensor_loaded_{false};

  std::atomic<bool> activated_{false};
  double activate_epoch_{-1.0};
  double wind_scale_{1.0};
  double hover_omega_{561.5};
  double rotor_drag_coeff_{8.06428e-5};
  V3 cda_half_rho_{0.068, 0.068, 0.095};
  V3 cp_offset_body_{0.0, 0.0, 0.012};

  // Continuous-time Dryden / Ornstein-Uhlenbeck colored turbulence state
  std::mt19937_64 rng_{20261126ULL};
  std::normal_distribution<double> std_norm_{0.0, 1.0};
  V3 dryden_state_{V3::Zero()};
  double prev_sim_t_{-1.0};
  double last_audit_t_{-1.0};

  // Cached values for 250 Hz PostUpdate audit logging
  V3 last_pos_w_{V3::Zero()};
  V3 last_wind_w_{V3::Zero()};
  V3 last_force_w_{V3::Zero()};
  V3 last_torque_w_{V3::Zero()};

  void LoadBinaryWindTensor(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
      throw std::runtime_error("SpatialAeroWindPlugin: failed to open wind tensor file: " + path);
    }
    ifs.read(reinterpret_cast<char *>(&hdr_), sizeof(WindTensorHeader));
    if (hdr_.nx < 2 || hdr_.ny < 2 || hdr_.nz < 1) {
      throw std::runtime_error("SpatialAeroWindPlugin: invalid tensor dimensions");
    }
    const std::size_t total = static_cast<std::size_t>(hdr_.nx) * hdr_.ny * hdr_.nz * 4ULL;
    field_data_.resize(total);
    ifs.read(reinterpret_cast<char *>(field_data_.data()), static_cast<std::streamsize>(total * sizeof(float)));
    if (!ifs) {
      throw std::runtime_error("SpatialAeroWindPlugin: truncated wind tensor payload: " + path);
    }
    tensor_loaded_ = true;
  }

  Eigen::Vector4d QueryTrilinear(const V3 &pos) const {
    if (!tensor_loaded_) {
      return Eigen::Vector4d::Zero();
    }
    const double gx = std::clamp((pos.x() - hdr_.x0) / hdr_.dx - 0.5, 0.0, hdr_.nx - 1.000001);
    const double gy = std::clamp((pos.y() - hdr_.y0) / hdr_.dy - 0.5, 0.0, hdr_.ny - 1.000001);
    const double gz = (hdr_.nz == 1)
                          ? 0.0
                          : std::clamp((pos.z() - hdr_.z0) / hdr_.dz - 0.5, 0.0, hdr_.nz - 1.000001);

    const int ix0 = static_cast<int>(std::floor(gx));
    const int iy0 = static_cast<int>(std::floor(gy));
    const int iz0 = static_cast<int>(std::floor(gz));
    const int ix1 = std::min(ix0 + 1, hdr_.nx - 1);
    const int iy1 = std::min(iy0 + 1, hdr_.ny - 1);
    const int iz1 = std::min(iz0 + 1, hdr_.nz - 1);

    const double fx = gx - ix0;
    const double fy = gy - iy0;
    const double fz = gz - iz0;

    auto fetch = [&](int iz, int iy, int ix) -> Eigen::Vector4d {
      const std::size_t base_idx =
          (static_cast<std::size_t>(iz * hdr_.ny + iy) * hdr_.nx + ix) * 4ULL;
      return Eigen::Vector4d(
          field_data_[base_idx + 0],
          field_data_[base_idx + 1],
          field_data_[base_idx + 2],
          field_data_[base_idx + 3]);
    };

    const Eigen::Vector4d c00 = (1.0 - fx) * fetch(iz0, iy0, ix0) + fx * fetch(iz0, iy0, ix1);
    const Eigen::Vector4d c10 = (1.0 - fx) * fetch(iz0, iy1, ix0) + fx * fetch(iz0, iy1, ix1);
    const Eigen::Vector4d c01 = (1.0 - fx) * fetch(iz1, iy0, ix0) + fx * fetch(iz1, iy0, ix1);
    const Eigen::Vector4d c11 = (1.0 - fx) * fetch(iz1, iy1, ix0) + fx * fetch(iz1, iy1, ix1);
    const Eigen::Vector4d c0 = (1.0 - fy) * c00 + fy * c10;
    const Eigen::Vector4d c1 = (1.0 - fy) * c01 + fy * c11;
    return (1.0 - fz) * c0 + fz * c1;
  }

 public:
  void Configure(const gz::sim::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &sdf,
                 gz::sim::EntityComponentManager &ecm,
                 gz::sim::EventManager &) override {
    model_ = gz::sim::Model(entity);
    base_ = gz::sim::Link(model_.LinkByName(ecm, "base_link"));
    if (!base_.Valid(ecm)) {
      throw std::runtime_error("SpatialAeroWindPlugin: base_link not found on model");
    }
    base_.EnableVelocityChecks(ecm, true);

    auto cfg = sdf->Clone();
    wind_scale_ = cfg->Get<double>("wind_scale", 1.0).first;
    const std::uint64_t seed = cfg->Get<std::uint64_t>("gust_seed", 20261126ULL).first;
    rng_.seed(seed);

    const std::string tensor_path = cfg->Get<std::string>("wind_tensor_bin", "").first;
    if (!tensor_path.empty()) {
      LoadBinaryWindTensor(tensor_path);
    }

    node_.Subscribe<gz::msgs::Boolean>(
        "/ijrr_aero/activate",
        [this](const gz::msgs::Boolean &msg) {
          if (msg.data()) activated_.store(true);
        });
    audit_pub_ = node_.Advertise<gz::msgs::StringMsg>("/ijrr_aero/wind_audit");
  }

  void PreUpdate(const gz::sim::UpdateInfo &info,
                 gz::sim::EntityComponentManager &ecm) override {
    if (info.paused) return;
    const double t = std::chrono::duration<double>(info.simTime).count();
    const double dt = (prev_sim_t_ < 0.0) ? 0.004 : std::clamp(t - prev_sim_t_, 1e-4, 0.05);
    prev_sim_t_ = t;

    if (activate_epoch_ < 0.0 && activated_.load()) {
      activate_epoch_ = t;
    }
    if (activate_epoch_ < 0.0 || !tensor_loaded_) {
      last_force_w_.setZero();
      last_torque_w_.setZero();
      return;
    }

    // Smooth 0.8s ramp-in after takeoff completion so hover initialization is clean
    const double tau_on = std::clamp((t - activate_epoch_) / 0.8, 0.0, 1.0);
    const double ramp = tau_on * tau_on * (3.0 - 2.0 * tau_on) * wind_scale_;

    const auto pose_opt = base_.WorldPose(ecm);
    const auto vel_opt = base_.WorldLinearVelocity(ecm);
    if (!pose_opt || !vel_opt) return;

    const V3 pos_w(pose_opt->Pos().X(), pose_opt->Pos().Y(), pose_opt->Pos().Z());
    const V3 vel_w(vel_opt->X(), vel_opt->Y(), vel_opt->Z());
    const Eigen::Quaterniond q_wb(
        pose_opt->Rot().W(), pose_opt->Rot().X(), pose_opt->Rot().Y(), pose_opt->Rot().Z());
    const M3 R_wb = q_wb.normalized().toRotationMatrix();

    // Step colored Dryden gust state (tau_dryden = 0.45 s)
    const double decay = std::exp(-dt / 0.45);
    const double sig_step = std::sqrt(std::max(0.0, 1.0 - decay * decay));
    dryden_state_.x() = decay * dryden_state_.x() + sig_step * std_norm_(rng_);
    dryden_state_.y() = decay * dryden_state_.y() + sig_step * std_norm_(rng_);
    dryden_state_.z() = decay * dryden_state_.z() + 0.35 * sig_step * std_norm_(rng_);

    const Eigen::Vector4d w_sample = QueryTrilinear(pos_w);
    const double turb_std = w_sample[3];
    // Logarithmic vertical boundary-layer profile phi(z) for 2.5D canopy slices
    const double z_profile = std::clamp(0.75 + 0.25 * std::log(std::max(pos_w.z(), 0.25) / 0.50), 0.55, 1.20);
    const V3 wind_w = ramp * z_profile * (w_sample.head<3>() + turb_std * dryden_state_);

    // Relative airspeed in body FLU frame -> rotor H-drag + quadratic bluff-body drag + CP moment
    const V3 v_rel_b = R_wb.transpose() * (vel_w - wind_w);
    const V3 v_perp_b(v_rel_b.x(), v_rel_b.y(), 0.0);
    const V3 f_hdrag_b = -4.0 * rotor_drag_coeff_ * hover_omega_ * v_perp_b;
    const V3 f_bluff_b = -cda_half_rho_.cwiseProduct(v_rel_b) * v_rel_b.norm();
    const V3 f_total_b = f_hdrag_b + f_bluff_b;
    const V3 tau_cp_b = cp_offset_body_.cross(f_bluff_b);

    last_pos_w_ = pos_w;
    last_wind_w_ = wind_w;
    last_force_w_ = R_wb * f_total_b;
    last_torque_w_ = R_wb * tau_cp_b;

    base_.AddWorldWrench(
        ecm,
        gz::math::Vector3d(last_force_w_.x(), last_force_w_.y(), last_force_w_.z()),
        gz::math::Vector3d(last_torque_w_.x(), last_torque_w_.y(), last_torque_w_.z()));
  }

  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &) override {
    if (info.paused) return;
    const double t = std::chrono::duration<double>(info.simTime).count();
    if (t - last_audit_t_ < 0.0199) return;
    last_audit_t_ = t;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5)
        << "{\"t\":" << t
        << ",\"pos\":[" << last_pos_w_.x() << "," << last_pos_w_.y() << "," << last_pos_w_.z() << "]"
        << ",\"wind_mps\":[" << last_wind_w_.x() << "," << last_wind_w_.y() << "," << last_wind_w_.z() << "]"
        << ",\"aero_force_N\":[" << last_force_w_.x() << "," << last_force_w_.y() << "," << last_force_w_.z() << "]"
        << ",\"aero_torque_Nm\":[" << last_torque_w_.x() << "," << last_torque_w_.y() << "," << last_torque_w_.z() << "]}";
    gz::msgs::StringMsg msg;
    msg.set_data(oss.str());
    audit_pub_.Publish(msg);
  }
};

}  // namespace ijrr_aero

GZ_ADD_PLUGIN(
    ijrr_aero::SpatialAeroWindPlugin,
    gz::sim::System,
    ijrr_aero::SpatialAeroWindPlugin::ISystemConfigure,
    ijrr_aero::SpatialAeroWindPlugin::ISystemPreUpdate,
    ijrr_aero::SpatialAeroWindPlugin::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(ijrr_aero::SpatialAeroWindPlugin, "ijrr_aero::SpatialAeroWindPlugin")
