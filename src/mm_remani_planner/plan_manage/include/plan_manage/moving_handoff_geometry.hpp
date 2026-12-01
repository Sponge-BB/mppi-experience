#ifndef REMANI_MOVING_HANDOFF_GEOMETRY_HPP
#define REMANI_MOVING_HANDOFF_GEOMETRY_HPP

#include <cmath>
#include <Eigen/Geometry>

namespace remani_planner {
namespace moving_handoff {

// A frozen planar pose correction. Position, tangent and higher derivatives
// belong to the same rigidly transformed reference segment.
struct BaseAlignment {
  Eigen::Rotation2Dd rotation;
  Eigen::Vector2d translation;
  double measured_yaw;

  BaseAlignment(const Eigen::Vector2d &reference_xy, const Eigen::Vector2d &measured_xy,
                double yaw_error, double measured_heading)
      : rotation(yaw_error), translation(measured_xy - rotation * reference_xy),
        measured_yaw(measured_heading) {}

  Eigen::Vector2d position(const Eigen::Vector2d &xy) const {
    return translation + rotation * xy;
  }

  void applyBoundary(Eigen::VectorXd &pos, Eigen::VectorXd &vel,
                     Eigen::VectorXd &acc, Eigen::VectorXd &jerk) const {
    pos.head<2>() = position(pos.head<2>());
    vel.head<2>() = rotation * vel.head<2>();
    acc.head<2>() = rotation * acc.head<2>();
    jerk.head<2>() = rotation * jerk.head<2>();
  }

  double heading(const Eigen::Vector2d &reference_velocity, int gear, double minimum_speed) const {
    if (reference_velocity.norm() < minimum_speed)
      return measured_yaw;
    const Eigen::Vector2d forward = gear * (rotation * reference_velocity);
    return std::atan2(forward.y(), forward.x());
  }
};

} // namespace moving_handoff
} // namespace remani_planner

#endif
