#pragma once
#include <Eigen/Core>
#include <cmath>
#include <cstdint>

namespace remani_planner {
namespace measured_recovery {

// A robot parked sideways near the phase point has not overtaken that phase.
inline bool beyondFrozenPhase(const Eigen::Vector2d &position, const Eigen::Vector2d &phase,
                              const Eigen::Vector2d &velocity, double tolerance) {
  const double speed = velocity.norm();
  return speed > 1e-6 && (position-phase).dot(velocity) > tolerance*speed;
}

inline bool retryGearFromFeedback(double speed, double displacement, double allowed_error) {
  return std::isfinite(speed) && std::isfinite(displacement) &&
         (speed <= .02 || displacement > allowed_error);
}
// Count rest only for one route and one measured pose. Reset when a
// progressing detour translates, turns, changes reference, or stops reporting.
struct StallWatch {
  std::uint64_t goal = 0;
  double reference = 0., since = 0., last = 0., heading = 0.;
  Eigen::Vector2d anchor = Eigen::Vector2d::Zero();

  bool stalled(std::uint64_t goal_id, double ref, double now, const Eigen::Vector2d &xy, double yaw) {
    if (goal != goal_id || reference != ref || now <= last || now-last > 5. ||
        (xy-anchor).norm() > .035 || std::abs(std::remainder(yaw-heading,2.*std::acos(-1.))) > .12) {
      goal=goal_id;
      reference=ref;
      since=now;
      anchor=xy;
      heading=yaw;
    }
    last=now;
    return now-since >= 1.;
  }
};
} // namespace measured_recovery
} // namespace remani_planner
