// Standalone moving splice regression. No ROS master or controller is used.
#include <plan_manage/moving_handoff_geometry.hpp>
#include <plan_manage/moving_handoff_timing.hpp>
#include <iostream>
#include <stdexcept>

using Eigen::Vector2d;
using Eigen::VectorXd;
namespace policy = remani_planner::moving_handoff;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

int main() {
  try {
    const double pi = std::acos(-1.);
    const Vector2d old_xy(2., 3.), measured_xy(9., -4.);
    const policy::BaseAlignment alignment(old_xy, measured_xy, pi/2., pi/2.);
    for (int gear : {-1, 1}) {
      const Vector2d tangent(2.*gear, 0.);
      VectorXd p(8), v(8), a(8), j(8);
      p.setConstant(1.); v.setConstant(2.); a.setConstant(3.); j.setConstant(4.);
      p.head<2>() = old_xy + .5*tangent;
      v.head<2>() = .5*tangent; a.head<2>() << 2., -1.; j.head<2>() << -3., 4.;
      alignment.applyBoundary(p, v, a, j);
      require(p.head<2>().isApprox(measured_xy + Vector2d(0., gear)), "wrong rotation pivot");
      require(v.head<2>().isApprox(Vector2d(0., gear)), "velocity or gear sign lost");
      require(a.head<2>().isApprox(Vector2d(1., 2.)), "acceleration direction lost");
      require(j.head<2>().isApprox(Vector2d(-4., -3.)), "jerk direction lost");
      require(p.tail(6).isConstant(1.) && v.tail(6).isConstant(2.) &&
              a.tail(6).isConstant(3.) && j.tail(6).isConstant(4.), "joint boundary changed");
      require(std::abs(alignment.heading(tangent, gear, .05) - pi/2.) < 1e-12,
              "body heading or reverse tangent incorrect");
      require(std::abs(alignment.heading(tangent, gear, .05) -
              std::atan2(gear*v.y(), gear*v.x())) < 1e-12, "head yaw and tangent disagree");
      require(alignment.heading(Vector2d(.001, -.001), gear, .05) == pi/2.,
              "near-zero derivative has no reliable heading");

      const policy::Timing timing{100., 101., 0., .5, 2.};
      Vector2d last;
      require(policy::checkBridge(timing, 100., .1, [&](double phase, double) {
        last = alignment.position(old_xy + phase*tangent);
        return true;
      }), "valid corrected bridge rejected");
      require(last.isApprox(p.head<2>()), "validated endpoint differs from new boundary");
      const Vector2d hit = measured_xy + Vector2d(0., .5*gear);
      require(!policy::checkBridge(timing, 100., .1, [&](double phase, double) {
        return (alignment.position(old_xy + phase*tangent) - hit).norm() > .06;
      }), "collision along rotated bridge was missed");
    }
    const policy::BaseAlignment translate(old_xy, measured_xy, 0., 0.);
    require(translate.position(old_xy+Vector2d(1., -2.)).isApprox(measured_xy+Vector2d(1., -2.)),
            "pure translation changed heading");
    const policy::BaseAlignment wrap(old_xy, measured_xy, .2, -pi+.1);
    require(std::abs(wrap.heading(Vector2d(std::cos(pi-.1), std::sin(pi-.1)), 1, .05)
                     - (-pi+.1)) < 1e-12, "yaw failed to wrap");
    std::cout << "moving handoff geometry: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
