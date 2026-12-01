// Standalone regression against the deployed optimizer library. Build this test
// with -fno-access-control to exercise the private L-BFGS callbacks directly.
#include <plan_manage/measured_recovery.hpp>
#include <optimizer/poly_traj_optimizer.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
}

int main() {
  using namespace remani_planner;
  using Eigen::Vector2d;
  using Eigen::VectorXd;
  const Vector2d phase(.914, 0.);
  require(measured_recovery::beyondFrozenPhase({2.992,-.030}, phase, {.14,0.}, .15), "past frozen forward phase");
  require(!measured_recovery::beyondFrozenPhase({.95,-.9}, phase, {.14,0.}, .15), "lateral offset counted as progress");
  require(!measured_recovery::beyondFrozenPhase({2.992,-.030},phase,{-.14,0.},.15), "behind a reverse phase");
  require(!measured_recovery::beyondFrozenPhase({2.992,-.030},phase,{0.,0.},.15), "no reliable tangent");
  require(measured_recovery::retryGearFromFeedback(.01,.01,.08), "stalled at a matching pose");
  require(measured_recovery::retryGearFromFeedback(.12,.41,.08), "displaced from old moving splice");
  require(!measured_recovery::retryGearFromFeedback(.12,.02,.08), "moving and aligned");
  require(!measured_recovery::retryGearFromFeedback(.0,NAN,.08), "invalid feedback");

  measured_recovery::StallWatch watch;
  require(!watch.stalled(4, 100., 105., phase, 0.), "one bad splice interrupted a detour");
  require(!watch.stalled(4, 100., 106.5, phase+Vector2d(.10,0.), 0.), "progressing arc counted as stuck");
  require(watch.stalled(4, 100., 107.7, phase+Vector2d(.11,0.), .01), "repeated stationary conflict");
  require(!watch.stalled(4, 102., 108., phase+Vector2d(.11,0.), .01), "stale reference rearmed recovery");

  PolyTrajOptimizer opt;
  VectorXd x = Vector2d(2.,5.), g = Vector2d(.1,.4);
  opt.force_stop_type_ = opt.DONT_STOP;
  opt.optimization_start_wall_time_ = ros::WallTime::now();
  opt.max_wall_time_ = 10.;
  require(!opt.earlyExitCallback(&opt,x,g,12.,.5,1,1), "first accepted iterate");
  const VectorXd accepted = x;
  x.setConstant(800.);
  opt.max_wall_time_ = 0.;
  require(opt.costFunctionCallback(&opt,x,g) == 1.e100 && g.isZero(), "trial exceeded wall time");
  require(opt.force_stop_type_ == opt.STOP_FOR_TIMEOUT && opt.last_accepted_x_ == accepted,
          "a line-search probe replaced the accepted iterate");
  require(opt.earlyExitCallback(&opt,x,g,1.e100,.001,2,6) && opt.last_accepted_x_ == accepted,
          "timeout sentinel was promoted");
  opt.force_stop_type_ = opt.DONT_STOP;
  require(opt.earlyExitCallback(&opt,x,g,8.,.1,2,2) && opt.last_accepted_x_ == x &&
          opt.force_stop_type_ == opt.STOP_FOR_TIMEOUT, "accepted step on deadline was lost");
  opt.force_stop_type_ = opt.DONT_STOP;
  g(0) = std::numeric_limits<double>::infinity();
  require(opt.earlyExitCallback(&opt,accepted,g,1.,.1,3,1) && opt.force_stop_type_ == opt.STOP_FOR_ERROR &&
          opt.last_accepted_x_ == x, "nonfinite iteration changed the recoverable solution");
  std::cout << "measured recovery and optimizer callbacks: PASS\n";
}
