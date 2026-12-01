#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mppi_detour {
struct Prefix {
  double goal = 0., reference = 0., stamp = 0., scan = 0., dt = 0.;
  std::uint32_t track = 0;
  // x, y, yaw, forward speed at stamp + index * dt (world frame).
  std::vector<std::array<double,4>> points;

  double end() const { return points.empty() ? stamp : stamp + (points.size()-1)*dt; }

  bool matches(double now, double activation, double request_goal, double executing) const {
    return !points.empty() && std::abs(goal-request_goal) < 1e-6 &&
        std::abs(reference-executing) < 1e-6 && now-stamp >= -.005 && now-stamp <= .25 &&
        activation >= std::max(now,stamp) && end()-activation >= .25;
  }

  Eigen::Vector3d pose(double absolute) const {
    const double index = std::max(0., std::min(double(points.size()-1), (absolute-stamp)/dt));
    const auto i = std::min(static_cast<size_t>(index), points.size()-2);
    const auto &a = points[i], &b = points[i+1];
    const double f = index-i;
    return {a[0]+f*(b[0]-a[0]), a[1]+f*(b[1]-a[1]),
            a[2]+f*std::remainder(b[2]-a[2], 2.*M_PI)};
  }
};

inline Prefix decode(const std::vector<double>& wire) {
  if (wire.size() < 20 || wire.size() > 72 || (wire.size()-8)%4 != 0) return {};
  for (const auto value : wire) if (!std::isfinite(value)) return {};
  if (wire[0] != 1. || wire[1]<=0. || wire[2]<=0. || wire[3]<=0. || wire[4]<=0. ||
      wire[4]>wire[3]+.005 || wire[5]<=wire[4] || wire[6]<.02 || wire[6]>.30 ||
      wire[7]<0. || wire[7]>UINT32_MAX || std::floor(wire[7])!=wire[7]) return {};
  Prefix p;
  p.goal=wire[1]; p.reference=wire[2]; p.stamp=wire[3]; p.scan=wire[4];
  p.dt=wire[6]; p.track=static_cast<std::uint32_t>(wire[7]);
  for (std::size_t i=8; i<wire.size(); i+=4) {
    if (wire[i+3] < -1e-4 || (i>8 && wire[i+3]<=0.)) return {};
    p.points.push_back({wire[i],wire[i+1],wire[i+2],wire[i+3]});
  }
  if (p.end()>wire[5]+1e-6) return {};
  return p;
}

// Fit a lateral correction using one existing native waypoint. Keep the
// number of optimization variables, total duration and boundary derivatives.
template<class Seed, class Check>
const char* guide(Seed& seed, int gear, double yaw, const Prefix& hint,
                  double activation, Check clear) {
  if (gear!=1 || hint.points.empty()) return "gear_or_empty";
  const auto original=seed.getTraj(gear);
  const int pieces=original.getPieceNum();
  if (pieces<2) return "no_inner_knot";
  Eigen::VectorXd dt=original.getDurations();
  const double knot=std::min({.60, hint.end()-activation, dt.sum()-.15});
  if (knot<.25) return "short_window";
  const auto anchor=hint.pose(activation);
  const Eigen::Vector2d start=original.getPos(0.).template head<2>();
  if ((start-anchor.head<2>()).norm()>.08 ||
      std::abs(std::remainder(yaw-anchor.z(),2.*M_PI))>.25) return "anchor_mismatch";
  const Eigen::Vector2d travel=hint.pose(activation+knot).head<2>()-anchor.head<2>();
  const Eigen::Vector2d normal(-std::sin(yaw),std::cos(yaw));
  const double error=normal.dot(start+travel-original.getPos(knot).template head<2>());
  if (travel.norm()<.015 || std::abs(error)<.003 || std::abs(error)>.22) return "displacement";

  Eigen::MatrixXd head(8,4), tail(8,4);
  head << original.getJuncPos(0),original.getJuncVel(0),original.getJuncAcc(0),original.getJuncJerk(0);
  tail << original.getJuncPos(pieces),original.getJuncVel(pieces),original.getJuncAcc(pieces),original.getJuncJerk(pieces);
  Eigen::MatrixXd inner=original.getPositions().middleCols(1,pieces-1);
  int closest=0;
  double boundary=dt[0], distance=std::abs(boundary-knot);
  for (int i=1; i<pieces-1; ++i) {
    boundary+=dt[i];
    if (std::abs(boundary-knot)<distance) {
      closest=i;
      distance=std::abs(boundary-knot);
    }
  }
  // Very long native pieces have little influence at the MPPI time. Place
  // the nearest interior knot at the observed time, keeping every other knot
  // at its original absolute time and preserving native longitudinal progress.
  const double shift_time=knot-dt.head(closest+1).sum();
  dt[closest]+=shift_time;
  dt[closest+1]-=shift_time;
  if (dt[closest]<.12 || dt[closest+1]<.12) return "short_piece";
  inner.col(closest)=original.getPos(knot);
  inner.col(closest).head<2>()+=std::max(-.18,std::min(.18,error))*normal;
  Seed trial;
  trial.reset(head,tail,pieces);
  trial.generate(inner,dt);
  const auto fit=trial.getTraj(gear);
  double elapsed=0.;
  for (int i=0; i<pieces; ++i) {
    for (int j=1; j<=4; ++j) {
      const double t=elapsed+.25*j*dt[i];
      const auto pos=fit.getPos(t);
      const Eigen::VectorXd delta=pos-original.getPos(t);
      if (!delta.allFinite() || delta.head<2>().norm()>.25 ||
          delta.tail<6>().cwiseAbs().maxCoeff()>.02) return "distorted_fit";
    }
    elapsed+=dt[i];
  }
  const int checks=static_cast<int>(std::ceil(knot/.05));
  for (int j=0; j<=checks; ++j) {
    const double t=knot*j/checks;
    const auto pos=fit.getPos(t);
    const double angle=fit.getCarAngle(t);
    if (!pos.allFinite() || !std::isfinite(angle) ||
        std::abs(std::remainder(angle-hint.pose(activation+t).z(),2.*M_PI))>.40 ||
        !clear(pos,angle,t)) return "prefix_check";
  }
  // MinSnapOpt owns a banded solver; regenerate in place only after all checks.
  seed.reset(head,tail,pieces);
  seed.generate(inner,dt);
  return "used";
}
}  // namespace mppi_detour
