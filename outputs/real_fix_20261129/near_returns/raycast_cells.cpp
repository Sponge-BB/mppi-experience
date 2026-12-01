// Standalone sensor replay of the live hit/free rules in GridMap::raycastProcess.
// Use the production RayCaster and the captured 5 cm grid for this recording.
#include <plan_env/raycast.h>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using Eigen::Vector3d;
namespace {
constexpr double cell=.05;
const Vector3d origin(-7.5,-5.,0.);
const Vector3d upper(7.5,5.,3.);
bool inside(const Vector3d &p) {
  return ((p-origin).array()>=.0001).all() && ((upper-p).array()>=.0001).all();
}
int address(const Vector3d &p) {
  auto index=((p-origin)*20.).array().floor().cast<int>().eval();
  return index[0]*200*60+index[1]*60+index[2];
}
}

extern "C" void trace_scan(const double *points, int n, const double *sensor_xyz,
                           const double *target_centers, int *hits, int *passes) {
  const Vector3d sensor=Eigen::Map<const Vector3d>(sensor_xyz);
  static std::vector<int> ends(300*200*60), visited(300*200*60);
  static int generation=0;
  ++generation;
  std::array<int,4> target;
  for (int j=0;j<4;++j) target[j]=address(Eigen::Map<const Vector3d>(target_centers+3*j));
  RayCaster caster;
  for (int i=0;i<n;++i) {
    Vector3d q=Eigen::Map<const Vector3d>(points+3*i);
    const Vector3d ray=q-sensor;
    const bool bounded=inside(q);
    if (!bounded) {
      double t=1.e6;
      for(int j=0;j<3;++j) if(ray[j]!=0.) {
        for(double face : {origin[j],upper[j]}) {
          const double u=(face-sensor[j])/ray[j];
          if(u>0.) t=std::min(t,u);
        }
      }
      q=sensor+(t-.001)*ray;
    }
    double length=(q-sensor).norm();
    const bool hit=bounded && length<=4.5;
    if(length>4.5) q=sensor+(q-sensor)*(4.5/length);
    if(inside(q)) {
      const int k=address(q);
      for(int j=0;j<4;++j) if(k==target[j]) (hit ? hits[j] : passes[j])++;
      if(ends[k]==generation) continue;
      ends[k]=generation;
    }
    caster.setInput(q/cell,sensor/cell);
    Vector3d pos;
    while(caster.step(pos)) {
      const Vector3d center=(pos+Vector3d::Constant(.5))*cell;
      if(!inside(center)) continue;
      const int k=address(center);
      for(int j=0;j<4;++j) if(k==target[j]) passes[j]++;
      if(visited[k]==generation) break;
      visited[k]=generation;
    }
  }
}
