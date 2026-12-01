// Offline reconstruction of published scan rays. No ROS publishers or map writes.
// x=[1.2,2.4),y=[-.5,.5),z=[.1,.85): straight-route crossing local evidence.
#include <Eigen/Core>
#include <plan_env/raycast.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <unordered_set>
using Eigen::Vector3d;
using Eigen::Vector3i;
namespace {
constexpr double ds=.05;
constexpr int nx=24,ny=20,nz=15;
int region(const Vector3i &p) {
  const int x=p.x()-24,y=p.y()+10,z=p.z()-2;
  return x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz ? (x*ny+y)*nz+z : -1;
}
int address(const Vector3i &p) {return ((p.x()+150)*200+p.y()+100)*60+p.z();}
Vector3i cell(const Vector3d &v) {return (v/ds).array().floor().cast<int>();}
Vector3i endpoint(const Vector3d &p) {
  return ((p+Vector3d(7.5,5.,0.))*20.).array().floor().cast<int>().matrix()-Vector3i(150,100,0);
}
// Exact geometric traversals by the raw measured segment. Require 5 mm of
// travel inside a cell and exclude endpoint hits to avoid counting grazes.
void measuredRay(const Vector3d &a,const Vector3d &b,unsigned char* out) {
  const Vector3d d=b-a;
  const double length=d.norm();
  if(length<.005 || std::max(a.x(),b.x())<1.2||std::min(a.x(),b.x())>2.4)return;
  Vector3i p=cell(a),end=cell(b),step;
  Vector3d next,delta;
  for(int j=0;j<3;++j){step(j)=(d(j)>0)-(d(j)<0);
    if(step(j)==0){next(j)=delta(j)=1.e8;continue;}
    next(j)=((p(j)+(step(j)>0))*ds-a(j))/d(j);delta(j)=ds/std::abs(d(j));}
  double prev=0.;
  for(int k=0;k<512&&prev<1.;++k) {
    const double t=std::min(1.,next.minCoeff());
    const int id=region(p);
    if(id>=0 && p!=end && (t-prev)*length>=.005)out[id]|=2;
    if(t>=1.)break;
    for(int j=0;j<3;++j)if(next(j)<=t+1.e-12){p(j)+=step(j);next(j)+=delta(j);}
    prev=t;
  }
}
}
extern "C" void audit_frame(const double* origin,const double* pts,int n,unsigned char* out) {
  std::fill(out,out+nx*ny*nz,0);
  const Vector3d a=Eigen::Map<const Vector3d>(origin);
  std::unordered_set<int> ends,visited;
  for(int i=0;i<n;++i) {
    Vector3d b=Eigen::Map<const Vector3d>(pts+3*i);
    if(!b.allFinite() || b.z()<.15)continue;
    bool hit=true;
    const double l=(b-a).norm();
    if(l>4.5){b=a+(b-a)*(4.5/l);hit=false;}
    // Crossing with the map boundary cannot affect this ROI: arena walls
    // and origins are inside the configured 15x10x3 m world map.
    const Vector3i target=endpoint(b);
    const int id=region(target),addr=address(target);
    if(hit&&id>=0)out[id]|=1;
    measuredRay(a,b,out);
    // Mirrors GridMap::raycastProcess per-scan endpoint/traverse shortcuts.
    if(!ends.insert(addr).second)continue;
    RayCaster ray;Vector3d voxel;
    if(!ray.setInput(b/ds,a/ds))continue;
    while(ray.step(voxel)){
      const auto v=voxel.cast<int>();
      const int r=region(v), key=address(v);
      if(r>=0)out[r]|=4;
      if(!visited.insert(key).second)break;
    }
  }
}
