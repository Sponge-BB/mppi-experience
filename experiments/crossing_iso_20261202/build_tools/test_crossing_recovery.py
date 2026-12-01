"""Compile the isolated selection functions against the actual MINCO and track types."""
from pathlib import Path
import shlex
import subprocess
import tempfile

lab = Path(__file__).resolve().parent
ws = lab.parents[2]
source = (lab/'src/mm_remani_planner/plan_manage/src/planner_manager.cpp').read_text()
def function(name):
    start = source.index(name)
    brace = source.index('{',start)
    count = 1
    for idx in range(brace+1,len(source)):
        count += int(source[idx]=='{') - int(source[idx]=='}')
        if not count:
            return source[start:idx+1]
    raise ValueError(name)

checks = r"""
struct ClearModel {
  bool occluded=false, reject_all=false, deny_prediction=false, unknown_prediction=false;
  int prediction_samples=0;
  bool checkPlanningCollision(const Eigen::Vector3d &p, const Eigen::VectorXd&, bool, int&) {
    return reject_all || (occluded && p.x()>.84 && p.x()<1.16 && p.y()>-.3);
  }
  bool checkDynamicObstacleCollision(const Eigen::Vector3d&, const Eigen::VectorXd&, bool, int&) {return false;}
  bool checkPredictedDynamicObstacleCollision(const Eigen::Vector3d&,const Eigen::VectorXd&,const ros::Time&,
    const plan_env::DynamicPointSnapshot&,bool,int&,bool &valid) {
    ++prediction_samples; valid=!unknown_prediction;return deny_prediction;
  }
  double getBaseMaxVel() const {return .25;}
  double getMapResolution() const {return .05;}
  double getBaseWheelBase() const {return .37;}
};
struct GridMap {double dynamicPointMaxPredictionTime() const{return 1.5;}};
using MMConfig=ClearModel;
"""
fixture = r"""
void check(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
Eigen::Vector2d run(bool mirrored,bool moving){
  const double sign=mirrored?-1.:1.;
  plan_env::DynamicPointSnapshot s;
  s.valid=s.has_track_ids=true;s.points.resize(2);
  for(auto &p:s.points){p.position={.76,sign*1.,.3};p.velocity={0.,moving?sign*.28:0.,0.};p.track_id=9;}
  Eigen::VectorXd start=Eigen::VectorXd::Zero(8),goal=start;goal[0]=2.;
  Eigen::MatrixXd head=Eigen::MatrixXd::Zero(8,4),tail=head,inner=Eigen::MatrixXd::Zero(8,3);
  head(0,1)=tail(0,1)=.04;tail(0,0)=2.;
  inner.row(0)<<.21,.67,1.4;inner.row(1)<<-.70*sign,-.60*sign,-.30*sign;
  std::vector<poly_traj::MinSnapOpt<8>> seeds(1);std::vector<int> directions{1};
  seeds[0].reset(head,tail,4);
  seeds[0].generate(inner,Eigen::VectorXd::Constant(4,4.));
  MMConfig model;
  keepFirstDetourLeg(seeds,directions,start,goal,.04,model,s);
  const auto knots=seeds.front().getTraj(1).getPositions();
  return knots.col(knots.cols()-1).head<2>();
}
void validate(){
  plan_env::DynamicPointSnapshot s;
  Eigen::Vector2d start(0.,0.),goal(3.,0.);
  check(!crossingAhead(s,start,goal),"invalid observation");
  s.valid=s.has_track_ids=true;
  check(!crossingAhead(s,start,goal),"empty observation");
  s.points.resize(2);
  for(auto &p:s.points){p.track_id=23;p.position={1.76,0.,.3};p.velocity={0.,.28,0.};}
  check(crossingAhead(s,start,goal),"positive crossing");
  for(auto &p:s.points)p.velocity.y()=-.28;
  check(crossingAhead(s,start,goal),"negative crossing");
  s.points[1].velocity.y()=.28;
  check(!crossingAhead(s,start,goal),"inconsistent velocities");
  s.points[1]=s.points[0];s.points[1].track_id=24;
  check(!crossingAhead(s,start,goal),"multiple tracks");
  for(auto &p:s.points){p.track_id=23;p.velocity={-.28,0.,0.};}
  check(!crossingAhead(s,start,goal),"oncoming");
  for(auto &p:s.points)p.velocity={0.,0.,0.};
  check(!crossingAhead(s,start,goal),"stationary");
  ros::Time::init();ros::Time::setNow(ros::Time(8.));s.stamp=ros::Time::now();
  MMConfig m;GridMap grid;Eigen::VectorXd begin=Eigen::VectorXd::Zero(8),end=begin;end.x()=2.;
  std::vector<Eigen::Vector3d> knots;std::vector<double> times;
  auto solve=[&](){knots.clear();times.clear();
    return gentleCrossingSeed(s,m,grid,begin,.15,end,0.,.35,1.,knots,times);};
  check(solve() && knots.size()==times.size()+1 && m.prediction_samples>2,"straight checked seed");
  check((knots[0]-Eigen::Vector3d(0.,0.,.15)).norm()<1e-8,"start angle");
  check((knots.back()-Eigen::Vector3d(2.,0.,0.)).norm()<1e-8,"end angle");
  m.occluded=true;
  check(solve(),"mild offset not found");
  for(auto &p:knots)check(std::abs(p.z())<M_PI/3.+1e-10,"lateral heading bound");
  bool detours=false; for(auto &p:knots)if(p.y()<-.30)detours=true;
  check(detours,"did not bypass occupied centre");
  m.reject_all=true;check(!solve(),"map check bypassed"); m.reject_all=false;
  m.deny_prediction=true;check(!solve(),"timed collision bypassed");m.deny_prediction=false;
  m.unknown_prediction=true;check(!solve(),"invalid forecast accepted");m.unknown_prediction=false;
  s.stamp=ros::Time(4.);check(!solve(),"expired forecast accepted");
  for(bool mirror: {false,true}){
    auto stopped=run(mirror,false);
    auto moving=run(mirror,true);
    check((stopped-Eigen::Vector2d(.21,mirror?.70:-.70)).norm()<.001,"legacy stationary split");
    check(moving.x()>.60 && moving.x()>=std::abs(moving.y()),"no lateral-only crossing stop");
  }
}
}
int main(){regression::validate();std::cout<<"candidate crossing geometry: PASS"<<std::endl;}
"""
code = '\n'.join(['#include <traj_utils/poly_traj_utils.hpp>','#include <plan_env/dynamic_point_buffer.h>',
                  'namespace regression {',checks,function('static bool crossingAhead('),
                  function('static void keepFirstDetourLeg('),function('static void appendReturnSegment('),
                  function('static double interpolateReturnProfile('),function('static bool checkedReturnPrediction('),
                  function('static bool gentleCrossingSeed('),fixture])
with tempfile.TemporaryDirectory() as d:
    d=Path(d); src=d/'check.cpp'; exe=d/'check';src.write_text(code)
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','mm_config','plan_env','opencv4','eigen3'],text=True))
    subprocess.run(['c++','-I'+str(ws/'src/mm_remani_planner/traj_utils/include'),
                    *['-I'+str(p) for p in Path('/usr/include').glob('pcl-*')],
                    str(src),*flags,'-std=c++14','-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
