"""Exercise production FSM hint freshness, geometry, guard ownership and single deadline."""
import shlex
import subprocess
import tempfile
from pathlib import Path

lab = Path(__file__).resolve().parent
source = (lab/'src/mm_remani_planner/plan_manage/src/remani_replan_fsm.cpp').read_text()
block=source[source.index('  void REMANIReplanFSM::crossingHintCallback'):source.index('  void REMANIReplanFSM::applyDynamicSafetySpeedLimit')]
fixture = r"""
#include <geometry_msgs/PointStamped.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <iostream>
struct SingulTrajData {
  double duration=8.,amp=.9;
  Eigen::Vector2d getPos(double t) const {
    const double s=t/duration;
    return {2.*s,amp*16.*s*s*(1.-s)*(1.-s)};
  }
  double getCarAngle(double t) const {
    const double s=t/duration;
    return std::atan2(32.*amp*s*(1.-s)*(1.-2.*s),2.);
  }
};
struct REMANIReplanFSM {
  enum class TARGET_TYPE { MANUAL_TARGET,PRESET };
  bool have_target_=true, crossing_budget_armed_=false, tracking_fault_active_=false,
      perception_recovery_pending_=false, dynamic_safety_speed_limit_active_=true,
      mppi_terminal_control_=true, esdf=false;
  TARGET_TYPE target_type_=TARGET_TYPE::MANUAL_TARGET;
  uint64_t crossing_goal_=0,accepted_goal_revision_=1;
  Eigen::Vector2d mm_state_pos_={0,0},end_pt_={2.,0},crossing_anchor_={0.,0.};
  double current_safety_speed_limit_=.14;
  ros::Time crossing_until_;
  geometry_msgs::PointStamped crossing_hint_;
  bool hasUnmetRequiredESDF()const{return esdf;}
  bool preferCrossingWait(const SingulTrajData&) const;
  bool recentCrossingHint() const;
  double crossingPaceLimit(double) const;
  bool crossingTailWaypoint(Eigen::Vector2d&) const;
  Eigen::Vector2d crossing_direction_sample_=Eigen::Vector2d::Zero(),crossing_route_axis_=Eigen::Vector2d::UnitX();
  ros::Time crossing_direction_stamp_,crossing_tail_until_;
  int crossing_vote_=0,crossing_same_votes_=0,crossing_tail_side_=0;
  void crossingHintCallback(const geometry_msgs::PointStampedConstPtr&);
};
"""
checks = r"""
void require(bool passed,const char*s){if(!passed)throw std::runtime_error(s);}
int main(){
 ros::Time::init();ros::Time::setNow(ros::Time(15.)); REMANIReplanFSM f; SingulTrajData path;
 auto hint=[&](double eta,double x=1.2){auto p=boost::make_shared<geometry_msgs::PointStamped>();
   p->header.frame_id="world";p->header.stamp=ros::Time::now();p->point.x=x;
   p->point.y=.23;p->point.z=eta;f.crossingHintCallback(p);};
 require(!f.preferCrossingWait(path),"no new hint");
 hint(1.8);require(f.preferCrossingWait(path),"wait beats valid long detour");
 require(f.crossingPaceLimit(-1.)<=.08 && f.crossingPaceLimit(-1.)>=.025,"proactively pace on fresh crossing");
 require(f.crossingPaceLimit(.01)==.01 && f.crossingPaceLimit(0.)==0.,"upstream limits have precedence");
 path.amp=.48;require(!f.preferCrossingWait(path),"retain an already checked moderate detour");path.amp=.9;
 const auto boundary=f.crossing_until_;
 path.amp=.04;require(!f.preferCrossingWait(path),"keep gentle trajectory");path.amp=.9;
 f.dynamic_safety_speed_limit_active_=false;require(!f.preferCrossingWait(path),"no safety ownership");
 f.perception_recovery_pending_=true;require(f.preferCrossingWait(path),"measured recovery permit");
 f.esdf=true;require(!f.preferCrossingWait(path),"unmet required ESDF");f.esdf=false;
 hint(0.);require(!f.preferCrossingWait(path),"explicit hint withdrawn");
 hint(1.5);ros::Time::setNow(ros::Time(15.26));require(!f.recentCrossingHint(),"stale scan");
 require(f.crossingPaceLimit(-1.)==-1. && f.crossingPaceLimit(.11)==.11,"release to current owner on expiry");
 hint(3.);require(f.crossing_until_==boundary,"one event cannot extend its time budget");
 hint(2.,-1.);require(!f.recentCrossingHint(),"crossing behind");
 ros::Time::setNow(boundary+ros::Duration(.05));hint(1.);require(!f.recentCrossingHint(),"bounded release");
 ++f.accepted_goal_revision_;hint(1.);require(f.recentCrossingHint(),"new goal fresh independent event");
 REMANIReplanFSM trial;Eigen::Vector2d checkpoint;
 auto shift=[&](double t,double y){ros::Time::setNow(ros::Time(t));
 auto p=boost::make_shared<geometry_msgs::PointStamped>();p->header.frame_id="world";
 p->header.stamp=ros::Time::now();p->point.x=1.2;p->point.y=y;p->point.z=3.;
 trial.crossingHintCallback(p);};
 shift(20.,.3);shift(20.1,.27);
 require(!trial.crossingTailWaypoint(checkpoint),"single displacement cannot own the side");
 shift(20.2,.24);
 require(trial.crossingTailWaypoint(checkpoint)&&checkpoint.y()>.5,"mirrored tail geometry");
 ros::Time::setNow(ros::Time(24.));require(!trial.recentCrossingHint()&&trial.crossingTailWaypoint(checkpoint),"post-passage seed only; no stale speed guard");
 ros::Time::setNow(ros::Time(30.));require(!trial.crossingTailWaypoint(checkpoint),"no indefinite side bias");
 std::cout<<"production slow-layer bounded crossing preference: PASS"<<std::endl;
}
"""
with tempfile.TemporaryDirectory() as d:
    d=Path(d);src=d/'hint.cpp';exe=d/'check'
    src.write_text(fixture+'\n'+block+'\n'+checks)
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','roscpp','eigen3'],text=True))
    subprocess.run(['c++',str(src),*flags,'-std=c++14','-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
