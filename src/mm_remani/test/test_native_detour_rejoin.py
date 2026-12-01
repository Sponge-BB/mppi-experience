"""Exercise detour length and local target selection using the production C++ bodies."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_perception_recovery import SOURCE, function


STUBS = r'''
#include <Eigen/Core>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#define ROS_INFO(...) ((void)0)
#define ROS_WARN(...) ((void)0)
using Eigen::Vector3d;
using Eigen::VectorXd;
struct SingulTrajData {
  double duration = 2.;
  Vector3d getPos(double t) const { return {std::min(t,1.), std::max(t-1.,0.), 5.*t}; }
};
struct Line {
  Vector3d getPos(double t) const { return {t,0.,.2*t}; }
  Vector3d getVel(double) const { return {1.,0.,.2}; }
  Vector3d getAcc(double) const { return Vector3d::Zero(); }
};
struct Collision {
  bool occupied = false;
  Vector3d base;
  double arm = 0.;
  bool checkPlanningCollision(const Vector3d& pose, const VectorXd& joints, bool, int&) {
    base = pose; arm = joints(0); return occupied;
  }
};
struct MMPlannerManager {
  struct { int traj_dim_=3, mobile_base_dim_=2, manipulator_dim_=1;
           double max_vel_=1., max_acc_=1., mobile_base_non_singul_vel_=.01; } pp_;
  struct { struct { Line traj; double duration=10., global_start_time=100.,
                    glb_t_of_lc_tgt=100., last_glb_t_of_lc_tgt=100.; } global_traj; } traj_container_;
  Collision* mm_config_;
  bool getLocalTarget(double,const VectorXd&,const double&,const VectorXd&,double,
                      VectorXd&,VectorXd&,VectorXd&,bool&,bool,bool);
};
'''

CASES = r'''
int main() {
  SingulTrajData leg;
  Vector3d goal(4.,1.,75.);
  assert(std::abs(remainingBaseLengthToGoal(leg,0.,goal)-5.) < 1e-9);
  assert(std::abs(remainingBaseLengthToGoal(leg,1.5,goal)-3.5) < 1e-9);
  assert(std::abs(remainingBaseLengthToGoal(leg,2.,goal)-3.) < 1e-9);
  assert(std::abs(remainingBaseLengthToGoal(leg,1.,leg.getPos(2.))-1.) < 1e-9);
  assert(worthCheckingDetour(5.,std::sqrt(17.)));
  assert(!worthCheckingDetour(std::sqrt(17.)+.1,std::sqrt(17.)));
  assert(!worthCheckingDetour(1.,.05));

  const Eigen::Vector2d forward(1.,0.);
  for (double side : {-1.,1.}) {
    Eigen::Vector2d point;
    double yaw = 0.;
    assert(inwardPassWaypoint({1.5,side*.8},{3.,0.},forward,.65,{2.95,side*.92},point,yaw));
    assert(point.isApprox(Eigen::Vector2d(2.3625,side*.69)) && yaw*side<0.);
    assert(std::abs(yaw)<=std::atan(.6)+1e-8);
    assert(!inwardPassWaypoint({1.5,0.},{5.,0.},forward,.65,{2.95,side*.92},point,yaw));
    assert(!inwardPassWaypoint({2.8,side*.8},{3.,0.},forward,-.65,{2.95,side*.92},point,yaw));
  }

  Collision world;
  MMPlannerManager manager;
  manager.mm_config_ = &world;
  VectorXd p,v,a;
  bool local;
  Vector3d terminal(10.,0.,2.);
  auto target = [&](double x, bool force_final) {
    return manager.getLocalTarget(3.2,Vector3d(x,0.,0.),0.,terminal,.7,p,v,a,local,true,force_final);
  };
  assert(target(0.,false) && local && p.x()>=3.2 && p.x()<3.4);
  assert(target(7.,false) && !local && p.isApprox(terminal));
  assert(std::abs(world.base.z()-.7)<1e-9 && std::abs(world.arm-2.)<1e-9);
  assert(std::abs(std::atan2(v.y(),v.x())-.7)<1e-9 && a.isZero());
  assert(target(0.,true) && !local && p.isApprox(terminal));
  world.occupied = true;
  assert(!target(7.,false) && !target(0.,true));
}
'''


class NativeDetourRejoinTest(unittest.TestCase):
    def test_remaining_distance_and_checked_goal(self):
        fsm = SOURCE.read_text()
        manager = SOURCE.with_name('planner_manager.cpp').read_text()
        code = '\n'.join((STUBS, function(fsm, 'double remainingBaseLengthToGoal('),
                          function(fsm, 'bool worthCheckingDetour('),
                          function(manager, 'static bool inwardPassWaypoint('),
                          function(manager, 'bool MMPlannerManager::getLocalTarget('), CASES))
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / 'detour'
            subprocess.run(['c++', '-std=c++14', '-I/usr/include/eigen3', '-x', 'c++',
                            '-', '-o', str(exe)], input=code, text=True, check=True)
            subprocess.run([str(exe)], check=True)

    def test_partial_reference_requires_clear_corridor_and_fresh_feedback(self):
        # Execute the actual FSM trigger. Only sensor queries, ROS time and the
        # optional solver boundary are stubbed in this small crossing scene.
        harness = r'''
namespace ros {
struct Duration { double value; explicit Duration(double v):value(v){} };
struct Time {
  double value=0.;
  static Time now() { return Time{10.}; }
  Time operator+(Duration d) const { return Time{value+d.value}; }
  bool operator<(Time other) const { return value<other.value; }
};
}
struct Scene {
  int seq=4, obstacle=0;
  bool fresh=true;
  int getESDFObservationSeq() const { return seq; }
  double getResolution() const { return .05; }
  struct Snapshot { bool valid; };
  Snapshot getDynamicPointSnapshot(ros::Time) const { return {fresh}; }
  bool checkPlanningCollision(Vector3d p,VectorXd,bool,int&) { return obstacle==1 && p.x()>1.9; }
  bool checkDynamicObstacleCollision(Vector3d p,VectorXd,bool,int&) { return obstacle==2 && p.x()>1.9; }
};
struct REMANIReplanFSM {
  Scene scene;
  struct Planner { Scene* grid_map_; Scene* mm_config_; } planner{&scene,&scene};
  Planner* planner_manager_=&planner;
  int detour_attempts_left_=3, detour_goal_revision_=1, accepted_goal_revision_=1,
      detour_checked_esdf_=3, manipulator_dim_=1, solves=0;
  double detour_reference_stamp_=12.,global_plan_dynamic_clear_hold_time_=.4,
         end_yaw_=.2, mm_car_yaw_=0.;
  ros::Time detour_next_check_;
  bool have_target_=true,have_new_target_=false,have_local_traj_=true,have_published_trajectory_=true,
       perception_recovery_pending_=false, tracking_fault_active_=false, tracking_safety_stop_active_=false,
       tracking_recovery_pending_=false,try_plan_after_emergency_=false,dynamic_replan_retry_pending_=false,
       dynamic_safety_speed_limit_active_=false,dynamic_point_flow_hazard_active_=false,
       dynamic_point_flow_input_unavailable_=false,feedback=true;
  VectorXd mm_state_pos_=Vector3d::Zero(),end_pt_=Vector3d(4.,1.,.4);
  SingulTrajData last_published_trajectory_;
  bool hasUnmetRequiredESDF() const {return false;}
  bool perceptionRecoveryReady() const {return feedback;}
  bool goalTerminalFeedbackReady() const {return feedback;}
  bool waitForControllerProgress(const SingulTrajData&,ros::Time) const {return feedback;}
  double getCurrentTrajectoryTime(const SingulTrajData&,ros::Time) const {return 0.;}
  bool runOptionalMppiReplan(bool to_goal) {assert(to_goal); ++solves; return true;}
  bool tryShorterDetour();
};
'''
        cases = r'''
int main() {
  for (int blocked=0; blocked<=6; ++blocked) {
    REMANIReplanFSM f;
    f.scene.obstacle=blocked;
    if (blocked==3) f.scene.fresh=false;
    if (blocked==4) f.dynamic_safety_speed_limit_active_=true;
    if (blocked==5) f.feedback=false;
    if (blocked==6) f.scene.seq=f.detour_checked_esdf_;
    assert(f.tryShorterDetour()==(blocked==0));
    assert(f.solves==(blocked==0) && f.detour_attempts_left_==3-f.solves);
    assert(!f.tryShorterDetour());
  }
}
'''
        fsm = SOURCE.read_text()
        code = '\n'.join((STUBS.replace('double duration = 2.;','double duration=2., start_time=12.;'),
                          harness, function(fsm, 'double remainingBaseLengthToGoal('),
                          function(fsm, 'bool worthCheckingDetour('),
                          function(fsm, 'bool REMANIReplanFSM::tryShorterDetour('), cases))
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / 'corridor'
            subprocess.run(['c++', '-std=c++14', '-I/usr/include/eigen3', '-x', 'c++',
                            '-', '-o', str(exe)], input=code, text=True, check=True)
            subprocess.run([str(exe)], check=True)
