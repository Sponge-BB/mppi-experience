"""Compile the production terminal predicate and Dubins initializer on the two recorded poses."""
import shlex
import subprocess
import tempfile
from pathlib import Path

manager = Path(__file__).resolve().parents[1]
planner = (manager / 'src/planner_manager.cpp').read_text()
fsm = (manager / 'src/remani_replan_fsm.cpp').read_text()

def function(source, signature):
    begin = source.index(signature)
    brace = source.index('{', begin)
    depth = 1
    for end in range(brace + 1, len(source)):
        depth += (source[end] == '{') - (source[end] == '}')
        if depth == 0:
            return source[begin:end + 1]
    raise ValueError(signature)

fixture = r"""
#include <ros/ros.h>
#include <plan_manage/measured_recovery.hpp>
#include <plan_manage/moving_handoff_timing.hpp>
#include <ompl/base/spaces/DubinsStateSpace.h>
#include <ompl/base/ScopedState.h>
#include <functional>
#include <stdexcept>
using namespace remani_planner;
using Eigen::VectorXd;
namespace plan_env {
struct DynamicPoint { Eigen::Vector3d position,velocity; unsigned track_id; };
struct DynamicPointSnapshot {
  bool valid=true, has_track_ids=true;
  std::vector<DynamicPoint> points{{{2.15,.14,.6},{0,0,0},1}};
  ros::Time stamp{100};
};
}
struct GridMap {
  plan_env::DynamicPointSnapshot snapshot;
  bool getOdomDepthTimeout()const{return false;}
  double dynamicPointMaxPredictionTime() const {return 1.5;}
  auto getDynamicPointSnapshot(ros::Time) const {return snapshot;}
};
struct MMConfig {
  bool occupied=false, live=false, forecast=false, query_valid=true;
  double max_query=0.;
  double getBaseWheelBase()const{return .45;}
  double getBaseMaxVel()const{return .3;}
  double getMapResolution()const{return .05;}
  bool checkPlanningCollision(const Eigen::Vector3d&,const VectorXd&,bool,int&){return occupied;}
  bool checkDynamicObstacleCollision(const Eigen::Vector3d&,const VectorXd&,bool,int&){return live;}
  bool checkPredictedDynamicObstacleCollision(const Eigen::Vector3d&,const VectorXd&,ros::Time t,
        const plan_env::DynamicPointSnapshot&, bool,int&,bool &valid){
    valid=query_valid;max_query=std::max(max_query,t.toSec());return forecast && t.toSec()>101.45;
  }
};
struct Manager {
  std::shared_ptr<GridMap> grid_map_=std::make_shared<GridMap>();
  std::shared_ptr<MMConfig> mm_config_=std::make_shared<MMConfig>();
};
struct SingulTrajData {
  std::vector<int> singul_traj{1}; int traj_id=3;
  double start_time=95.,duration=15.,start_x=.914;
  VectorXd goal=VectorXd::Zero(8);
  VectorXd getPos(double t) const { VectorXd x=goal;if(t<duration)x[0]=start_x;return x; }
  Eigen::Vector2d getVel(double)const{return {.14,0.};}
  double getCarAngle(double) const{return 0.;}
};
struct REMANIReplanFSM {
  enum class TARGET_TYPE {MANUAL_TARGET,PRESET_TARGET};
  TARGET_TYPE target_type_=TARGET_TYPE::MANUAL_TARGET;
  bool mppi_terminal_control_=true,have_local_traj_=true,have_published_trajectory_=true,have_new_target_=false;
  bool have_target_=true,tracking_fault_active_=false,tracking_safety_stop_active_=false,tracking_recovery_pending_=false;
  bool perception_recovery_pending_=false,try_plan_after_emergency_=false,fresh=true;
  double mm_car_yaw_rate_=0.,replan_feedback_yaw_threshold_=.15,replan_feedback_position_threshold_=.08;
  double replan_feedback_arm_threshold_=.1,goal_yaw_tolerance_=.15;
  VectorXd mm_state_vel_=VectorXd::Zero(8);
  bool hasMppiObstacleHandoff()const{return true;}
  bool hasUnmetRequiredESDF()const{return false;}
  bool perceptionRecoveryReady()const{return fresh;}
  bool needsStoppedTerminalRepair(const SingulTrajData&,const ros::Time&)const;
  void drainFeedbackCallbacks(){}
  bool terminalAnchorClear(const SingulTrajData&);
  bool ready=true,clock=true,dynamic_point_flow_active_mode_=true;
  double measured_base_speed_=0.,mm_car_yaw_=.115,scale=0.,phase=5.58;
  int manipulator_dim_=6;
  double goal_position_tolerance_=.15,goal_arm_tolerance_=.12,end_yaw_=0.;
  unsigned accepted_goal_revision_=7,last_published_goal_revision_=7;
  SingulTrajData last_published_trajectory_;
  VectorXd mm_state_pos_=VectorXd::Zero(8),end_pt_=VectorXd::Zero(8);
  std::shared_ptr<Manager> planner_manager_=std::make_shared<Manager>();
  bool goalTerminalFeedbackReady()const{return ready;}
  bool currentTrajectoryPhase(const SingulTrajData&,ros::Time,double &p,double &s)const{p=phase;s=scale;return clock;}
  bool measuredFrozenTerminal(const SingulTrajData&,const ros::Time&)const;
};
void require(bool value, const char *msg){if(!value)throw std::runtime_error(msg);}
"""
checks = r"""
int main(){
  ros::Time::init(); ros::Time::setNow(ros::Time(100,100000000));
  REMANIReplanFSM f;
  auto &ref=f.last_published_trajectory_;ref.goal[0]=f.end_pt_[0]=3.;
  f.mm_state_pos_[0]=2.992;f.mm_state_pos_[1]=-.030;
  auto &model=*f.planner_manager_->mm_config_;auto &map=*f.planner_manager_->grid_map_;
  auto reached=[&](){return f.measuredFrozenTerminal(ref,ros::Time::now());};
  require(reached() && model.max_query==101.5,"frozen real final pose with a safe whole-body hold");
  f.target_type_=REMANIReplanFSM::TARGET_TYPE::PRESET_TARGET;require(!reached(),"preset completion");f.target_type_=REMANIReplanFSM::TARGET_TYPE::MANUAL_TARGET;
  f.ready=false;require(!reached(),"stale feedback or safety owner");f.ready=true;
  f.scale=.01;require(!reached(),"moving clock");f.scale=0.;
  ref.goal[0]=2.4;require(!reached(),"intermediate target");ref.goal[0]=3.;
  f.accepted_goal_revision_++;require(!reached(),"replaced goal");f.accepted_goal_revision_--;
  f.mm_state_pos_[3]=.132;require(!reached(),"wrong arm pose");
  require(f.needsStoppedTerminalRepair(ref,ros::Time::now()),"recover the parked arm through a real stopped reference");
  f.tracking_safety_stop_active_=true;require(!f.needsStoppedTerminalRepair(ref,ros::Time::now()),"tracker owns stop");f.tracking_safety_stop_active_=false;
  f.fresh=false;require(!f.needsStoppedTerminalRepair(ref,ros::Time::now()),"stale measured stop");f.fresh=true;
  SingulTrajData settle=ref;settle.start_x=2.985;settle.goal[3]=.132;
  require(f.terminalAnchorClear(settle),"safe small measured-to-reference offset");
  model.forecast=true;require(!f.terminalAnchorClear(settle),"predicted collision on stopped handoff");model.forecast=false;
  settle.start_x=2.86;require(!f.terminalAnchorClear(settle),"excessive initial reference offset");
  f.mm_state_pos_[3]=0.;
  f.measured_base_speed_=.03;require(!reached(),"vehicle still moving");f.measured_base_speed_=0.;
  model.forecast=true;require(!reached(),"late predicted collision during measured hold");model.forecast=false;
  model.live=true;require(!reached(),"live overlap");model.live=false;
  model.occupied=true;require(!reached(),"static collision");model.occupied=false;
  map.snapshot.valid=false;require(!reached(),"unavailable forecast");map.snapshot.valid=true;
  VectorXd start=f.end_pt_;start[0]=2.801;start[1]=-.417;
  std::vector<Eigen::Vector3d> knots;std::vector<double> times;size_t choice=0;int gear=0;double length=0.;
  auto connect=[&](){return singleGearReturn(map.snapshot,model,map,start,64.5*M_PI/180.,f.end_pt_,0.,
                   knots,gear,length,.5,1.,choice,times,nullptr,true);};
  require(connect() && gear==1 && !times.empty() && times.size()+1==knots.size(),"near-goal forward connection");
  require((knots.back().head<2>()-f.end_pt_.head<2>()).norm()<1.e-8,"incorrect endpoint");
  model.forecast=true;require(!connect(),"unsafe Dubins seed");
  std::cout<<"recorded terminal and withdrawn poses: PASS\n";
}
"""
code = [fixture, function(fsm,'bool sameWholeBodyEndpoint('), function(fsm,'bool samePublishedGoal('),
        function(fsm,'bool REMANIReplanFSM::measuredFrozenTerminal('),
        function(fsm,'bool REMANIReplanFSM::needsStoppedTerminalRepair('),
        function(fsm,'bool REMANIReplanFSM::terminalAnchorClear(')]
for signature in ('static bool singleStationaryTrack(', 'static void appendReturnSegment(',
                  'static double interpolateReturnProfile(', 'static bool checkedReturnPrediction(',
                  'static bool singleGearReturn('):
    code.append(function(planner,signature))
with tempfile.TemporaryDirectory() as td:
    src=Path(td)/'replay.cpp'; exe=Path(td)/'replay'
    src.write_text('\n'.join(code+[checks]))
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','ompl','roscpp'],text=True))
    subprocess.run(['c++','-std=c++14','-I'+str(manager/'include'),str(src),*flags,'-std=c++14','-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)

# Use the production MINCO curve and differential-drive heading for the
# recorded endpoints. These fixtures control only map and publication checks.
fit_fixture = r"""
#include <traj_utils/plan_container.hpp>
#include <plan_manage/moving_handoff_timing.hpp>
#include <stdexcept>
using namespace remani_planner;
struct Model {
  bool safe=true;
  bool IsTrajSafe(const SingulTrajData&) const{return safe;}
};
struct Map { int getDynamicPointSnapshot(ros::Time)const{return 1;} };
struct Manager {
  std::shared_ptr<Model> ploy_traj_opt_=std::make_shared<Model>();
  std::shared_ptr<Map> grid_map_=std::make_shared<Map>();
  struct {SingulTrajData singul_traj_data;} traj_container_;
  bool allowReverse()const{return true;}
};
struct REMANIReplanFSM {
  bool perceptionRecoveryReady()const{return true;}
  int manipulator_dim_=6,traj_dim_=8;
  double measured_base_speed_=0.,mm_car_yaw_rate_=0.,mm_car_yaw_=0.,end_yaw_=0.,goal_position_tolerance_=.15;
  Eigen::VectorXd mm_state_vel_=Eigen::VectorXd::Zero(8),mm_state_pos_=mm_state_vel_,end_pt_=mm_state_vel_;
  std::shared_ptr<Manager> planner_manager_=std::make_shared<Manager>();
  bool dynamic_point_flow_active_mode_=true,global_plan_=true,clear=true;
  double min_anchor_x=-100.;
  bool terminalAnchorClear(const SingulTrajData &c)const{return clear && c.getPos(0.).x()>=min_anchor_x;}
  bool validatePredictedDynamicTrajectory(const SingulTrajData&,int,int&)const{return clear;}
  bool validateStaticTrajectory(const SingulTrajData&,int&)const{return clear;}
  bool validateDynamicTrajectory(const SingulTrajData&,int&)const{return clear;}
  void drainFeedbackCallbacks(){}
  bool buildStoppedTerminalRepair();
};
"""
fit_checks = r"""
int main(){
  ros::Time::init();
  REMANIReplanFSM f;f.end_pt_[0]=3.;
  for (const auto &pose:std::vector<Eigen::Vector3d>{{2.801,-.417,64.5},{2.992,-.030,44.2},
          {2.992,-.030,0.},{3.128,.007,24.8},{2.917,.001,75.8},{3.02,-.77,62.4},{2.85,.48,124.5}}) {
    f.mm_state_pos_.head<2>()=pose.head<2>(); f.mm_car_yaw_=pose.z()*std::acos(-1.)/180.;
    f.mm_state_pos_[5]=.132;
    if (!f.buildStoppedTerminalRepair()) throw std::runtime_error("fit rejected recorded pose "+std::to_string(pose.z()));
    const auto &r=f.planner_manager_->traj_container_.singul_traj_data;
    if ((r.getPos(r.duration)-f.end_pt_).norm()>1.e-7 ||
        std::abs(std::remainder(r.getCarAngle(0.)-f.mm_car_yaw_,2*M_PI))>1.e-5 ||
        std::abs(r.getCarAngle(r.duration))>1.e-5) throw std::runtime_error("wrong final goal or endpoint tangents");
    double length=0.;Eigen::Vector2d prev=r.getPos(0.).head<2>();
    for (int i=1;i<=200;++i) {Eigen::Vector2d next=r.getPos(i*r.duration/200.).head<2>();length+=(next-prev).norm();prev=next;}
    if (length > std::max(.020,1.35*(f.end_pt_-f.mm_state_pos_).head<2>().norm())) throw std::runtime_error("unnecessary parking loop");
  }
  // In result_center2 the first terminal arc started inside the full
  // forecast whereas the final pose and its immediate vicinity were clear.
  f.mm_state_pos_[0]=2.9959;f.mm_state_pos_[1]=-.0459;f.mm_car_yaw_=.8072;
  f.min_anchor_x=2.995;
  if (!f.buildStoppedTerminalRepair()) throw std::runtime_error("safe shorter terminal arc missing");
  f.min_anchor_x=3.001;
  if (f.buildStoppedTerminalRepair()) throw std::runtime_error("blocked terminal arc accepted");
  f.clear=false;
  if (f.buildStoppedTerminalRepair()) throw std::runtime_error("unsafe fit escaped publication gate");
  std::cout<<"measured MINCO terminal approaches: PASS\n";
}
"""
with tempfile.TemporaryDirectory() as td:
    src=Path(td)/'fit.cpp';exe=Path(td)/'fit'
    native_flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','mm_config','opencv4'],text=True))
    src.write_text(fit_fixture+function(fsm,'bool REMANIReplanFSM::buildStoppedTerminalRepair(')+fit_checks)
    subprocess.run(['c++','-std=c++14','-I'+str(manager/'include'),'-I'+str(manager.parent/'traj_utils/include'),
                    str(src),*['-I'+str(d) for d in Path('/usr/include').glob('pcl-*')],*native_flags,*flags,'-std=c++14','-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
