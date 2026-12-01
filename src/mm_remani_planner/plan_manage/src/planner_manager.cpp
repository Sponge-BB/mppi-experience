// #include <fstream>
#include <plan_manage/planner_manager.h>
#include <plan_manage/mppi_collision_export.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <thread>
#include "visualization_msgs/Marker.h" // zx-todo

namespace remani_planner
{

  MMPlannerManager::MMPlannerManager() {}

  MMPlannerManager::~MMPlannerManager()
  {
    std::cout << "destory manager" << std::endl;
    std_msgs::Bool destory_cmd;
    destory_cmd.data = true;
  }

  void MMPlannerManager::initPlanModules(ros::NodeHandle &nh, PlanningVisualization::Ptr vis)
  {
    visualization_ = vis;
    /* read algorithm parameters */
    
    
    nh.param("mm/manipulator_max_vel", pp_.max_mani_vel_, -1.0);
    nh.param("manager/feasibility_tolerance", pp_.feasibility_tolerance_, 0.0);
    nh.param("manager/polyTraj_piece_length", pp_.polyTraj_piece_length, -1.0);
    nh.param("search/time_resolution", pp_.polyTraj_piece_time, -1.0);
    double dist_resolution;
    nh.param("search/dist_resolution", dist_resolution, -1.0);
    pp_.polyTraj_piece_time = dist_resolution / pp_.max_vel_;
    nh.param("manager/drone_id", pp_.drone_id, -1);
    nh.param("search/allow_reverse", allow_reverse_, true);
    nh.param("/whole_body_mppi/base_limits/wmax", return_yaw_rate_, std::numeric_limits<double>::infinity());
    nh.param("dynamic_point_flow/active_resume_scale", return_resume_scale_, 1.0);
    return_resume_scale_ = std::max(.1, std::min(1., return_resume_scale_));

    nh.param("fsm/planning_horizon", pp_.planning_horizen_, 5.0);
    bool global_plan;
    nh.param("fsm/global_plan", global_plan, false);
    if(global_plan) pp_.planning_horizen_ = 1e3;
    
    nh.param("mm/mobile_base_dof", pp_.mobile_base_dim_, -1);
    nh.param("mm/manipulator_dof", pp_.manipulator_dim_, -1);
    nh.param("mm/mobile_base_non_singul_vel", pp_.mobile_base_non_singul_vel_, -1.0);
    destory_cmd_pub_ = nh.advertise<std_msgs::Bool>("/mm_controller_node/destory_cmd", 10);
    pp_.traj_dim_ = pp_.mobile_base_dim_ + pp_.manipulator_dim_;
    total_time_.clear();

    grid_map_.reset(new GridMap);
    grid_map_->initMap(nh);

    mm_config_.reset(new MMConfig);
    mm_config_->setParam(nh, grid_map_);
    mppi_collision_export::initialize(nh, grid_map_, mm_config_);

    pp_.max_vel_ = mm_config_->getBaseMaxVel();
    pp_.max_acc_ = mm_config_->getBaseMaxAcc();
    
    ploy_traj_opt_.reset(new PolyTrajOptimizer);
    ploy_traj_opt_->setParam(nh, grid_map_, mm_config_);
    
  }

  bool MMPlannerManager::computeInitReferenceState(const Eigen::VectorXd &start_pt,
                                                    const Eigen::VectorXd &start_vel,
                                                    const Eigen::VectorXd &start_acc,
                                                    const Eigen::VectorXd &start_jerk,
                                                    const double start_yaw,
                                                    const int start_singul,
                                                    const bool start_gripper,
                                                    const Eigen::VectorXd &local_target_pt,
                                                    const Eigen::VectorXd &local_target_vel,
                                                    const Eigen::VectorXd &local_target_acc,
                                                    const double local_target_yaw,
                                                    const bool local_target_gripper,
                                                    std::vector<poly_traj::MinSnapOpt<8>> &initMJO_container,
                                                    std::vector<int> &singul_container,
                                                    const bool flag_polyInit, 
                                                    const int continous_failures_count)
  {
    static bool flag_first_call = true;
    initMJO_container.clear();
    singul_container.clear();

    /*** case 1: use A* initialization ***/
    if (flag_first_call || flag_polyInit){
      // ROS_INFO("get init from search");
      flag_first_call = false;
      /* basic params */
      // std::cout << "computeInit 1\n";
      // Eigen::Matrix<double,4,4> headState, tailState;
      Eigen::MatrixXd headState, tailState;
      headState.resize(pp_.traj_dim_, 4);
      tailState.resize(pp_.traj_dim_, 4);
      Eigen::MatrixXd innerPs;
      Eigen::VectorXd piece_dur_vec;

      // int piece_nums;
      // poly_traj::Trajectory traj;
      
      // constexpr double init_of_init_totaldur = 2.0;

      headState.col(0) = start_pt;
      headState.col(1) = start_vel;
      headState.col(2) = start_acc;
      headState.col(3) = start_jerk;

      tailState.col(0) = local_target_pt;
      tailState.col(1) = local_target_vel;
      tailState.col(2) = local_target_acc;
      tailState.col(3) = Eigen::VectorXd::Zero(pp_.traj_dim_);

      // std::cout << "headState: \n" << headState << std::endl;
      // std::cout << "tailState: \n" << tailState << std::endl;
      // std::cout << "computeInit 2\n";
      /* step 1: A* search and generate init traj */
      vector<vector<Eigen::VectorXd>> simple_path_container;
      vector<Eigen::Vector2d> simple_path;
      vector<vector<double>> yaw_list_container;
      yaw_list_container.clear();
      Eigen::Vector2d init_ctrl;
      init_ctrl.setZero();
      // std::cout << "computeInit 3\n";
      int status = ploy_traj_opt_->astarWithMinTraj(headState, tailState, start_yaw, start_singul, start_gripper,
                                                    local_target_yaw, local_target_gripper, init_ctrl, 
                                                    continous_failures_count,
                                                    simple_path_container, yaw_list_container, 
                                                    initMJO_container, singul_container);
      start_gear_conflict_ = status == KinoAstar::START_GEAR_CONFLICT;
      // std::cout << "computeInit 4\n";
      if(status == KinoAstar::START_GEAR_CONFLICT || status == KinoAstar::NO_PATH || status == KinoAstar::START_COLLISION || status == KinoAstar::GOAL_COLLISION){
        return false;
      }

      // finish get init traj

      // show the init simple_path
      vector<vector<Eigen::Vector2d>> path_view;
      vector<Eigen::Vector2d> display_pts;
      std::vector<Eigen::Vector2d> display_point_set;
      std::vector<Eigen::VectorXd> display_simple_path;
      std::vector<double> display_yaw;
      for(unsigned int i = 0; i < simple_path_container.size(); ++i){
        // std::cout << "computeInit 5 " << i << "\n";
        simple_path.clear();
        for(unsigned int j = 0; j < simple_path_container[i].size(); ++j){
          simple_path.push_back((simple_path_container[i])[j].head(2));
          display_simple_path.push_back((simple_path_container[i])[j]);
          display_yaw.push_back((yaw_list_container[i])[j]);
        }
        path_view.push_back(simple_path);

        Eigen::MatrixXd waypoints;
        Eigen::VectorXd time_list;
        Eigen::MatrixXd ctl_points;
        
        Eigen::Vector2d pts;
        waypoints = initMJO_container[i].getInitConstrainPoints(1);
        time_list = initMJO_container[i].get_T1();
        ctl_points = initMJO_container[i].getInitConstrainPoints(8);
        pts = waypoints.col(0).head(2);
        display_pts.push_back(pts);
        for(unsigned int j = 1; j < waypoints.cols(); ++j)
        {
          pts = waypoints.col(j).head(2);
          display_pts.push_back(pts);
        }
        for (int j = 0; j < ctl_points.cols(); ++j)
          display_point_set.push_back(ctl_points.col(j).head(2));
      }
      visualization_->displayAStarList(path_view, 0);
      visualization_->displayInitWaypoints(display_pts, 0.2, 0);
      visualization_->displayInitPathListDebug(display_point_set, 0.1, 0); // show the init traj for debug
      ploy_traj_opt_->displayFrontEndMesh(display_simple_path, display_yaw);
    }
    /*** case 2: initialize from previous optimal trajectory ***/
    else{ // FIXME check replan
      ROS_INFO("get init from local traj");
      // const double local_target_yaw,
      // std::vector<poly_traj::MinSnapOpt<8>> &initMJO_container,
      // std::vector<int> &singul_container,

      if (traj_container_.global_traj.last_glb_t_of_lc_tgt < 0.0)
      {
        ROS_ERROR("You are initialzing a trajectory from a previous optimal trajectory, but no previous trajectories up to now.");
        return false;
      }

      /* the trajectory time system is a little bit complicated... */
      double passed_t_on_lctraj = ros::Time::now().toSec() - traj_container_.singul_traj_data.start_time;
      double t_to_lc_end = traj_container_.singul_traj_data.duration - passed_t_on_lctraj;
      double t_to_lc_tgt = t_to_lc_end +
                           (traj_container_.global_traj.glb_t_of_lc_tgt - traj_container_.global_traj.last_glb_t_of_lc_tgt);
      
      if(t_to_lc_end <= 0){
        ROS_ERROR("You are initialzing a trajectory from a previous optimal trajectory, but previous trajectories are out of date.");
        return false; // need polyInit
      }
      
      int start_piece_num = traj_container_.singul_traj_data.getPieceIdx(passed_t_on_lctraj);
      int singul_traj_num = traj_container_.singul_traj_data.singul_traj.size() - start_piece_num;
      initMJO_container.resize(singul_traj_num);
      singul_container.resize(singul_traj_num);
      int piece_nums;
      for(int i = 0; i < singul_traj_num; ++i){
        double temp_passed_t, temp_glb_t_remain;
        if(i == 0){
          temp_passed_t = passed_t_on_lctraj;
          traj_container_.singul_traj_data.locatePieceIdx(temp_passed_t);
        }else{
          temp_passed_t = 0;
        }
        if(i == singul_traj_num - 1){
          temp_glb_t_remain = t_to_lc_tgt - t_to_lc_end;
        }else{
          temp_glb_t_remain = 0;
        }
        printf("%d i, duration: %lf, passed_t: %lf, glb_t_remain: %lf", i, traj_container_.singul_traj_data.singul_traj[start_piece_num + i].duration, temp_passed_t, temp_glb_t_remain);
        double duration_now = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].duration - temp_passed_t + temp_glb_t_remain;
        // pp_.polyTraj_piece_time = 1.0;
        std::cout << i << " piece time: " << pp_.polyTraj_piece_time << "\n";
        // piece_nums = ceil(duration_now / pp_.polyTraj_piece_time);
        piece_nums = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getPieceNum();
        std::cout << i << " piece num: " << piece_nums << "\n";
        if(piece_nums < 2) piece_nums = 2;
        Eigen::MatrixXd innerPs(pp_.traj_dim_, piece_nums - 1);
        std::cout << "duration: " << duration_now << "\n";
        std::cout << "singul traj duration: " << traj_container_.singul_traj_data.singul_traj[start_piece_num + i].duration << "\n";
        Eigen::VectorXd piece_dur_vec = Eigen::VectorXd::Constant(piece_nums, duration_now / piece_nums);
        double t = piece_dur_vec(0);
        for (int j = 0; j < piece_nums - 1; ++j){
          if (t + temp_passed_t < traj_container_.singul_traj_data.singul_traj[start_piece_num + i].duration){
            innerPs.col(j) = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getPos(t + temp_passed_t);
            std::cout << "piece: " << start_piece_num + i << " time: " << t + temp_passed_t << " local: " << innerPs.col(j).head(2).transpose() << "\n";
          }
          else if (t <= duration_now){
            double glb_t = t + temp_passed_t - traj_container_.singul_traj_data.singul_traj[start_piece_num + i].duration + traj_container_.global_traj.last_glb_t_of_lc_tgt - traj_container_.global_traj.global_start_time;
            innerPs.col(j) = traj_container_.global_traj.traj.getPos(glb_t);
            std::cout << "global: " << innerPs.col(j).head(2).transpose() << "\n";
          }
          else{
            ROS_ERROR("Should not happen! x_x 0x88");
          }

          t += piece_dur_vec(j + 1);
        }

        Eigen::MatrixXd headState, tailState;
        headState.resize(pp_.traj_dim_, 4);
        tailState.resize(pp_.traj_dim_, 4);
        if(i == 0){
          headState.block(0, 0, pp_.traj_dim_, 4) << start_pt, start_vel, start_acc, start_jerk;
        }else{
          headState.block(0, 0, pp_.traj_dim_, 4) << traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncPos(0),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncVel(0),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncAcc(0),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncJerk(0);
          // Eigen::VectorXd pos = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getPos(1e-3);
          // Eigen::VectorXd vel = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getVel(1e-3);
          // Eigen::VectorXd acc = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getAcc(1e-3);
          // Eigen::VectorXd jer = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncJerk(1e-3);
        }

        if(i == singul_traj_num - 1){
          tailState.block(0, 0, pp_.traj_dim_, 4) << local_target_pt, local_target_vel, local_target_acc, Eigen::VectorXd::Zero(pp_.traj_dim_);
        }else{
          int PN = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getPieceNum();
          tailState.block(0, 0, pp_.traj_dim_, 4) << traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncPos(PN),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncVel(PN),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncAcc(PN),
                                                     traj_container_.singul_traj_data.singul_traj[start_piece_num + i].traj.getJuncJerk(PN);
        }

        initMJO_container[i].reset(headState, tailState, piece_nums);
        initMJO_container[i].generate(innerPs, piece_dur_vec);
        singul_container[i] = traj_container_.singul_traj_data.singul_traj[start_piece_num + i].singul;
      }
    }

    return true;
  }

  bool MMPlannerManager::getLocalTarget(
      const double planning_horizen, const Eigen::VectorXd &start_pt, const double &start_yaw,
      const Eigen::VectorXd &global_end_pt, const double global_end_yaw, 
      Eigen::VectorXd &local_target_pos, Eigen::VectorXd &local_target_vel,
      Eigen::VectorXd &local_target_acc, bool &reach_horizon,
      bool project_from_current, bool final_goal_only)
  {
    reach_horizon = true;
    double t;
    local_target_pos = start_pt;
    local_target_vel = Eigen::VectorXd::Zero(pp_.traj_dim_);
    local_target_acc = Eigen::VectorXd::Zero(pp_.traj_dim_);

    traj_container_.global_traj.last_glb_t_of_lc_tgt = traj_container_.global_traj.glb_t_of_lc_tgt;

    const double global_start = traj_container_.global_traj.global_start_time;
    const double global_end = global_start + traj_container_.global_traj.duration;
    const double safe_max_vel = std::max(0.05, pp_.max_vel_);
    const double t_step = std::max(
        0.02, std::min(0.20, planning_horizen / 20.0 / safe_max_vel));

    double search_start = traj_container_.global_traj.glb_t_of_lc_tgt;
    if (final_goal_only || (project_from_current &&
        (global_end_pt - start_pt).head<2>().norm() <= planning_horizen))
    {
      // Use the normal final-pose collision check, yaw and arm target below.
      search_start = global_end;
    }
    else if (project_from_current)
    {
      // A global-plan run historically moves glb_t_of_lc_tgt all the way to
      // the final goal.  A dynamic repair must instead start from the robot's
      // current progress.  Re-project onto the global reference, preferring a
      // heading-consistent branch when a path crosses itself.
      double best_score = std::numeric_limits<double>::infinity();
      double best_time = global_start;
      constexpr double projection_step = 0.05;
      for (double sample_time = global_start;
           sample_time <= global_end + 1e-6;
           sample_time += projection_step)
      {
        const double relative_time = std::min(
            traj_container_.global_traj.duration,
            std::max(0.0, sample_time - global_start));
        const Eigen::VectorXd sample_pos =
            traj_container_.global_traj.traj.getPos(relative_time);
        const Eigen::VectorXd sample_vel =
            traj_container_.global_traj.traj.getVel(relative_time);
        const double position_error =
            (sample_pos.head(2) - start_pt.head(2)).squaredNorm();
        double heading_penalty = 0.0;
        if (sample_vel.head(2).norm() > 1e-3)
        {
          const double sample_yaw = atan2(sample_vel(1), sample_vel(0));
          const double yaw_error = atan2(
              sin(sample_yaw - start_yaw), cos(sample_yaw - start_yaw));
          heading_penalty = 0.02 * (1.0 - cos(yaw_error));
        }
        const double score = position_error + heading_penalty;
        if (score < best_score)
        {
          best_score = score;
          best_time = sample_time;
        }
      }
      search_start = std::min(global_end, std::max(global_start, best_time));
      ROS_INFO("[FSM] Dynamic local target projects global progress at %.2f/%.2f s.",
               search_start - global_start,
               traj_container_.global_traj.duration);
    }

    for (t = search_start;
         t < global_end;
         t += t_step){
      Eigen::VectorXd pos_t = traj_container_.global_traj.traj.getPos(t - traj_container_.global_traj.global_start_time);

      double dist = ((pos_t - start_pt).head(pp_.mobile_base_dim_)).norm();
      if (dist >= planning_horizen){
        bool occ;
        double yaw;
        Eigen::VectorXd vel;
        if ((t - traj_container_.global_traj.global_start_time) >= traj_container_.global_traj.duration){
          yaw = global_end_yaw;
        }else{
          vel = traj_container_.global_traj.traj.getVel(t - traj_container_.global_traj.global_start_time);
          yaw = atan2(vel(1), vel(0));
        }
        int target_coll_type = -1;
        occ = mm_config_->checkPlanningCollision(
            Eigen::Vector3d(pos_t(0), pos_t(1), yaw),
            pos_t.tail(pp_.manipulator_dim_), false,
            target_coll_type);
        if(occ) continue;
        local_target_pos = pos_t;
        traj_container_.global_traj.glb_t_of_lc_tgt = t;
        break;
      }
    }

    if (t >= global_end){ // Last global point
      int final_coll_type = -1;
      const bool final_target_occupied =
          mm_config_->checkPlanningCollision(
              Eigen::Vector3d(global_end_pt(0), global_end_pt(1),
                              global_end_yaw),
              global_end_pt.tail(pp_.manipulator_dim_), false,
              final_coll_type);
      if (!final_target_occupied)
      {
        local_target_pos = global_end_pt;
        traj_container_.global_traj.glb_t_of_lc_tgt =
            traj_container_.global_traj.global_start_time +
            traj_container_.global_traj.duration;
        reach_horizon = false;
      }
      else
      {
        // Do not silently hand an occupied final point to Kino-A*. The caller
        // retains the executing trajectory and retries from a newer snapshot.
        ROS_WARN("[FSM] No planning-layer-free local target found (collision type=%d).",
                 final_coll_type);
        return false;
      }
    }

    if ((global_end_pt - local_target_pos).norm() < (pp_.max_vel_ * pp_.max_vel_) / (2 * pp_.max_acc_)){
      local_target_vel = Eigen::VectorXd::Zero(pp_.traj_dim_);
      local_target_vel.head(2) = pp_.mobile_base_non_singul_vel_ * Eigen::Vector2d(cos(global_end_yaw), sin(global_end_yaw));
      local_target_acc = Eigen::VectorXd::Zero(pp_.traj_dim_);
    }else{
      local_target_vel = traj_container_.global_traj.traj.getVel(t - traj_container_.global_traj.global_start_time);
      local_target_acc = traj_container_.global_traj.traj.getAcc(t - traj_container_.global_traj.global_start_time);
    }
    return true;
  }

  // The A* route goes around the obstacle and back to the old centerline.
  // After repeated stopped repairs fail, optimize only up to its lateral
  // waypoint. Keep the entire first turn and its original time allocation.
  static void keepFirstDetourLeg(std::vector<poly_traj::MinSnapOpt<8>> &seeds,
                                 std::vector<int> &directions,
                                 const Eigen::VectorXd &start, const Eigen::VectorXd &goal,
                                 double boundary_speed, MMConfig &model,
                                 const plan_env::DynamicPointSnapshot &tracks)
  {
    if (seeds.empty() || directions.size() != seeds.size())
      return;
    const Eigen::Vector2d chord = (goal - start).head<2>();
    if (chord.norm() < 0.5)
      return;
    const Eigen::Vector2d forward = chord.normalized(), side(-forward.y(), forward.x());
    // Use current measured returns only. A stationary person between the
    // vehicle and the goal defines the lane it is already avoiding.
    Eigen::Vector2d person;
    double nearest = std::numeric_limits<double>::infinity();
    if (tracks.valid && tracks.has_track_ids) {
      for (const auto &point : tracks.points) {
        const Eigen::Vector2d delta = point.position.head<2>() - start.head<2>();
        const double along = forward.dot(delta);
        if (point.velocity.norm() <= 0.10 && along > 0.0 && along < chord.norm() &&
            std::abs(side.dot(delta)) < 0.8 && delta.squaredNorm() < nearest) {
          person = point.position.head<2>();
          nearest = delta.squaredNorm();
        }
      }
    }
    const auto path = seeds.front().getTraj(directions.front());
    const Eigen::MatrixXd points = path.getPositions();
    int cut = 0;
    double lateral = 0.0;
    for (int j = 1; j < points.cols(); ++j)
    {
      const Eigen::Vector2d offset = points.col(j).head<2>() - start.head<2>();
      const double distance_left = (points.col(j).head<2>() - goal.head<2>()).norm();
      if (forward.dot(offset) > 0.15 && distance_left > 0.4 && std::abs(side.dot(offset)) >= 0.30)
      {
        if (std::isfinite(nearest) && (goal.head<2>() - person).norm() > 0.3) {
          const Eigen::Vector2d onward = (goal.head<2>() - person).normalized();
          const Eigen::Vector2d across(-onward.y(), onward.x());
          const double start_side = across.dot(start.head<2>() - person);
          const Eigen::Vector2d target_offset = points.col(j).head<2>() - person;
          const double target_side = std::copysign(1.0, start_side) * across.dot(target_offset);
          if (onward.dot(start.head<2>() - person) < 0.0 && onward.dot(target_offset) < 0.3 &&
              std::abs(start_side) >= 0.35 && target_side + 0.15 < std::abs(start_side)) {
            // Only prefer keeping the present side when there is measured
            // clearance there. A newly blocked side must allow a switch.
            const Eigen::Vector2d probe = person + onward * onward.dot(target_offset) + across * start_side;
            const Eigen::Vector3d base(probe.x(), probe.y(), std::atan2(onward.y(), onward.x()));
            int type = -1;
            if (!model.checkPlanningCollision(base, start.tail(start.size() - 2), false, type) &&
                !model.checkDynamicObstacleCollision(base, start.tail(start.size() - 2), false, type))
              continue;
          }
        }
        cut = j;
        lateral = std::abs(side.dot(offset));
        break;
      }
    }
    if (!cut)
      return;

    Eigen::VectorXd durations = path.getDurations().head(cut);
    const double finish = durations.sum();
    if (!durations.allFinite() || durations.minCoeff() <= 0.0 || !std::isfinite(finish))
      return;
    const int joints = start.size() - 2;
    bool hold_arm = true;
    for (double t = 0.0; ; t = std::min(t + 0.10, finish))
    {
      const auto p = path.getPos(t);
      const Eigen::Vector3d base(p.x(), p.y(), path.getCarAngle(t));
      int type = -1;
      if (model.checkPlanningCollision(base, start.tail(joints), false, type) ||
          model.checkDynamicObstacleCollision(base, start.tail(joints), false, type))
      {
        hold_arm = false;
        break;
      }
      if (t >= finish)
        break;
    }
    Eigen::MatrixXd inner, head(start.size(), 4), tail = Eigen::MatrixXd::Zero(start.size(), 4);
    head << path.getJuncPos(0), path.getJuncVel(0), path.getJuncAcc(0), path.getJuncJerk(0);
    tail.col(0) = points.col(cut);
    const double yaw = path.getCarAngle(finish);
    tail.col(1).head<2>() = directions.front() * boundary_speed * Eigen::Vector2d(std::cos(yaw), std::sin(yaw));
    if (cut == 1)
    {
      // MINCO needs an interior knot. Sample the existing curved piece.
      inner = path.getPos(0.5 * finish);
      durations = Eigen::Vector2d::Constant(0.5 * finish);
    }
    else
      inner = points.middleCols(1, cut - 1);
    if (hold_arm)
    {
      inner.bottomRows(joints).colwise() = start.tail(joints);
      tail.col(0).tail(joints) = start.tail(joints);
    }
    seeds.resize(1);
    directions.resize(1);
    seeds.front().reset(head, tail, durations.size());
    seeds.front().generate(inner, durations);
    ROS_INFO("[FSM] Optimize A* detour to its side waypoint (%.2f, %.2f), lateral %.2f m, fixed arm=%d.",
             tail(0,0), tail(1,0), lateral, hold_arm);
  }

  static bool singleStationaryTrack(const plan_env::DynamicPointSnapshot &tracks)
  {
    if (!tracks.valid || !tracks.has_track_ids || tracks.points.empty())
      return false;
    const auto id = tracks.points.front().track_id;
    return id && std::all_of(tracks.points.begin(), tracks.points.end(), [id](const plan_env::DynamicPoint &p) {
      return p.track_id == id && p.position.allFinite() && p.velocity.norm() <= 1e-3;
    });
  }

  static bool rearPastTrackedSurface(const plan_env::DynamicPointSnapshot &tracks, MMConfig &model,
                                     const Eigen::VectorXd &start, double yaw, const Eigen::Vector2d &forward)
  {
    if (!singleStationaryTrack(tracks)) return false;
    double surface = -std::numeric_limits<double>::infinity();
    for (const auto &p : tracks.points)
      surface = std::max(surface, forward.dot(p.position.head<2>()));
    std::vector<Eigen::Vector3d> centers;
    model.getCarPts(Eigen::Vector3d(start.x(), start.y(), yaw), centers);
    double rear = std::numeric_limits<double>::infinity();
    for (size_t i=0; i<centers.size(); ++i)
      rear = std::min(rear, forward.dot(centers[i].head<2>())-model.getBaseSphereRadius(i));
    return !centers.empty() && rear > surface + 2.*model.getMapResolution();
  }

  // Joint sampling sometimes invents a large arm swing for a straight
  // pass whose endpoints both use the current arm pose. Try the same native
  // base knots/timing with that arm held. Retain the sampled alternative if
  // the replacement fails any check. This only changes the optimizer seed.
  static bool measuredArmPassSeed(std::vector<poly_traj::MinSnapOpt<8>> &seeds,
                                  const std::vector<int> &gears, const Eigen::VectorXd &start,
                                  const plan_env::DynamicPointSnapshot &tracks, MMConfig &model, GridMap &map)
  {
    if (seeds.empty() || seeds.size()!=gears.size() || !singleStationaryTrack(tracks)) return false;
    const int joints=start.size()-2;
    std::vector<poly_traj::MinSnapOpt<8>> replacement(seeds.size());
    const ros::Time now=ros::Time::now();
    const ros::Time horizon=tracks.stamp+ros::Duration(map.dynamicPointMaxPredictionTime());
    double epoch=0., deviation=0.;
    for (size_t i=0; i<seeds.size(); ++i) {
      const auto source=seeds[i].getTraj(gears[i]);
      const int pieces=source.getPieceNum();
      if(pieces<2) return false;
      const Eigen::MatrixXd positions=source.getPositions();
      deviation=std::max(deviation,(positions.bottomRows(joints).colwise()-start.tail(joints)).cwiseAbs().maxCoeff());
      Eigen::MatrixXd head(start.size(),4), tail(start.size(),4);
      head << source.getJuncPos(0), source.getJuncVel(0), source.getJuncAcc(0), source.getJuncJerk(0);
      tail << source.getJuncPos(pieces), source.getJuncVel(pieces), source.getJuncAcc(pieces), source.getJuncJerk(pieces);
      head.col(0).tail(joints)=start.tail(joints);
      if(i) head.bottomRightCorner(joints,3).setZero();
      tail.col(0).tail(joints)=start.tail(joints);
      tail.bottomRightCorner(joints,3).setZero();
      Eigen::MatrixXd inner=positions.middleCols(1,pieces-1);
      inner.bottomRows(joints).colwise()=start.tail(joints);
      replacement[i].reset(head,tail,pieces);
      replacement[i].generate(inner,source.getDurations());
      const auto fit=replacement[i].getTraj(gears[i]);
      const double duration=fit.getTotalDuration();
      if (!std::isfinite(duration) || duration<=0.) return false;
      const int samples=std::max(1,int(std::ceil(duration/.05)));
      for(int j=0;j<=samples;++j) {
        const double t=duration*j/samples;
        const auto pos=fit.getPos(t);
        const Eigen::Vector3d base(pos.x(),pos.y(),fit.getCarAngle(t));
        const Eigen::VectorXd arm=pos.tail(joints);
        int type=-1;
        bool valid=false;
        const ros::Time query=std::min(horizon,now+ros::Duration(epoch+t));
        if(!pos.allFinite() || !base.allFinite() || model.checkPlanningCollision(base,arm,false,type) ||
           model.checkDynamicObstacleCollision(base,arm,false,type) ||
           model.checkPredictedDynamicObstacleCollision(base,arm,query,tracks,false,type,valid) || !valid)
          return false;
      }
      epoch+=duration;
    }
    if(deviation<.01) return false;
    seeds.swap(replacement);
    ROS_INFO("[FSM] Keep measured arm in checked native pass seed (removed %.3f rad joint excursion).",deviation);
    return true;
  }

  // When the ordinary side waypoint is nearly abreast of the goal, running
  // parallel all the way to it leaves only a sideways parking manoeuvre.
  // Suggest a point partway back from the far obstacle face to the real
  // goal. The caller must check the new position AND its inward tangent.
  static bool inwardPassWaypoint(const Eigen::Vector2d &start, const Eigen::Vector2d &goal,
                                 const Eigen::Vector2d &forward, double far_surface,
                                 const Eigen::Vector2d &flank, Eigen::Vector2d &point, double &yaw)
  {
    const Eigen::Vector2d side(-forward.y(), forward.x());
    const double across = side.dot(goal - flank);
    if (std::abs(across) < 0.20 || forward.dot(goal - flank) >= std::abs(across))
      return false;
    const Eigen::Vector2d shoulder = flank + (far_surface - forward.dot(flank - start)) * forward;
    const double ahead = forward.dot(goal - shoulder);
    if (ahead <= 0.0)
      return false;
    const Eigen::Vector2d takeoff = shoulder + std::max(0.0, -far_surface) * forward;
    // Reserve forward distance for the second, straightening half of the S.
    // In the measured centre case a halfway point already needs >65 degrees
    // to reach the goal from the outside flank.
    point = takeoff + 0.25 * (goal - takeoff);
    if (forward.dot(point - start) < 0.20)
      return false;
    const Eigen::Vector2d tangent = forward + std::max(-0.6, std::min(0.6, across / ahead)) * side;
    yaw = std::atan2(tangent.y(), tangent.x());
    return true;
  }

  // When MPPI has already reached an open side, searching all the way back
  // to the original goal can send the front end across the obstacle again.
  // Aim the native search beyond the tracked surface on the current side.
  // This is only a search target. The optimizer and publication checks still
  // validate every resulting whole-body trajectory against the latest map.
  static bool stationaryPassTarget(const plan_env::DynamicPointSnapshot &tracks,
                                   GridMap &map, MMConfig &model,
                                   const Eigen::VectorXd &start, const Eigen::Vector2d &forward,
                                   Eigen::VectorXd &goal, double &goal_yaw, bool prefer_inward = true)
  {
    if (!singleStationaryTrack(tracks))
      return false;
    const Eigen::Vector2d side(-forward.y(), forward.x());
    const ros::Time furthest = tracks.stamp + ros::Duration(map.dynamicPointMaxPredictionTime());
    plan_env::PredictedPositionVector predicted;
    double uncertainty = 0.0;
    if (!map.getPredictedDynamicObstaclePositions(tracks, furthest, predicted, uncertainty))
      return false;
    double near_axial = std::numeric_limits<double>::infinity(), far_axial = -near_axial;
    double left = -near_axial, right = near_axial;
    for (const auto &p : predicted) {
      const Eigen::Vector2d relative = p.head<2>() - start.head<2>();
      near_axial = std::min(near_axial, forward.dot(relative));
      far_axial = std::max(far_axial, forward.dot(relative));
      left = std::max(left, side.dot(relative));
      right = std::min(right, side.dot(relative));
    }
    std::vector<Eigen::Vector3d> centers;
    model.getCarPts(Eigen::Vector3d::Zero(), centers);
    double rear = 0.0, half_width = 0.0;
    for (size_t i = 0; i < centers.size(); ++i) {
      rear = std::max(rear, -centers[i].x() + model.getBaseSphereRadius(i));
      half_width = std::max(half_width, std::abs(centers[i].y()) + model.getBaseSphereRadius(i));
    }
    // The robot must already be on one side; this branch never chooses
    // a side across a wall or forces its way into the occupied corridor.
    const double gap = std::max(right, -left);
    const double clearance = uncertainty + 2.0 * model.getMapResolution();
    const double past = far_axial + rear + clearance;
    const double remaining = forward.dot(goal.head<2>() - start.head<2>());
    if (centers.empty() || gap < half_width || near_axial > 1.5 ||
        gap > half_width + clearance + 0.6 || past < 0.20 || remaining < past - clearance)
      return false;
    const double side_step = std::copysign(std::max(0.0, half_width + clearance - gap), -right);
    Eigen::Vector2d waypoint = start.head<2>() +
        std::min(remaining, past) * forward + side_step * side;
    double yaw = std::atan2(forward.y(), forward.x());
    const Eigen::VectorXd arm = start.tail(start.size() - 2);
    auto clear = [&](const Eigen::Vector2d &point, double heading) {
      const Eigen::Vector3d base(point.x(), point.y(), heading);
      int type = -1;
      bool query_valid = false;
      return !model.checkPlanningCollision(base, arm, false, type) &&
             !model.checkDynamicObstacleCollision(base, arm, false, type) &&
             !model.checkPredictedDynamicObstacleCollision(base, arm, furthest, tracks, false,
                                                           type, query_valid) && query_valid;
    };
    Eigen::Vector2d inward;
    double inward_yaw;
    bool found_inward = false;
    if (prefer_inward && inwardPassWaypoint(start.head<2>(), goal.head<2>(), forward, far_axial,
                           waypoint, inward, inward_yaw)) {
      // The direct return may still be inside the predicted footprint. Probe
      // back toward the proven flank, keeping forward room and an inward yaw.
      const Eigen::Vector2d offset = waypoint - inward;
      for (const double along : {0.0, 0.5}) {
        for (const double outward : {0.0, 0.5, 1.0}) {
          const Eigen::Vector2d probe = inward + along * forward.dot(offset) * forward +
                                        outward * side.dot(offset) * side;
          if (!clear(probe, inward_yaw)) continue;
          waypoint = probe;
          yaw = inward_yaw;
          found_inward = true;
          break;
        }
        if (found_inward) break;
      }
    }
    if (found_inward) {
      ROS_INFO("[FSM][DetourRejoin] Checked inward pass waypoint (%.2f, %.2f), yaw %.2f rad.",
               waypoint.x(), waypoint.y(), yaw);
    } else if (!clear(waypoint, yaw)) {
      return false;
    }
    goal = start;
    goal.head<2>() = waypoint;
    goal_yaw = yaw;
    ROS_INFO("[FSM] Search past stationary track %u on the measured side: (%.2f, %.2f) to (%.2f, %.2f).",
             tracks.points.front().track_id, start.x(), start.y(), waypoint.x(), waypoint.y());
    return true;
  }

  // Each knot stores cumulative arc length and execution time. Both are
  // linear within a native straight/constant-curvature segment.
  static void appendReturnSegment(std::vector<Eigen::Vector2d> &profile, double meters,
                                  double radians, double wheel, double yaw_rate, double wheel_base)
  {
    if (meters <= 1e-10) return;
    const double duration = std::max({meters/std::min(.14, wheel), radians/yaw_rate,
                                      (meters + .5*wheel_base*radians)/wheel});
    profile.push_back(profile.back() + Eigen::Vector2d(meters, duration));
  }

  static double interpolateReturnProfile(const std::vector<Eigen::Vector2d> &profile, double value, int axis)
  {
    for (size_t i=1; i<profile.size(); ++i) {
      if (value > profile[i][axis]) continue;
      const auto &a=profile[i-1], &b=profile[i];
      const double f=(value-a[axis])/(b[axis]-a[axis]);
      return a[1-axis] + f*(b[1-axis]-a[1-axis]);
    }
    return profile.back()[1-axis];
  }

  static bool checkedReturnPrediction(const plan_env::DynamicPointSnapshot &tracks, GridMap &map,
                                      MMConfig &model, const Eigen::VectorXd &start_arm,
                                      const Eigen::VectorXd &goal_arm, double resume_scale,
                                      const std::vector<Eigen::Vector2d> &profile,
                                      const std::function<Eigen::Vector3d(double)> &pose)
  {
    const ros::Time now=ros::Time::now();
    const double age=now.toSec()-tracks.stamp.toSec();
    const double horizon=map.dynamicPointMaxPredictionTime();
    if (!tracks.valid || age < -.005 || age >= horizon || profile.size()<2 ||
        !profile.back().allFinite() || !(resume_scale>0. && resume_scale<=1.)) return false;
    const ros::Time begin=now.toSec()<tracks.stamp.toSec() ? tracks.stamp : now;
    const double remaining=horizon-std::max(0.,age);
    for (double scale : {resume_scale, std::max(.1,.5*resume_scale)}) {
      for (double wall=0.;; wall=std::min(remaining,wall+.05)) {
        const double f=interpolateReturnProfile(profile,wall*scale,1)/profile.back().x();
        const Eigen::VectorXd arm=(1.-f)*start_arm+f*goal_arm;
        const ros::Time query=wall>=remaining ? tracks.stamp+ros::Duration(horizon) : begin+ros::Duration(wall);
        int type=-1;
        bool valid=false;
        if (model.checkPredictedDynamicObstacleCollision(pose(f),arm,query,tracks,false,type,valid) || !valid)
          return false;
        if (wall>=remaining) break;
      }
    }
    return true;
  }

  // Native one-shot search accepts at most one change of gear per connection.
  // A side-by-side start and goal can require reverse-forward-reverse in an
  // otherwise clear, compact lane. Split that real Reeds-Shepp connection so
  // each native search can finish a single manoeuvre without a wide loop.
  static bool stationaryReconnectTarget(const plan_env::DynamicPointSnapshot &tracks,
                                        MMConfig &model, GridMap &map, const Eigen::VectorXd &start,
                                        double start_yaw, Eigen::VectorXd &goal, double &goal_yaw,
                                        double yaw_rate, double resume_scale)
  {
    namespace ob = ompl::base;
    const double chord = (goal - start).head<2>().norm();
    if (!singleStationaryTrack(tracks) || chord < 0.45 || chord > 2.0)
      return false;
    const double wheel=.8*model.getBaseMaxVel(), wheel_base=model.getBaseWheelBase();
    yaw_rate=std::min(yaw_rate,2.*wheel/wheel_base);
    if (!(wheel>0. && yaw_rate>0. && wheel_base>0.)) return false;
    const Eigen::VectorXd arm = start.tail(start.size() - 2);
    for (double radius : {0.4, 0.2}) { // both radii belong to the native one-shot search
      auto space = std::make_shared<ob::ReedsSheppStateSpace>(radius);
      ob::ScopedState<> from(space), to(space), sample(space);
      from[0] = start.x(); from[1] = start.y(); from[2] = start_yaw;
      to[0] = goal.x(); to[1] = goal.y(); to[2] = goal_yaw;
      auto path = space->reedsShepp(from(), to());
      const double length = radius * path.length();
      std::vector<Eigen::Vector2d> profile{{0.,0.}};
      int previous = 0;
      std::vector<double> switches;
      double distance = 0.0;
      for (int j=0;j<5;++j) {
        const double piece=path.length_[j];
        if (std::abs(piece) < 1e-6) continue;
        const int gear = piece > 0.0 ? 1 : -1;
        if (previous && gear != previous) switches.push_back(distance);
        distance += radius * std::abs(piece);
        const double radians=path.type_[j]==ob::ReedsSheppStateSpace::RS_STRAIGHT ? 0. : std::abs(piece);
        appendReturnSegment(profile,radius*std::abs(piece),radians,wheel,yaw_rate,wheel_base);
        previous = gear;
      }
      if (switches.size() != 2) continue;
      const double fraction = 0.5 * (switches[0] + switches[1]) / length;
      space->interpolate(from(), to(), fraction, sample());
      const Eigen::Vector3d mid(sample[0], sample[1], sample[2]);
      if ((mid.head<2>() - start.head<2>()).norm() < 0.22 ||
          (mid.head<2>() - goal.head<2>()).norm() < 0.22)
        continue;
      bool clear = true;
      const int steps = std::max(2, int(std::ceil(length / 0.06)));
      auto pose=[&](double f) {
        space->interpolate(from(), to(), f, sample());
        return Eigen::Vector3d(sample[0], sample[1], sample[2]);
      };
      for (int j = 0; j <= steps; ++j) {
        const Eigen::Vector3d base=pose(double(j)/steps);
        int type = -1;
        if (model.checkPlanningCollision(base, arm, false, type) ||
            model.checkDynamicObstacleCollision(base, arm, false, type)) {
          clear = false;
          break;
        }
      }
      if (!clear || !checkedReturnPrediction(tracks,map,model,arm,arm,resume_scale,profile,pose)) continue;
      goal = start;
      goal.head<2>() = mid.head<2>();
      goal_yaw = mid.z();
      ROS_INFO("[FSM] Split native two-gear-change return at checked pose (%.2f, %.2f, %.2f), radius %.2f.",
               mid.x(), mid.y(), mid.z(), radius);
      return true;
    }
    return false;
  }

  // Near the real goal, native Reeds-Shepp can finish with a few centimetres
  // of opposite gear. The extra stop and two tiny spline pieces repeatedly
  // exhausted the optimizer. Try a single-gear native Dubins connection to
  // the exact same final position and heading. Both forward and reverse are
  // evaluated as positive travel in their respective heading coordinates.
  static bool singleGearReturn(const plan_env::DynamicPointSnapshot &tracks,
                               MMConfig &model, GridMap &map, const Eigen::VectorXd &start,
                               double start_yaw, const Eigen::VectorXd &goal, double goal_yaw,
                               std::vector<Eigen::Vector3d> &knots, int &gear, double &length,
                               double yaw_rate_limit, double resume_scale, std::size_t &next_curve, std::vector<double> &times,
                               const double *forward_heading = nullptr, bool forward_final = false)
  {
    namespace ob = ompl::base;
    const double chord = (goal - start).head<2>().norm();
    if (!(singleStationaryTrack(tracks) || (forward_final && tracks.valid)) || chord < 0.15 || chord > (forward_heading ? 2.2 : 0.85))
      return false;
    struct Curve { double length; double radius; int gear; std::vector<Eigen::Vector2d> profile; };
    const double wheel_speed = 0.80 * model.getBaseMaxVel();
    const double speed = std::min(0.14, wheel_speed);
    const double yaw_rate = std::min(yaw_rate_limit, 2.*wheel_speed/model.getBaseWheelBase());
    if (!(speed > 0. && yaw_rate > 0.)) return false;
    std::vector<Curve> curves;
    for (double radius : {0.4, 0.2, 0.1}) {
      auto space = std::make_shared<ob::DubinsStateSpace>(radius);
      ob::ScopedState<> a(space), b(space);
      a[0] = start.x(); a[1] = start.y(); b[0] = goal.x(); b[1] = goal.y();
      for (int sign : {1, -1}) {
        if ((forward_heading || forward_final) && sign < 0) continue;
        const double offset = sign < 0 ? M_PI : 0.0;
        a[2] = start_yaw + offset; b[2] = goal_yaw + offset;
        const double d = space->distance(a(), b());
        if (std::isfinite(d) && d <= std::max(0.8, 2.3 * chord)) {
          const auto path = space->dubins(a(),b());
          std::vector<Eigen::Vector2d> profile{{0.,0.}};
          for(int j=0;j<3;++j) {
            const double radians=path.type_[j]==ob::DubinsStateSpace::DUBINS_STRAIGHT ? 0. : path.length_[j];
            appendReturnSegment(profile,radius*path.length_[j],radians,wheel_speed,yaw_rate,model.getBaseWheelBase());
          }
          curves.push_back({d, radius, sign, std::move(profile)});
        }
      }
    }
    std::sort(curves.begin(), curves.end(), [](const Curve &a, const Curve &b) {
      return a.profile.back().y() < b.profile.back().y();
    });
    const double resolution = model.getMapResolution();
    for (size_t attempt=0; attempt<curves.size(); ++attempt) {
      const size_t choice=(next_curve+attempt)%curves.size();
      const auto &curve=curves[choice];
      auto space = std::make_shared<ob::DubinsStateSpace>(curve.radius);
      ob::ScopedState<> a(space), b(space), s(space);
      const double offset = curve.gear < 0 ? M_PI : 0.0;
      a[0] = start.x(); a[1] = start.y(); a[2] = start_yaw + offset;
      b[0] = goal.x(); b[1] = goal.y(); b[2] = goal_yaw + offset;
      // Preserve the tightest curves with at least one interior knot per
      // 60 degrees of turning. Probe more densely than the eventual knots.
      const int pieces = std::max(2, int(std::ceil(curve.length / std::min(.16, curve.radius))));
      const int substeps = std::max(2, int(std::ceil(curve.length / (pieces * resolution))));
      const int samples = substeps * pieces;
      std::vector<Eigen::Vector3d> points;
      std::vector<double> durations;
      auto pose=[&](double f) {
        space->interpolate(a(), b(), f, s());
        return Eigen::Vector3d(s[0],s[1],std::remainder(s[2]-offset,2.*M_PI));
      };
      // For a forward approach, fit a few well-spaced knots. Refining every
      // straight metre at the small turning radius exhausted the optimizer.
      // Probe the exact same dense set of whole-body poses in either case.
      const int fit_pieces = (forward_heading || forward_final) ? std::min(pieces, std::max(2, int(std::ceil(curve.length/.40)))) : pieces;
      int knot_index = 0;
      double previous_time=0.;
      for (int j = 0; j <= samples; ++j) {
        const double f = double(j) / samples;
        const Eigen::Vector3d base=pose(f);
        // An early return should keep advancing toward the terminal heading.
        // The ordinary parking manoeuvres remain available on a later search.
        if (forward_heading && std::cos(base.z()-*forward_heading) < 0.5) break;
        const Eigen::VectorXd arm = ((1.0-f)*start + f*goal).tail(start.size()-2);
        int type = -1;
        if (model.checkPlanningCollision(base, arm, false, type) ||
            model.checkDynamicObstacleCollision(base, arm, false, type))
          break;
        if (j == substeps * std::lround(double(knot_index) * pieces / fit_pieces)) {
          ++knot_index;
          points.push_back(base);
          const double time=interpolateReturnProfile(curve.profile,f*curve.length,0);
          if(j) durations.push_back(time-previous_time);
          previous_time=time;
        }
      }
      if (int(points.size()) != fit_pieces+1 ||
          !checkedReturnPrediction(tracks,map,model,start.tail(start.size()-2),goal.tail(goal.size()-2),
                                   resume_scale,curve.profile,pose)) continue;
      knots.swap(points);
      times.swap(durations);
      next_curve=(choice+1)%curves.size();
      gear = curve.gear;
      length = curve.length;
      ROS_INFO("[FSM] Native single-gear connection to (%.2f, %.2f), gear %d, length %.2f, radius %.2f, early=%d.",
               goal.x(), goal.y(), gear, length, curve.radius, forward_heading != nullptr);
      return true;
    }
    return false;
  }

  bool MMPlannerManager::reboundReplan(
      const Eigen::VectorXd &start_pt, const Eigen::VectorXd &start_vel, 
      const Eigen::VectorXd &start_acc,const Eigen::VectorXd &start_jerk,
      const double start_yaw, const int start_singul, const bool start_gripper, const double trajectory_start_time, 
      const Eigen::VectorXd &local_target_pt, const Eigen::VectorXd &local_target_vel,
      const Eigen::VectorXd &local_target_acc, double local_target_yaw, const bool local_target_gripper,
      const bool flag_polyInit, const bool flag_randomPolyTraj,
      const bool have_local_traj, double &init_time, double &opt_time,
      const bool wait_for_start, bool plan_detour_prefix, bool reconnect_from_side, bool stopped_on_final,
      const mppi_detour::Prefix* moving_prefix, bool* prefix_used)
  {
    if (prefix_used) *prefix_used = false;
    static int count = 0;

    printf("\033[47;30m\n[replan %d]==============================================\033[0m\n", count++);

    ros::Time t_start = ros::Time::now();
    ros::Duration t_init, t_opt;

    /*** STEP 1: INIT ***/
    std::vector<poly_traj::MinSnapOpt<8>> initMJO_container;
    std::vector<int> singul_container;
    auto search_goal = local_target_pt, search_velocity = local_target_vel, search_accel = local_target_acc;
    double search_yaw = local_target_yaw;
    start_gear_conflict_ = false;
    bool searching_past_track = false;
    bool splitting_return = false;
    std::vector<Eigen::Vector3d> return_knots;
    std::vector<double> return_times;
    int return_gear = 0;
    double return_length = 0.0;
    plan_env::DynamicPointSnapshot tracks;
    if (plan_detour_prefix) {
      tracks = grid_map_->getDynamicPointSnapshot(ros::Time::now());
      const auto &global = traj_container_.global_traj;
      // A retracted reference grants no execution authority. A fresh stopped
      // measurement may still seed a forward fit to its verified final goal.
      // Use the final approach direction even on a short regenerated global curve.
      const Eigen::Vector2d approach(std::cos(search_yaw),std::sin(search_yaw));
      const bool passed_on_final = stopped_on_final && tracks.valid &&
          (tracks.points.empty() || rearPastTrackedSurface(tracks,*mm_config_,start_pt,start_yaw,approach));
      const Eigen::Vector2d travel(std::cos(start_yaw),std::sin(start_yaw));
      const Eigen::Vector2d to_final = (search_goal-start_pt).head<2>();
      if (passed_on_final && (approach.dot(to_final)>0. || travel.dot(to_final)>0.)) {
        singleGearReturn(tracks,*mm_config_,*grid_map_,start_pt,start_yaw,search_goal,search_yaw,
                         return_knots,return_gear,return_length,return_yaw_rate_,return_resume_scale_,
                         next_return_curve_,return_times,nullptr,true);
      }
      if (return_knots.empty() && try_pass_waypoint_ && global.traj.getPieceNum() > 0) {
        const Eigen::Vector2d axis = (global.traj.getPos(global.duration) - global.traj.getPos(0.0)).head<2>();
        // Before extending a flank parallel to a nearby goal, try the actual
        // goal with the ordinary checked single-gear initializer. This is
        // only a seed for a measured-stop repair, never a moving splice.
        const Eigen::Vector2d terminal_axis(std::cos(search_yaw), std::sin(search_yaw));
        const Eigen::Vector2d to_goal = (search_goal-start_pt).head<2>();
        // If the diagonal solve failed at this same pose, give the original
        // flank search a turn. A checked waypoint alone does not imply a fit.
        const bool prefer_inward = !last_inward_pass_start_ ||
            (start_pt.head<2>() - *last_inward_pass_start_).norm() > 0.20;
        last_inward_pass_start_ = boost::none;
        const bool aiming_at_goal = (global.traj.getPos(global.duration)-search_goal).norm() < 0.02;
        if (prefer_inward && axis.norm() > 0.5 && aiming_at_goal &&
            terminal_axis.dot(to_goal) > 0.35 && std::abs(terminal_axis.x()*to_goal.y() -
                                                         terminal_axis.y()*to_goal.x()) > 0.25) {
          singleGearReturn(tracks, *mm_config_, *grid_map_, start_pt, start_yaw, search_goal, search_yaw,
                           return_knots, return_gear, return_length, return_yaw_rate_, return_resume_scale_,
                           next_return_curve_, return_times, &local_target_yaw);
        }
        if (return_knots.empty() && axis.norm() > 0.5)
          searching_past_track = stationaryPassTarget(tracks, *grid_map_, *mm_config_, start_pt,
                                                      axis.normalized(), search_goal, search_yaw, prefer_inward);
        if (searching_past_track && prefer_inward) {
          // A feasible inward waypoint can still yield a reversing A* seed.
          // Prefer a checked forward curve to the very same position and yaw.
          singleGearReturn(tracks, *mm_config_, *grid_map_, start_pt, start_yaw, search_goal, search_yaw,
                           return_knots, return_gear, return_length, return_yaw_rate_, return_resume_scale_,
                           next_return_curve_, return_times, &local_target_yaw);
        }
        if (aiming_at_goal && searching_past_track && !return_knots.empty()) {
          // Join two checked forward arcs at their common position and tangent
          // when the far side is already clear. The optimizer fits one gear
          // all the way to the true goal, without stopping at the waypoint.
          std::vector<Eigen::Vector3d> onward;
          std::vector<double> onward_times;
          int onward_gear = 0;
          double onward_length = 0.;
          std::size_t first_curve = 0;
          if (singleGearReturn(tracks, *mm_config_, *grid_map_, search_goal, search_yaw,
                               local_target_pt, local_target_yaw, onward, onward_gear, onward_length,
                               return_yaw_rate_, return_resume_scale_, first_curve, onward_times, &local_target_yaw)) {
            return_knots.insert(return_knots.end(), onward.begin()+1, onward.end());
            return_times.insert(return_times.end(), onward_times.begin(), onward_times.end());
            search_goal = local_target_pt;
            search_yaw = local_target_yaw;
            searching_past_track = false;
            ROS_INFO("[FSM][DetourRejoin] Joined checked forward arcs through the flank to the true goal.");
          }
        }
        if (prefer_inward && (searching_past_track || !return_knots.empty()))
          last_inward_pass_start_ = start_pt.head<2>().eval();
        if (return_knots.empty() && !searching_past_track && (reconnect_from_side || passed_on_final) && allow_reverse_ &&
            !singleGearReturn(tracks, *mm_config_, *grid_map_, start_pt, start_yaw,
                              search_goal, search_yaw, return_knots, return_gear, return_length,
                              return_yaw_rate_, return_resume_scale_, next_return_curve_, return_times))
          splitting_return = stationaryReconnectTarget(tracks, *mm_config_, *grid_map_, start_pt,
                                                       start_yaw, search_goal, search_yaw, return_yaw_rate_, return_resume_scale_);
      }
    }
    // Alternate with the original full search after a failed side search:
    // another obstacle may invalidate the old side.
    const bool new_search_target = searching_past_track || splitting_return;
    try_pass_waypoint_ = !new_search_target && return_knots.empty();
    if (new_search_target) {
      search_velocity.setZero();
      search_velocity.head<2>() = pp_.mobile_base_non_singul_vel_ * Eigen::Vector2d(std::cos(search_yaw), std::sin(search_yaw));
      search_accel.setZero();
    }
    Eigen::VectorXd search_start_velocity = start_vel;
    if (splitting_return) search_start_velocity.head<2>().setZero();
    if (!return_knots.empty()) {
      // Use the original measured arm, desired goal joints and native MINCO
      // representation. The resulting seed has no command authority.
      const int pieces = int(return_knots.size()) - 1;
      Eigen::MatrixXd head(start_pt.size(), 4), tail(start_pt.size(), 4), inner(start_pt.size(), pieces-1);
      head << start_pt, start_vel, start_acc, start_jerk;
      tail << search_goal, search_velocity, search_accel, Eigen::VectorXd::Zero(start_pt.size());
      head.col(1).head<2>() = return_gear * pp_.mobile_base_non_singul_vel_ *
          Eigen::Vector2d(std::cos(start_yaw), std::sin(start_yaw));
      tail.col(1).head<2>() *= return_gear;
      std::vector<std::vector<Eigen::Vector2d>> path(1);
      for (int j=0; j<=pieces; ++j) {
        path[0].push_back(return_knots[j].head<2>());
        if (j==0 || j==pieces) continue;
        const double f=double(j)/pieces;
        inner.col(j-1) = (1.0-f)*start_pt + f*search_goal;
        inner.col(j-1).head<2>() = return_knots[j].head<2>();
      }
      const Eigen::VectorXd durations=Eigen::Map<const Eigen::VectorXd>(return_times.data(), pieces);
      initMJO_container.resize(1);
      initMJO_container[0].reset(head, tail, pieces);
      initMJO_container[0].generate(inner, durations);
      singul_container.push_back(return_gear);
      visualization_->displayAStarList(path, 0);
      visualization_->displayInitWaypoints(path[0], 0.2, 0);
    } else if (!computeInitReferenceState(start_pt, search_start_velocity, start_acc, start_jerk, start_yaw,
                                   splitting_return ? 0 : start_singul, start_gripper,
                                   search_goal, search_velocity, search_accel, search_yaw,
                                   new_search_target ? start_gripper : local_target_gripper,
                                   initMJO_container, singul_container, 
                                   flag_polyInit, new_search_target ? 0 : continous_failures_count_)){return false;}

    if (plan_detour_prefix && !new_search_target && return_knots.empty())
      keepFirstDetourLeg(initMJO_container, singul_container, start_pt, local_target_pt,
                         pp_.mobile_base_non_singul_vel_, *mm_config_, tracks);
    if (searching_past_track)
      measuredArmPassSeed(initMJO_container, singul_container, start_pt, tracks, *mm_config_, *grid_map_);

    if (moving_prefix && !initMJO_container.empty() && !singul_container.empty()) {
      const auto now = ros::Time::now();
      const auto measured = grid_map_->getDynamicPointSnapshot(now);
      const auto &hint = *moving_prefix;
      const char* reason = "expired_or_changed_scan";
      if (now.toSec() < trajectory_start_time && measured.valid &&
          measured.stamp.toSec()+1e-6 >= hint.scan &&
          (!hint.track || std::any_of(measured.points.begin(), measured.points.end(),
              [&](const plan_env::DynamicPoint &p){ return p.track_id == hint.track; }))) {
        auto clear = [&](const Eigen::VectorXd &pos, double yaw, double offset) {
          const Eigen::Vector3d base(pos.x(),pos.y(),yaw);
          const Eigen::VectorXd arm=pos.tail(6);
          const ros::Time query(trajectory_start_time+offset);
          int type=-1;
          bool valid=false;
          return query <= measured.stamp+ros::Duration(grid_map_->dynamicPointMaxPredictionTime()) &&
              !mm_config_->checkPlanningCollision(base,arm,false,type) &&
              !mm_config_->checkDynamicObstacleCollision(base,arm,false,type) &&
              !mm_config_->checkPredictedDynamicObstacleCollision(base,arm,query,measured,false,type,valid) && valid;
        };
        reason=mppi_detour::guide(initMJO_container.front(),singul_container.front(),start_yaw,
                                  hint,trajectory_start_time,clear);
      }
      if (prefix_used) *prefix_used = std::string(reason)=="used";
      ROS_INFO("[MPPIDetourPrefix] seed=%s hint=%.9f reference=%.9f activation=%.9f",
               reason,hint.stamp,hint.reference,trajectory_start_time);
    }

    Eigen::VectorXd init_len(7);
    double init_dura = 0.0;
    init_len.setZero();
    for(unsigned int i = 0; i < initMJO_container.size(); ++i){
      Eigen::MatrixXd cst_pts = initMJO_container[i].getInitConstrainPoints(1);
      Eigen::VectorXd time_list = initMJO_container[i].get_T1();
      Eigen::VectorXd pos1 = cst_pts.col(0), pos2;
      init_dura += time_list.lpNorm<1>();
      for(unsigned int j = 1; j < cst_pts.cols(); ++j){
        pos2 = cst_pts.col(j);
        init_len(0) += (pos2 - pos1).head(2).norm();
        init_len.tail(6) += ((pos2 - pos1).tail(6)).cwiseAbs();
        pos1 = pos2;
      }
    }
    


    if(initMJO_container.size() != singul_container.size()){
      ROS_ERROR("initMJO_container size = %d != singul_container size = %d", (int)initMJO_container.size(), (int)singul_container.size());
    }
    ploy_traj_opt_->clear_resize_Cps_container(initMJO_container.size());
    std::vector<Eigen::Vector2d> disp_point_set;
    std::vector<Eigen::MatrixXd> iniStates_container;
    std::vector<Eigen::MatrixXd> finStates_container;
    std::vector<Eigen::MatrixXd> initInnerPts_container;
    std::vector<Eigen::VectorXd> initT_container;
    Eigen::MatrixXd cstr_pts;
    for(unsigned int i = 0; i < initMJO_container.size(); ++i){
      cstr_pts = initMJO_container[i].getInitConstrainPoints(ploy_traj_opt_->get_cps_num_prePiece_());
      ploy_traj_opt_->setControlPoints(i, cstr_pts);

      poly_traj::Trajectory<7> initTraj = initMJO_container[i].getTraj(singul_container[i]);

      initT_container.push_back(initTraj.getDurations());

      int PN = initTraj.getPieceNum();
      Eigen::MatrixXd all_pos = initTraj.getPositions();
      Eigen::MatrixXd innerPts = all_pos.block(0, 1, pp_.traj_dim_, PN - 1);
      initInnerPts_container.push_back(innerPts);

      Eigen::MatrixXd headState, tailState;
      headState.resize(pp_.traj_dim_, 4);
      tailState.resize(pp_.traj_dim_, 4);
      headState << initTraj.getJuncPos(0), initTraj.getJuncVel(0), initTraj.getJuncAcc(0),initTraj.getJuncJerk(0);
      tailState << initTraj.getJuncPos(PN), initTraj.getJuncVel(PN), initTraj.getJuncAcc(PN),initTraj.getJuncJerk(PN);
      iniStates_container.push_back(headState);
      finStates_container.push_back(tailState);
      for (int j = 0; j < cstr_pts.cols(); ++j)
        disp_point_set.push_back(cstr_pts.col(j).head(2));
    }
    visualization_->displayInitCtrlPts(disp_point_set, 0.06, 0);
    
    t_init = ros::Time::now() - t_start;
    t_start = ros::Time::now();
    
    /*** STEP 2: OPTIMIZE ***/
    bool flag_success = false;
    vector<vector<Eigen::Vector3d>> vis_trajs;
    
    
    Eigen::MatrixXd opt_waypoints;
    Eigen::VectorXd time_list;
    vector<vector<Eigen::Vector2d>> his_trajs;
    
    
    std::vector<Eigen::VectorXd> optT_container, optEECps_container;
    std::vector<Eigen::MatrixXd> optWps_container;
    std::vector<Eigen::MatrixXd> optCps_container;
    
    flag_success = ploy_traj_opt_->OptimizeTrajectory_lbfgs(iniStates_container, finStates_container,
                                                            initInnerPts_container, initT_container, singul_container,
                                                            optCps_container, optWps_container, optT_container, optEECps_container);
    t_opt = ros::Time::now() - t_start;

    if(!flag_success){
      for(unsigned int i = 0; i < optCps_container.size(); ++i){
        visualization_->displayFailedList(optCps_container[i], i);
      }
      continous_failures_count_++;
      return false;
    }
    static double sum_time = 0;
    static int count_success = 0;
    sum_time += (t_init + t_opt).toSec();
    count_success++;
    init_time = t_init.toSec() * 1000;
    opt_time = t_opt.toSec() * 1000;
    cout << "\033[34mtotal time: " << (t_init + t_opt).toSec() * 1000
         << ", init: " << t_init.toSec() * 1000
         << ", optimize: " << t_opt.toSec() * 1000
         << ", avg_time: " << sum_time / count_success * 1000.0
         << ", count_success: " << count_success << "\033[0m"<< endl;
    average_plan_time_ = sum_time / count_success;

    double traj_start_time;
    if(have_local_traj){
      double delta_replan_time = trajectory_start_time - ros::Time::now().toSec();
      // Moving MPPI repairs are published ahead of activation. Its adapter
      // retains the old reference until this unchanged future start stamp.
      if (wait_for_start && delta_replan_time > 0)
        ros::Duration(delta_replan_time).sleep();
      traj_start_time = trajectory_start_time;
    }
    else{
      traj_start_time = ros::Time::now().toSec();
    }

    traj_container_.singul_traj_data.clearSingulTraj();
    for(unsigned int i = 0; i < singul_container.size(); ++i){
      traj_container_.singul_traj_data.addSingulTraj((*ploy_traj_opt_->getMinSnapOptContainerPtr())[i].getTraj(singul_container[i]), traj_start_time);
      traj_start_time = traj_container_.singul_traj_data.singul_traj.back().end_time;
    }
    visualization_->displayOptimalCtrlPts(optCps_container, 0);

    vector<Eigen::Vector2d> display_pts;
    Eigen::Vector2d pts;
    for(unsigned int i = 0; i < optWps_container.size(); ++i){
      display_pts.clear();
      opt_waypoints = optWps_container[i];
      time_list = optT_container[i];
      pts = opt_waypoints.col(0).head(2);
      display_pts.push_back(pts);
      for(unsigned int j = 1; j < opt_waypoints.cols(); ++j)
      {
        pts = opt_waypoints.col(j).head(2);
        display_pts.push_back(pts);
      }
      visualization_->displayOptWaypoints(display_pts, 0.2, i);
    }
    
    // success. YoY
    continous_failures_count_ = 0;
    next_return_curve_ = 0;
    return true;
  }

  bool MMPlannerManager::EmergencyStop(Eigen::VectorXd stop_pos, double stop_yaw,  const int singul){
    auto ZERO = Eigen::VectorXd::Zero(pp_.traj_dim_);
    Eigen::MatrixXd headState, tailState;
    headState.resize(pp_.traj_dim_, 4);
    tailState.resize(pp_.traj_dim_, 4);
    headState.block(0, 0, pp_.traj_dim_, 4) << stop_pos, ZERO, ZERO, ZERO;
    tailState = headState;
    poly_traj::MinSnapOpt<8> stopMJO;
    stopMJO.reset(headState, tailState, 2);
    stopMJO.generate(stop_pos, Eigen::Vector2d(1.0, 1.0));

    
    traj_container_.singul_traj_data.clearSingulTraj();
    traj_container_.singul_traj_data.addSingulTraj(stopMJO.getTraj(singul), ros::Time::now().toSec());

    return true;
  }

  // FIXME singul
  bool MMPlannerManager::planGlobalTrajWaypoints(
      const Eigen::VectorXd &start_pos, const double start_yaw, const Eigen::VectorXd &start_vel, const Eigen::VectorXd &start_acc,
      const std::vector<Eigen::VectorXd> &waypoints, const double end_yaw, const Eigen::VectorXd &end_vel, const Eigen::VectorXd &end_acc)
  {
    last_inward_pass_start_ = boost::none;
    int start_singul = 1;
    poly_traj::MinSnapOpt<8> globalMJO;
    Eigen::MatrixXd headState, tailState;
    headState.resize(pp_.traj_dim_, 4);
    tailState.resize(pp_.traj_dim_, 4);
    headState << start_pos, start_vel, start_acc, Eigen::VectorXd::Zero(pp_.traj_dim_);
    tailState << waypoints.back(), end_vel, end_acc, Eigen::VectorXd::Zero(pp_.traj_dim_);
    Eigen::MatrixXd innerPts;

    if (waypoints.size() > 1)
    {
      innerPts.resize(pp_.traj_dim_, waypoints.size() - 1);
      for (int i = 0; i < (int)waypoints.size() - 1; i++)
        innerPts.col(i) = waypoints[i];
    }
    else
    {
      if (innerPts.size() != 0)
      {
        ROS_ERROR("innerPts.size() != 0");
      }
    }
    globalMJO.reset(headState, tailState, waypoints.size());
    double des_vel = pp_.max_vel_ / 1.5;
    Eigen::VectorXd time_vec(waypoints.size());
    int try_num = 0;
    do
    {
      for (size_t i = 0; i < waypoints.size(); ++i)
      {
        time_vec(i) = (i == 0) ? (waypoints[0] - start_pos).head(pp_.mobile_base_dim_).norm() / des_vel
                               : (waypoints[i] - waypoints[i - 1]).head(pp_.mobile_base_dim_).norm() / des_vel;
        for(int j = 0; j < pp_.manipulator_dim_; ++j){
          double t_temp;
          if(i == 0){
            t_temp = fabs((waypoints[0] - start_pos)[pp_.mobile_base_dim_ + j]) / pp_.max_mani_vel_;
          }else{
            t_temp = fabs((waypoints[i] - waypoints[i - 1])[pp_.mobile_base_dim_ + j]) / pp_.max_mani_vel_;
          }
          time_vec(i) = max(time_vec(i), t_temp);
        }
      }
      globalMJO.generate(innerPts, time_vec);
      // cout << "try_num : " << try_num << endl;
      // cout << "max vel : " << globalMJO.getTraj(start_singul).getMaxVelRate() << endl;
      // cout << "time_vec : " << time_vec.transpose() << endl;
      des_vel /= 1.5;
      try_num++;
    } while (globalMJO.getTraj(start_singul).getMaxVelRate() > pp_.max_vel_ && try_num <= 5);
    auto time_now = ros::Time::now();
    traj_container_.setGlobalTraj(globalMJO.getTraj(start_singul), time_now.toSec());

    return true;
  }
} // namespace remani_planner
