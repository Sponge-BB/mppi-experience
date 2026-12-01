#include <path_searching/kino_astar.h>
#include <plan_env/grid_map.h>
#include <cmath>
#include <iostream>

int main(int argc, char **argv) {
  ros::init(argc, argv, "turn_start_probe", ros::init_options::AnonymousName);
  ros::NodeHandle nh("/remani_planner_node");
  auto map = std::make_shared<GridMap>();
  map->initMap(nh);
  auto config = std::make_shared<remani_planner::MMConfig>();
  config->setParam(nh, map);
  remani_planner::KinoAstar search;
  search.setParam(nh, map, config);
  const double yaw = -3.0 * M_PI / 180;
  Eigen::VectorXd start(8), goal(8), velocity(8), goal_velocity(8);
  start << 2.64, 0.01, 0, 0.521, -1.049, 0, 0.947, 0;
  goal = start; goal.head<2>() << 3.20, 0.;
  goal_velocity.setZero(); goal_velocity(0) = 0.04;
  for (int scenario = 0; scenario < 4; ++scenario) {
    const int initial_gear = scenario == 3 ? -1 : scenario - 1;
    if (scenario == 3) {
      goal.head<2>() = start.head<2>() - 1.20 * Eigen::Vector2d(cos(yaw), sin(yaw));
    }
    velocity.setZero();
    velocity.head<2>() = initial_gear * 0.0632 * Eigen::Vector2d(cos(yaw),sin(yaw));
    std::vector<std::vector<Eigen::VectorXd>> paths;
    std::vector<std::vector<double>> yaws;
    std::vector<int> gears;
    std::vector<Eigen::VectorXd> times;
    // Select the same whole-body fallback branch that the recorded short
    // continuation used after its base search had no timed segment. The
    // fourth case exercises an ordinary reverse route toward a rear goal.
    int result = search.KinoAstarSearchAndGetSimplePath(start, velocity, yaw,
        initial_gear, false, goal, goal_velocity, 0., false, Eigen::Vector2d::Zero(),
        scenario == 3 ? 0 : 100, paths, yaws, gears, times);
    std::cout << "PROBE start_gear=" << initial_gear << " status=" << result
              << " path_segments=" << paths.size() << " first_gear=" << (gears.empty() ? 0 : gears.front()) << std::endl;
  }
}
