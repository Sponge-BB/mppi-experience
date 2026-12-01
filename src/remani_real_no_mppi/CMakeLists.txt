cmake_minimum_required(VERSION 3.0.2)
project(remani_real_no_mppi)
find_package(catkin REQUIRED)
catkin_package()
install(PROGRAMS scripts/native_execution.py scripts/obstacle_display.py
        DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
