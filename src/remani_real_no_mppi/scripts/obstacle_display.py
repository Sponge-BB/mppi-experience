#!/usr/bin/python3
"""Draw measured obstacle boxes and their shared motion on the existing hai display."""
from pathlib import Path
import sys

import rospkg
import rospy
from visualization_msgs.msg import MarkerArray

sys.path.insert(0, str(Path(rospkg.RosPack().get_path('mm_remani')) / 'scripts'))
from dynamic_track_visualization import TrackedObstacleDisplay


if __name__ == '__main__':
    rospy.init_node('native_obstacle_display')
    markers = rospy.Publisher('/remani_planner_node/global_traj_array', MarkerArray, queue_size=4)
    display = TrackedObstacleDisplay(markers, rospy.get_param('/remani_planner_node/dynamic_point_flow'))
    rospy.spin()
