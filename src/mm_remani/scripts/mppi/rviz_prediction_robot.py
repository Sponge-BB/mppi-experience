"""Render a selected whole-body simulation state with the robot's URDF visuals."""
import math
import xml.etree.ElementTree as ET

import numpy as np
import rospy
from tf.transformations import quaternion_from_matrix
from visualization_msgs.msg import Marker

from active_arm_model import _origin


class PredictionRobot:
    def __init__(self, model, base_z):
        self.model = model
        self.base_z = float(base_z)
        self.meshes = []
        robot = ET.parse(model.urdf_path).getroot()
        for link in robot.findall('link'):
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    # The only non-mesh visuals in mm.urdf are invisible camera cylinders.
                    continue
                scale = tuple(map(float, mesh.get('scale', '1 1 1').split()))
                self.meshes.append((link.attrib['name'], _origin(visual.find('origin')),
                                    mesh.attrib['filename'], scale))

    def markers(self, state, stamp):
        """Place the original meshes at the predicted base and six joint angles."""
        x, y, yaw = state[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        world_base = np.array([[c, -s, 0., x], [s, c, 0., y],
                               [0., 0., 1., self.base_z], [0., 0., 0., 1.]])
        base_links = self.model.urdf_link_transforms(state[5:11])
        result = []
        for i, (link, link_visual, uri, scale) in enumerate(self.meshes):
            world_visual = world_base @ base_links[link] @ link_visual
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = 'world', stamp
            marker.ns, marker.id = 'mppi_predicted_robot', i
            marker.type, marker.action = Marker.MESH_RESOURCE, Marker.ADD
            marker.mesh_resource, marker.mesh_use_embedded_materials = uri, False
            marker.scale.x, marker.scale.y, marker.scale.z = scale
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = .83, .02, .55, .85
            marker.lifetime = rospy.Duration(.75)
            pos, rot = marker.pose.position, marker.pose.orientation
            pos.x, pos.y, pos.z = map(float, world_visual[:3, 3])
            rot.x, rot.y, rot.z, rot.w = map(float, quaternion_from_matrix(world_visual))
            result.append(marker)
        return result
