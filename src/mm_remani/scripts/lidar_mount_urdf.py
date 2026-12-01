"""Apply the configured optical pose to the simulated LiDAR model."""
import math

from tf.transformations import compose_matrix, euler_from_matrix, inverse_matrix


def apply_lidar_mount(robot, lidar_offset, mount_rpy_deg):
    """Set the fixed mount so the optical link has the requested pose in base_link."""
    if not all(math.isfinite(x) for x in (*lidar_offset, *mount_rpy_deg)):
        raise ValueError('LiDAR mounting coordinates and angles must be finite')
    # Keep the display mesh and its optical link together as the mounting changes.
    scan = robot.find("./joint[@name='velodyne_base_scan_joint']/origin")
    mount_to_scan = compose_matrix(translate=[float(v) for v in scan.get('xyz').split()],
                                   angles=[float(v) for v in scan.get('rpy').split()])
    base_to_lidar = compose_matrix(translate=lidar_offset, angles=[math.radians(v) for v in mount_rpy_deg])
    base_to_mount = base_to_lidar @ inverse_matrix(mount_to_scan)
    mount = robot.find("./joint[@name='velodyne_base_mount_joint']/origin")
    mount.set('xyz', ' '.join(format(v, '.16g') for v in base_to_mount[:3, 3]))
    mount.set('rpy', ' '.join(format(v, '.16g') for v in euler_from_matrix(base_to_mount)))


if __name__ == '__main__':
    import argparse
    import xml.etree.ElementTree as ET

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf')
    parser.add_argument('--xyz', type=float, nargs=3, required=True)
    parser.add_argument('--rpy-deg', type=float, nargs=3, required=True)
    args = parser.parse_args()
    robot = ET.parse(args.urdf).getroot()
    apply_lidar_mount(robot, args.xyz, args.rpy_deg)
    print(ET.tostring(robot, encoding='unicode'))
