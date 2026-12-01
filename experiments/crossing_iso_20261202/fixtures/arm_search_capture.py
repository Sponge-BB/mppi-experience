"""Simulation-only, read-only tap for the actual arm joint rollouts sent to the visualizer."""
from pathlib import Path
import os
import runpy
import shlex
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve()
WORKSPACE = HERE.parents[2].parent
TOPIC = '/report/mppi_arm_search'


def equip_arm(folder):
    trial = Path(folder) / 'trial.launch'
    tree = ET.parse(trial)
    nodes = tree.getroot().findall('node')
    node = next(n for n in nodes if n.get('name') == 'whole_body_mppi')
    prefix = shlex.split(node.get('launch-prefix', ''))
    assert prefix[:2] == ['/usr/bin/python3', '-B'] and '--exec-mppi' in prefix
    node.set('launch-prefix', shlex.join(prefix[:2] + [str(HERE), '--checked-launch'] + prefix[2:]))
    bag = next(n for n in nodes if n.get('name') == 'planning_geometry_recorder')
    args = shlex.split(bag.get('args'))
    bag.set('args', shlex.join(args if TOPIC in args else args+[TOPIC]))
    tree.write(trial, encoding='unicode')


def checked_launch():
    # The original fixture still checks ROS remaps, the source tree and its hashes.
    script, *args = sys.argv[2:]
    original_exec = os.execv
    def instrument(python, argv):
        target = WORKSPACE/'src/mm_remani/scripts/whole_body_mppi.py'
        assert argv[:3] == ['/usr/bin/python3','-B',str(target)]
        original_exec(python, argv[:2]+[str(HERE),'--visualize']+argv[2:])
    os.execv = instrument
    sys.path.insert(0,str(Path(script).parent))
    sys.argv=[script,*args]
    runpy.run_path(script,run_name='__main__')


def visualize():
    import numpy as np
    import rospy
    from std_msgs.msg import Float64MultiArray
    script,*args=sys.argv[2:]
    assert Path(script).resolve()==WORKSPACE/'src/mm_remani/scripts/whole_body_mppi.py'
    sys.path.insert(0,str(Path(script).parent))
    sys.argv=[script,*args]
    import whole_body_mppi as node
    from active_arm_mppi import WholeBodyMPPI
    port = int(os.environ['ROS_MASTER_URI'].split(':')[-1].rstrip('/'))
    assert port==11466 and os.environ['ROS_MASTER_URI'].startswith('http://127.0.0.1:')
    rospy.init_node('whole_body_mppi')
    assert rospy.resolve_name('/cmd_vel')=='/sim/cmd_vel' and rospy.resolve_name('/joint_ctrl_single')=='/sim/joint_ctrl_single'
    pub=rospy.Publisher(TOPIC,Float64MultiArray,queue_size=1)
    captures={}
    original_record=WholeBodyMPPI.record_visual_rollouts
    def record(kernel,states,valid,reset=False):
        old=kernel.visual_rollouts
        original_record(kernel,states,valid,reset)
        new=kernel.visual_rollouts
        if new is old or new is None:
            return
        try:
            append=old is not None and (kernel.collect_search_batches or not reset)
            previous=captures.get(kernel) if append else None
            if append and (previous is None or previous[0] is not old):
                captures.pop(kernel,None)
                return
            skip=len(old[0]) if append else 0
            n=len(new[0])-skip; length=new[0].shape[1]
            q=states[:n,:64,5:11].copy()
            def padded(a):
                return np.pad(a,((0,0),(0,length-a.shape[1]),(0,0)),mode='edge') if a.shape[1]<length else a
            joined=np.concatenate((padded(previous[1]),padded(q))) if append else q
            captures[kernel]=(new,joined)
        except (ValueError,IndexError) as exc:
            captures.pop(kernel,None);rospy.logwarn_throttle(5.,'Arm candidate display missed a batch: %s',exc)
    WholeBodyMPPI.record_visual_rollouts=record
    original_publish=node.WholeBodyNode.publish_search
    def publish(instance,kernel,stamp):
        original_publish(instance,kernel,stamp)
        # Serialization is after the command decision. Never repeat collision scoring or publish controls.
        pair=captures.get(kernel)
        if kernel is None or pair is None or pair[0] is not kernel.visual_rollouts or pub.get_num_connections()==0:
            return
        try:
            (base,flags),q=pair
            states=np.concatenate((base,q),axis=-1); count,steps,_=states.shape
            wire=np.r_[[1.,stamp,kernel.dt,count,steps],flags.astype(float),states.ravel()]
            pub.publish(Float64MultiArray(data=wire.tolist()))
        except (TypeError,ValueError,rospy.ROSException) as exc:
            rospy.logwarn_throttle(5.,'Arm candidate display unavailable: %s',exc)
    node.WholeBodyNode.publish_search=publish
    node.WholeBodyNode().run()

if __name__=='__main__':
    if sys.argv[1]=='--checked-launch': checked_launch()
    elif sys.argv[1]=='--visualize': visualize()
