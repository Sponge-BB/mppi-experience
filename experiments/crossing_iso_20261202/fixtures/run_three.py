"""Fresh isolated trials using the deployed planner and MPPI, including search wire."""
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET
import yaml

here = Path(__file__).resolve()
work = here.parent
ws = here.parents[3]
sys.path.insert(0,str(work))
import run_scene as trial
from dynamic_rviz_scene import SceneTimeline
from scene import CrossingCart
from visual_capture import equip, TOPICS


class StaticBlock(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene = scene

    def activate(self, model, state, now):
        if self.appearance_time is not None or self.motion_anchor is None or now-self.motion_anchor < 1.5:
            return False
        self.appearance_time = float(now)
        self.center = [float(state[0])+1.42, -.10, .40]
        self.placement = dict(appearance_base_pose=state[:3].tolist(), center=self.center,
                              geometry_m=[.44,.50,.80], description='Stationary box on floor from appearance through finish.')
        return True

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        return dict(id=1, shape='aabb', center=self.center, size=self.placement['geometry_m'], velocity=[0.,0.,0.])


scenes = {'arm': ('arm_box',SceneTimeline), 'static': ('sudden_static_box',StaticBlock),
          'crossing': ('moving_transverse_cart',CrossingCart)}
trial.SCENES.update({name:(label,scene,60) for name,(label,scene) in scenes.items()})
previous = trial.prepare_for

def prepare(options, *args):
    name=options.scene
    for topic in list(TOPICS) + ['/sim/cmd_vel','/sim/joint_ctrl_single'] + (['/report/mppi_arm_search'] if name=='arm' else []):
        if topic not in trial.planning_record.TOPICS:
            trial.planning_record.TOPICS.append(topic)
    out = previous(options, *args)
    fields=yaml.safe_load((out/'parameters.yaml').read_text())
    planner=yaml.safe_load((out/'planner_params.yaml').read_text())
    key='/remani_planner_node/mppi/use_detour_prefix'
    fields[key]=planner[key]=True
    fields['/dynamic_rviz_simulator/scene']=scenes[name][0]
    if name=='crossing':
        fields['/dynamic_rviz_simulator/cart']=dict(onset='moving', delay=.8, offset_x=1.55, start_y=-1.38,
                  entry_speed=.28,cruise_speed=.28,entry_time=3.,ramp_time=.70,width_x=.40,length_y=.70,height=.58,direction=1)
    (out/'parameters.yaml').write_text(yaml.safe_dump(fields))
    (out/'planner_params.yaml').write_text(yaml.safe_dump(planner))
    path=out/'trial.launch'
    doc=ET.parse(path)
    sim=next(n for n in doc.getroot().findall('node') if n.get('name')=='dynamic_rviz_simulator')
    sim.set('launch-prefix', shlex.join(['/usr/bin/python3','-B',str(here),'--plant',name]))
    doc.write(path,encoding='unicode')
    equip(out)
    if name == 'arm':
        from arm_search_capture import equip_arm
        equip_arm(out)
    return out

if __name__=='__main__':
    if sys.argv[1:2]==['--plant']:
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = scenes[sys.argv[2]][1]
        del sys.argv[1:4]
        trial.vehicle.plant()
    else:
        trial.prepare_for=prepare
        trial.main()
