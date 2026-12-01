"""Physical scene fixtures for current-deployment RViz recordings. Nav/control nodes unchanged."""
import sys
import math
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET
import json
import yaml

ws=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_scene as suite
from dynamic_rviz_scene import SceneTimeline
from visual_capture import equip

class Traffic(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene=scene
        self.first_x=self.second_x=self.second_stamp=None
        self.second_y=.57
        self.second_v=(-.19,0.)

    def activate(self,model,state,now):
        if self.motion_anchor is None or now-self.motion_anchor<2.0: return False
        if self.appearance_time is None:
            self.appearance_time=float(now)
            self.first_x=float(state[0])+(1.60 if self.scene=='sequential_traffic' else 2.28)
            self.placement=dict(event='crossing' if self.scene=='sequential_traffic' else 'oncoming', base=state[:3].tolist(),actor_x=self.first_x)
            return True
        if (self.scene=='sequential_traffic' and self.second_stamp is None and state[0]>=3.03
                and abs(float(state[2])) < .61 and state[3] > .13 and now-self.appearance_time>9.2):
            self.second_stamp=float(now)
            # Freeze a straight oncoming lane at reveal. The pedestrian never follows the robot.
            head=float(state[2])
            dx,dy=math.cos(head), math.sin(head)
            self.second_x=float(state[0])+2.24*dx-.63*dy
            self.second_y=float(state[1])+2.24*dy+.63*dx
            self.second_v=(-.19*dx,-.19*dy)
            self.placement=dict(event='oncoming',base=state[:3].tolist(),actor_xy=[self.second_x,self.second_y],actor_vxy=list(self.second_v))
            return True
        return False

    def actor_at(self,now,arena=None):
        if self.appearance_time is None:return None
        t=max(0.,now-self.appearance_time)
        actors=[]
        if self.scene=='sequential_traffic':
            y=-1.55+.32*t
            if y<2.87:
                actors.append(dict(id=1,shape='aabb',center=[self.first_x,y,.43],size=[.48,.70,.86],velocity=[0.,.32,0.]))
            if self.second_stamp is None:return actors or None
            elapsed=now-self.second_stamp
            head_x=self.second_x+self.second_v[0]*elapsed
            head_y=self.second_y+self.second_v[1]*elapsed
        else:
            head_x=self.first_x-.19*t
            head_y=.57
        if head_x>-(arena[0] if arena is not None else 5.)+.18:
            actors.append(dict(id=2,shape='aabb',center=[head_x,head_y,.78],size=[.32,.32,1.56],velocity=[*self.second_v,0.]))
        return actors or None

suite.SCENES['oncoming']=('oncoming_pedestrian',Traffic,49)
suite.SCENES['combined']=('sequential_traffic',Traffic,90)
original=suite.prepare_for
def prepare(options,args,*args_rest):
    combined=options.scene=='combined'
    args.goal_x=6.18 if combined else 3.0
    half_x=7.22 if combined else 4.
    assert .2 <= args.goal_x < half_x-.7
    folder=original(options,args,*args_rest)
    for name in ('parameters.yaml','planner_params.yaml'):
        path=folder/name; d=yaml.safe_load(path.read_text())
        d['/remani_planner_node/mppi/use_detour_prefix']=True
        if name=='parameters.yaml':d['/dynamic_rviz_simulator/arena_half_extents']=[half_x,3.]
        path.write_text(yaml.safe_dump(d))
    p=folder/'trial.launch';doc=ET.parse(p);node=next(n for n in doc.getroot().findall('node') if n.get('name')=='dynamic_rviz_simulator')
    node.set('launch-prefix',shlex.join(['/usr/bin/python3','-B',str(Path(__file__).resolve()),'--plant',options.scene]))
    doc.write(p,encoding='unicode'); equip(folder)
    info=folder/'experiment.json';d=json.loads(info.read_text());d.update(goal_x=args.goal_x,arena_half_extents_m=[half_x,3.],scene_fixture=str(Path(__file__).resolve()),sequence=['crossing','oncoming'] if combined else ['oncoming']);info.write_text(json.dumps(d,indent=2))
    return folder

if __name__=='__main__':
    if sys.argv[1:2]==['--plant']:
        import dynamic_rviz_simulator as sim
        if sys.argv[2]=='combined':
            # Enlarge only the synthetic room. The real planner's 15 m x 10 m map is retained.
            import inspect, textwrap, standby_simulator
            base=standby_simulator.StandbySimulator
            src=textwrap.dedent(inspect.getsource(base.__init__))
            limit='np.any(self.arena > 4.)'
            assert src.count(limit)==1
            env=dict(vars(standby_simulator)); exec(src.replace(limit,'np.any(self.arena > [7.22, 4.])'),env)
            base.__init__=env['__init__']
        sim.SceneTimeline=Traffic
        del sys.argv[1:4];suite.vehicle.plant()
    else:
        suite.prepare_for=prepare
        suite.main()
