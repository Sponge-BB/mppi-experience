"""Mirror the production Piper position-lead parameter in the isolated vehicle fixture."""
import inspect
import os
from pathlib import Path
import runpy
import shlex
import sys
import xml.etree.ElementTree as ET
import yaml

here=Path(__file__).resolve()
ws=here.parents[3]
original_module=here.parent

def executable(script,args):
    sys.argv=[str(script),*args]
    sys.path.insert(0,str(script.parent))
    runpy.run_path(str(script),run_name='__main__')

def launch(script,args):
    production_lead=float(yaml.safe_load((ws/'src/mm_remani/config/mppi.yaml').read_text())['max_arm_position_lead'])
    assert 0. < production_lead <= .09
    write=ET.ElementTree.write
    def add_simulated_driver(tree,destination,*pos,**kw):
        if isinstance(destination,(str,os.PathLike)) and Path(destination).name=='trial.launch':
            for node in tree.getroot().findall('node'):
                if node.get('name')=='dynamic_rviz_simulator':
                    prior=shlex.split(node.get('launch-prefix',''))
                    if '--plant' in prior and str(here) not in prior:
                        assert prior[:2]==['/usr/bin/python3','-B']
                        node.set('launch-prefix',shlex.join(prior[:2]+[str(here),'--isolated-plant',str(production_lead)]+prior[2:]))
                    if node.find("param[@name='simulated_piper_position_lead_rad']") is None:
                        ET.SubElement(node,'param',name='simulated_piper_position_lead_rad',value=str(production_lead),type='double')
            if tree.getroot().find("param[@name='/whole_body_mppi/max_arm_position_lead']") is None:
                ET.SubElement(tree.getroot(),'param',name='/whole_body_mppi/max_arm_position_lead',value=str(production_lead),type='double')
        return write(tree,destination,*pos,**kw)
    ET.ElementTree.write=add_simulated_driver
    executable(script,args)

def plant(lead,script,args):
    assert os.environ.get('ROS_MASTER_URI') in ('http://127.0.0.1:11466','http://127.0.0.1:11466/')
    sys.path.insert(0,str(original_module)); import run_vehicle_pedestrian as vehicle
    source=inspect.getsource(vehicle.plant)
    start='            self.last_arm_source = 0.'
    gate='np.max(abs(self.last_measured_q-message.position)) > .03+1e-9'
    checkpoint='                if (self.stop_latched or self.last_measured_stamp <= 0. or'
    assert source.count(start)==source.count(gate)==source.count(checkpoint)==1
    source=source.replace(start,start+"\n            self.position_lead = float(rospy.get_param('~simulated_piper_position_lead_rad'))\n            assert self.position_lead == "+repr(lead))
    source=source.replace(checkpoint,"""                if len(message.position) == 6 and np.isfinite(message.position).all():
                    span = float(np.max(abs(self.last_measured_q-message.position)))
                    self.command_counts['driver_observed_peak_position_lead_rad'] = max(span, self.command_counts.get('driver_observed_peak_position_lead_rad',0.))
                    if span > self.position_lead+1e-9:
                        self.command_counts['driver_position_lead_refusals'] = self.command_counts.get('driver_position_lead_refusals',0)+1
"""+checkpoint)
    source=source.replace(gate,gate.replace('.03+1e-9','self.position_lead+1e-9'))
    exec(compile(source,str(here)+':numerical_piper', 'exec'),vehicle.__dict__)
    executable(script,args)

if __name__=='__main__':
    if sys.argv[1]=='--isolated-plant':
        plant(float(sys.argv[2]),Path(sys.argv[3]).resolve(),sys.argv[4:])
    else:
        launch(Path(sys.argv[1]).resolve(),sys.argv[2:])
