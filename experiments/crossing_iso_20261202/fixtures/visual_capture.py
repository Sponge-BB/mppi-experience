"""Attach the read-only, deployed MPPI visualization streams to a simulation trial."""
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml
TOPICS = ('/mppi/search_rollouts','/mppi/prediction_rollouts','/mppi/predicted_base','/planning/trajectory','/mm_controller_node/trajectory_progress','/mppi/status','/sim/odom','/sim/obstacle_marker','/sim/joint_states','/sim/urdf_joint_states','/planning/finish')

def equip(folder):
    p=Path(folder)/'trial.launch'; doc=ET.parse(p); root=doc.getroot()
    node=next(n for n in root.findall('node') if n.get('name')=='whole_body_mppi')
    for k,v,typ in [('export_candidate_search','true','bool'),('selected_prediction_each_cycle','true','bool'),('prediction_visualization_hz','5.0','double')]:
        row=node.find(f"param[@name='{k}']")
        if row is None: row=ET.SubElement(node,'param',name=k)
        row.set('value',v);row.set('type',typ)
    bag=next(n for n in root.findall('node') if n.get('name')=='planning_geometry_recorder')
    args=bag.get('args').split(); bag.set('args',' '.join(args+[t for t in TOPICS if t not in args])); doc.write(p,encoding='unicode')
    q=Path(folder)/'parameters.yaml'; params=yaml.safe_load(q.read_text()); params.update({'/whole_body_mppi/export_candidate_search':True,'/whole_body_mppi/selected_prediction_each_cycle':True,'/whole_body_mppi/prediction_visualization_hz':5.});q.write_text(yaml.safe_dump(params))
