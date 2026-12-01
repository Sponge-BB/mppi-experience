#!/usr/bin/python3
"""Register one completed trial for read-only RViz playback."""
import argparse
import json
import os
from pathlib import Path

import yaml

from make_route_overlay import make

HERE = Path(__file__).resolve().parent


def register(scene, group, trial):
    trial = trial.resolve()
    meta = json.loads((trial/'planning_bag_metadata.json').read_text())
    info = json.loads((trial/'experiment.json').read_text())
    if not meta['presentation_ready'] or (trial/'planning.bag.active').exists():
        raise ValueError('Initial search or trajectory coverage is incomplete: '+str(trial))
    if info['comparison_scene'] != scene:
        raise ValueError('Incorrect scene assignment: '+str(trial))
    params = yaml.safe_load((trial/'parameters.yaml').read_text())
    if params['/robot_description'] != (HERE/'robot.urdf').read_text():
        raise ValueError('Robot model differs from the playback model')
    out = HERE/'records'/scene
    out.mkdir(exist_ok=True,parents=True)
    target = out/(group+'.bag')
    source = trial/'planning.bag'
    if target.is_symlink() and target.resolve() != source:
        raise ValueError('Playback label already points to another run: '+str(target))
    make(trial,out/(group+'_routes.bag'))
    if not target.is_symlink():
        target.symlink_to(os.path.relpath(source,out))
    print(scene,group,source)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('crossing','headon','arm_moving','sequence'))
    p.add_argument('group',choices=('native','current','candidate','v3','v4','v5'))
    p.add_argument('trial',type=Path)
    args=p.parse_args()
    register(args.scene,args.group,args.trial)
