#!/usr/bin/python3
"""Render finalized planning bags once per selected scene and controller on a single private RViz master."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
SUITE=HERE.parent
SCENES=('crossing','headon','arm_moving','sequence')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('current','native'),action='append',default=[])
    parser.add_argument('--job',nargs=3,action='append',default=[],metavar=('OUTPUT_STEM','LABEL','TRIAL'))
    parser.add_argument('--wait-seconds',type=int,default=0)
    opts=parser.parse_args();jobs=[]
    for cohort in opts.cohort:
        base=SUITE/('baseline/current-native' if cohort=='native' else 'rviz_runs/current')
        title='原生 REMANI · 无 MPPI' if cohort=='native' else '当前 MPPI'
        jobs.extend((cohort+'_'+scene,title,base/scene) for scene in SCENES)
    jobs.extend((s,label,Path(p).resolve()) for s,label,p in opts.job)
    if not jobs:parser.error('specify at least one cohort or job')
    out=HERE/'rviz';deadline=time.monotonic()+opts.wait_seconds
    while jobs:
        pending=[]
        for stem,label,trial in jobs:
            dest=out/(stem+'.gif');meta=dest.with_suffix('.json')
            if dest.exists() and meta.exists():
                reviewed=json.loads(meta.read_text())
                result=json.loads((trial/'result.json').read_text()) if (trial/'result.json').is_file() else {}
                endpoint_ok=not result.get('goal_reached') or reviewed.get('frames',[{}])[-1].get('terminal_phase')=='已到达'
                if (reviewed.get('trial')==str(trial.resolve()) and not reviewed.get('preview') and
                    str(reviewed.get('active_source','')).startswith('controller_progress') and reviewed.get('raw_marker_topics_displayed') and
                    reviewed.get('timeline_focus') and endpoint_ok):
                    continue
            check=trial/'planning_bag_metadata.json'
            if not ((trial/'result.json').is_file() and check.is_file() and json.loads(check.read_text()).get('presentation_ready')):
                pending.append((stem,label,trial))
                continue
            print('Rendering',stem,trial,flush=True)
            subprocess.run([sys.executable,'-B',str(HERE/'render_plans.py'),'--trial',str(trial),'--out',str(dest),'--label',label],check=True)
        jobs=pending
        if not pending or time.monotonic()>=deadline:break
        time.sleep(min(15.,max(0.,deadline-time.monotonic())))
    print('Waiting for complete planning recordings:',[stem for stem,_,_ in jobs],flush=True)


if __name__=='__main__':main()
