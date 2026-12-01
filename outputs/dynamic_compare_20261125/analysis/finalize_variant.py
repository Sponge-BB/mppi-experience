#!/usr/bin/env python3
"""Complete and verify one formal uniform-candidate report from independently captured RViz movies."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
SCENES={'crossing':'行人横穿','headon':'行人迎面','arm_moving':'高位移动障碍','sequence':'先迎面再横穿'}


def run(script,*args):
    subprocess.run([sys.executable,'-B',str(HERE/script),*map(str,args)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant',choices=('v4','v5'));p.add_argument('--wait-seconds',type=int,default=0)
    opt=p.parse_args();tag=opt.variant;label='统一候选 '+tag
    os.nice(18)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/remani_dynamic_compare_mpl')
    out=HERE/'rviz';deadline=time.monotonic()+opt.wait_seconds
    pending_metrics=set(SCENES);pending_movies=set(SCENES);table=False
    while True:
        for scene,name in SCENES.items():
            trial=HERE.parent/'rviz_runs'/tag/scene
            if scene in pending_metrics:
                manifest=trial/'planning_bag_metadata.json'
                if manifest.is_file() and (trial/'result.json').is_file() and json.loads(manifest.read_text()).get('presentation_ready'):
                    stem='comparison_'+tag+'_'+scene
                    done=all((HERE/(stem+ext)).is_file() for ext in ('.json','_paths.png','_motion.png'))
                    if not done:
                        run('compare_trials.py','--name',stem,
                            '原生 REMANI='+str(HERE.parent/'baseline/current-native'/scene),
                            '当前 MPPI='+str(HERE.parent/'rviz_runs/current'/scene),label+'='+str(trial))
                    pending_metrics.remove(scene)
            if scene in pending_movies:
                stems=[c+'_'+scene for c in ('native','current','candidate_'+tag)]
                movies=[out/(s+'.gif') for s in stems]
                if not all(m.is_file() and m.with_suffix('.json').is_file() for m in movies):continue
                candidate_meta=json.loads(movies[-1].with_suffix('.json').read_text())
                if candidate_meta.get('trial')!=str(trial) or candidate_meta.get('preview'):continue
                comp=out/('comparison_'+tag+'_'+scene+'.gif')
                newer=not comp.is_file() or any(m.stat().st_mtime_ns>comp.stat().st_mtime_ns for m in movies)
                if newer or not comp.with_suffix('.json').is_file():
                    run('compose_rviz.py','--out',comp,'--scene',name,
                        *(n+'='+str(m) for n,m in zip(('原生 REMANI','当前 MPPI',label),movies)))
                pending_movies.remove(scene)
        if not pending_metrics and not table:
            run('overview.py','--name','comparison_'+tag+'_overview','--verify-unified-label',label,
                *(name+'='+str(HERE/('comparison_'+tag+'_'+scene+'.json')) for scene,name in SCENES.items()))
            table=True
        if not pending_movies and table:break
        if time.monotonic()>=deadline:
            print('Awaiting verified trial data',sorted(pending_metrics),'or RViz movies',sorted(pending_movies),flush=True)
            return 1
        time.sleep(min(10.,max(0.,deadline-time.monotonic())))
    run('verify_rviz.py')
    evidence=json.loads((out/('verification_'+tag+'.json')).read_text())
    if not evidence['all_checks_passed']:raise ValueError('Presentation verification failed for '+tag)
    print(tag,'verified:',evidence['independent_movies'],'individual movies,',evidence['synchronized_movies'],'comparison movies')
    return 0


if __name__=='__main__':sys.exit(main())
