"""Run each package test in its own process, including the standalone assertion scripts."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
ws = out.parents[1]
env = os.environ.copy()
env.update(ROS_MASTER_URI='http://127.0.0.1:12491',ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',
           ROS_HOME='/tmp/remani29-regression-ros', PYTHONDONTWRITEBYTECODE='1',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
env['MPPI_STANDBY_RECORDED_RUN'] = str(ws / 'experiments/online_remani_validation/results'
                                      / 'main_standby_20261106/final_current_profile/mppi_arm_s11')
results = {}
for case in sorted((ws/'src/mm_remani/test').glob('test_*.py')):
    proc = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(case.parent), '-p',case.name],env=env,cwd=ws,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=100)
    count = re.search(r'Ran (\d+) tests? in ',proc.stdout)
    if count and count[1]=='0' and proc.returncode==0:
        proc=subprocess.run([sys.executable,'-B',str(case)],env=env,cwd=ws,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=100)
        count=None
    skipped = re.search(r'skipped=(\d+)',proc.stdout)
    results[case.name] = dict(exit=proc.returncode, tests=int(count[1]) if count else None,
                              skipped=int(skipped[1]) if skipped else 0)
    if proc.returncode:
        results[case.name]['output'] = proc.stdout[-6500:]
(out/'regression.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
print('Tests',sum(x['tests'] or 0 for x in results.values()),'skipped',sum(x['skipped'] for x in results.values()),
      'standalone',sum(x['tests'] is None for x in results.values()),'failed cases',[k for k,v in results.items() if v['exit']])
sys.exit(int(any(v['exit'] for v in results.values())))
