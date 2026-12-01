"""Run the workspace's vehicle tests in separate interpreters to isolate ROS mocks."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

out = Path(__file__).resolve().parent
workspace = out.parents[1]
test_dir = workspace / 'src/mm_remani/test'
logs = out / 'release_tests'
logs.mkdir(exist_ok=True)
environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                   MPPI_STANDBY_RECORDED_RUN=str(workspace / 'experiments/online_remani_validation/results'
                                                 / 'main_standby_20261106/final_current_profile/mppi_arm_s11'))
results = {}
script_success = {'test_piper_feedback_command.py': '61 groups passed',
                  'test_piper_feedback_path.py': 'Feedback path checks passed'}
for test in sorted(test_dir.glob('test_*.py')):
    command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(test_dir), '-p', test.name]
    run = subprocess.run(command, env=environment, cwd=workspace, capture_output=True, text=True)
    log = run.stdout + run.stderr
    (logs / (test.stem + '.log')).write_text(log)
    count = re.search(r'Ran (\d+) test', log)
    skipped = re.search(r'skipped=(\d+)', log)
    results[test.name] = dict(tests=int(count.group(1)) if count else 0,
                              skipped=int(skipped.group(1)) if skipped else 0, exit=run.returncode,
                              standalone_checks_passed=test.name in script_success and script_success[test.name] in log)
(logs / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
failed = [name for name, r in results.items() if r['exit'] or not (r['tests'] or r['standalone_checks_passed'])]
print(sum(r['tests'] for r in results.values()), 'tests,',
      sum(r['skipped'] for r in results.values()), 'skipped, failing files', failed, flush=True)
sys.exit(bool(failed))
