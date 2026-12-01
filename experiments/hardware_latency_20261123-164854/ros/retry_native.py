"""Replay the no-motion trial; gate only the simulated goal on the planner reporting WAIT_TARGET."""
from pathlib import Path
import hashlib
import sys

workspace = Path(__file__).resolve().parents[3]
runner = workspace/'src/mm_remani/scripts/run_dynamic_rviz_sim.py'
source = runner.read_text()
anchor = '            receivers_ready = goal_pub.get_num_connections()'
assert source.count(anchor) == 1
guard = """            if args.group == 'native' and ready and not last.get('planner_wait_target'):
                planner_stdout_paths = [path for path in (out/'roslog').glob('*/remani_planner_node-*-stdout.log')
                           if path.parent.name != 'latest']
                last['planner_wait_target'] = any('from INIT to WAIT_TARGET' in path.read_text(errors='replace')
                                                  for path in planner_stdout_paths)
                ready = last['planner_wait_target']
"""
output = Path(__file__).resolve().parent/'retry/multi_crossing/native'
if len(sys.argv) == 2:
    output = Path(sys.argv[1]).resolve()
assert not output.exists()
sys.path.insert(0, str(runner.parent))
sys.argv = [str(runner), '--scene', 'multi_crossing', '--group', 'native',
            '--host-ip', '127.0.0.1', '--duration', '45', '--goal-x', '3.0',
            '--auto-start', '--sensor-model', 'ideal', '--out', str(output)]
print('Production runner SHA256:', hashlib.sha256(runner.read_bytes()).hexdigest(), flush=True)
exec(compile(source.replace(anchor, guard + anchor), str(runner), 'exec'),
     {'__name__': '__main__', '__file__': str(runner)})
