"""Measure simulated navigation startup from archived and new trials, in the ROS clock domain."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
ARCHIVE = WORKSPACE / 'experiments/rviz_dynamic_sim/results/moving_arm_multi_20261119'


def measure(trial):
    events = [json.loads(line) for line in (trial/'control_events.jsonl').read_text().splitlines()]
    goal, = [e['ros_time'] for e in events if e['kind'] == 'auto_goal']
    first_reference = next((e['ros_time'] for e in events if e['kind'] == 'execution_reference'
                            and e['data']['action'] == 1 and e['ros_time'] >= goal), None)
    result = json.loads((trial/'result.json').read_text())
    # The plant publishes ROS time = 1000 + t. Its CSV uses t minus trial start.
    start = 1000. + result['start_time_s']
    with (trial/'state.csv').open() as stream:
        samples = [(start + float(row['t']), float(row['v'])) for row in csv.DictReader(stream)]
    before = [v for t, v in samples if t < goal]
    assert before and max(map(abs, before)) < .01
    first_motion = next((t for t, v in samples if t >= goal and abs(v) >= .01), None)
    return tuple(round(1000*(t-goal)) if t is not None else None for t in (first_reference, first_motion))


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow(['scene', 'group', 'old_goal_to_first_reference_ms', 'new_goal_to_first_reference_ms',
                     'old_goal_to_speed_threshold_ms', 'new_goal_to_speed_threshold_ms'])
    for scene in ('arm_head_on', 'multi_crossing'):
        for group in ('native', 'mppi_arm', 'mppi_frozen'):
            old = measure(ARCHIVE/scene/group)
            new = measure(HERE/'trials'/scene/group)
            writer.writerow([scene, group, old[0], new[0], old[1], new[1]])


if __name__ == '__main__':
    main()
