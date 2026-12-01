"""Numerical MID360 crossing, pause, and reversal on the existing loopback-only vehicle fixture."""
import json
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'outputs/standing_obstacle_repair_20261126'))
import run_trial as fixture


class ReversingPerson(fixture.SingleCrossing):
    def actor_at(self, now, arena=None):
        box = super().actor_at(now, arena)
        if box is None:
            return None
        elapsed = now - self.appearance_time
        arrival = 1.75 / .42
        retreat = max(0., elapsed - arrival - 4.)
        y = min(0., -1.75 + .42 * elapsed) - min(2., .42 * retreat)
        vy = .42 if elapsed < arrival else (-.42 if 0. < retreat < 2. / .42 else 0.)
        box['center'][1] = y
        box['velocity'][1] = vy
        return box

    def activate(self, model, state, now):
        placed = super().activate(model, state, now)
        if placed:
            self.placement.pop('stops_forever_at_y_m', None)
            self.placement.update(description='Cross up to the centerline, stop 4 s, then reverse 2 m.',
                                  hold_at_center_s=4., reverse_speed_m_s=-.42)
        return placed


def prepare(options, *args):
    out = fixture.prepare(options, *args)
    launch = ET.parse(out/'trial.launch')
    simulator = next(node for node in launch.getroot().findall('node')
                     if node.get('name') == 'dynamic_rviz_simulator')
    simulator.set('launch-prefix', shlex.join(['/usr/bin/python3','-B',str(HERE),'--plant',options.scene]))
    launch.write(out/'trial.launch', encoding='unicode')
    info = json.loads((out/'experiment.json').read_text())
    info['comparison_runner'][str(HERE)] = fixture.trials.sha(HERE)
    fixture.trials.save(out/'experiment.json', info)
    return out


if __name__ == '__main__':
    fixture.CASES['reversal'] = ReversingPerson
    fixture.trials.SCENES['reversal'] = ('cross_stop_reverse', ReversingPerson, 45.)
    if sys.argv[1:2] == ['--plant']:
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = fixture.CASES[sys.argv[2]]
        del sys.argv[1:4]
        fixture.trials.vehicle.plant()
    else:
        fixture.trials.planning_record.TOPICS.append('/planning/finish')
        fixture.trials.prepare_for = prepare
        fixture.trials.main()
