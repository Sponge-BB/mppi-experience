"""Exercise the actual real-test recorder on a private ROS master with a recorded encounter."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from xmlrpc.client import ServerProxy

import rosbag

out = Path(__file__).resolve().parent
ws = out.parents[1]
recorder = ws / 'experiments/online_remani_validation/real_test_recorder/record_real_test.sh'
master_uri = 'http://127.0.0.1:12489'
master = ServerProxy(master_uri)
with tempfile.TemporaryDirectory(prefix='real-recording-smoke-') as tmp:
    root = Path(tmp)
    env = dict(os.environ, ROS_MASTER_URI=master_uri, ROS_IP='127.0.0.1', ROS_HOSTNAME='127.0.0.1',
               ROS_HOME=str(root), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    processes = []

    def start(name, *argv):
        with (root / name).open('w') as logfile:
            proc = subprocess.Popen(argv, env=env, cwd=ws, stdout=logfile, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        processes.append(proc)
        return proc

    def wait_until(check, seconds=45):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError([(p.args, p.poll()) for p in processes])
            try:
                if check():
                    return
            except ConnectionError:
                pass
            time.sleep(.25)
        raise TimeoutError(check)

    try:
        start('master', 'roscore', '-p', '12489')
        wait_until(lambda: master.getPid('/recorder_test')[0] == 1)
        start('fixture', '/usr/bin/python3', '-B', str(out / 'rviz_fixture.py'))
        wait_until(lambda: master.hasParam('/recorder_test', '/mppi_prediction_visualizer/show_candidate_search')[2])
        start('renderer', 'rosrun', 'mm_remani', 'mppi_prediction_visualizer.py')
        recording = start('record', 'bash', str(recorder), str(root / 'bag'))
        wait_until(lambda: 'READY' in (root / 'fixture').read_text() and 'READY' in (root / 'record').read_text(), 80)
        time.sleep(3)
        os.killpg(recording.pid, signal.SIGINT)
        recording.wait(28)
        assert not list((root / 'bag').glob('*.bag.active'))
        counts = {}
        for bag_path in sorted((root / 'bag').glob('*.bag')):
            with rosbag.Bag(str(bag_path)) as bag:
                for topic, info in bag.get_type_and_topic_info().topics.items():
                    if topic in ('/mppi/search_rollouts', '/mppi/search_markers', '/mppi/prediction_markers', '/dynamic_points'):
                        counts[topic] = counts.get(topic, 0) + info.message_count
        assert len(counts) == 4 and min(counts.values()) >= 2, counts
        report = dict(scope='Private master, real recorder, one recorded encounter repeatedly presented, no actuator nodes.',
                      counts=counts, closed_bags=True)
        (out / 'recording_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(report)
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in reversed(processes):
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
