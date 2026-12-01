"""Run the incident or standby map replay after `source devel/setup.bash`."""
import argparse
from pathlib import Path
import os
import signal
import socket
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]


def run(case):
    with tempfile.TemporaryDirectory(prefix='remani_map_replay_') as work:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, ROS_MASTER_URI=f'http://127.0.0.1:{port}',
                   ROS_IP='127.0.0.1', ROS_HOME=work, PYTHONDONTWRITEBYTECODE='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        env.pop('ROS_HOSTNAME', None)
        adapter = str(Path(work)/'native_map.so')
        subprocess.run([
            'g++', '-shared', '-fPIC', '-O1', '-std=c++14',
            '-Isrc/mm_remani_planner/plan_env/include', '-I/opt/ros/noetic/include',
            '-I/usr/include/eigen3', '-I/usr/include/pcl-1.10', '-I/usr/include/opencv4',
            'diagnostics/real-front-self-20261125/ray_replay/native_map.cpp',
            '-Ldevel/lib', '-lplan_env', '-L/opt/ros/noetic/lib', '-lroscpp', '-lrostime',
            '-o', adapter], cwd=WORKSPACE, env=env, check=True)
        with (Path(work)/'roscore.log').open('w') as log:
            master = subprocess.Popen(['roscore', '-p', str(port)], env=env, stdout=log,
                                      stderr=log, start_new_session=True)
            try:
                for _ in range(80):
                    if master.poll() is not None:
                        raise RuntimeError('Isolated ROS master exited during startup')
                    try:
                        with socket.create_connection(('127.0.0.1', port), .2):
                            break
                    except ConnectionRefusedError:
                        time.sleep(.1)
                else:
                    raise RuntimeError('Isolated ROS master did not start')
                subprocess.run(['/usr/bin/python3', '-B', str(HERE/f'replay_{case}.py'), adapter],
                               cwd=WORKSPACE, env=env, check=True)
            finally:
                if master.poll() is None:
                    os.killpg(master.pid, signal.SIGINT)
                master.wait(timeout=12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('incident', 'standby'))
    run(parser.parse_args().case)
