"""Reproduce the 2026-11-18 four-case timing at its archived code revision.

Run /usr/bin/python3 -sB replay.py /tmp/box-replay.json or use --check.
Only the historical parameter-file and source-machine map paths are relocated.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
OLD = Path('/home/l/remani_ws')
CASE = Path('experiments/online_remani_validation/results/occupancy_h3_20261118-200524')
ARCHIVE = ROOT/'rollback/20261118-203950-h3-startup-handoff/before'
LIB = Path('devel/lib/libmppi_position_servo.so')
FIX = ROOT/'experiments/online_remani_validation/results/navigation_stutter_20261110/legacy_advance'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_same(before, after):
    if isinstance(before, dict):
        for k, v in before.items():
            if k not in ('plan_ms', 'plan_over_95ms', 'first_step_check_ms', 'plan_plus_check_ms'):
                check_same(v, after[k])
    elif isinstance(before, list):
        assert len(before) == len(after)
        for a, b in zip(before, after):
            check_same(a, b)
    elif isinstance(before, float):
        assert math.isclose(before, after, rel_tol=1e-9, abs_tol=1e-12)
    else:
        assert before == after, (before, after)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('output', type=Path, nargs='?')
    args.add_argument('--check', action='store_true')
    opts = args.parse_args()
    if not opts.check and (opts.output is None or opts.output.exists()):
        args.error('use a new output path')
    origin = ROOT/CASE
    assert sha(origin/'benchmark.py') == '401b49a1ea6a2eb11c7b2172035d57e118d6fb0c3f63ec15fa6519f5d26fe908'
    assert sha(origin/'benchmark.json') == 'fb68edfe7b4e6a954fde864fd1332b1f981184883324279b0750b51577e0bdd4'
    baseline = json.loads((origin/'benchmark.json').read_text())
    native = json.loads((FIX/'install_manifest.json').read_text())
    assert sha(ROOT/'src/mm_remani/src/mppi_position_servo.cpp') == native['source_sha256']
    assert sha(FIX/LIB.name) == native['after_sha256'] == baseline['source_sha256'][str(OLD/LIB)]
    with tempfile.TemporaryDirectory(prefix='h3-box-') as folder:
        stage = Path(folder)
        def use(relative, source, expected, copy=False):
            assert sha(source) == expected, relative
            dest = stage/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copyfile(source, dest)
            else:
                dest.symlink_to(source)
        for name, expected in baseline['source_sha256'].items():
            rel = Path(name).relative_to(OLD)
            if rel != LIB:
                use(rel, ARCHIVE/rel, expected, copy=True)
        use(LIB, ROOT/LIB, 'a18352979fb5cd9eb0e5a44182fea586013a934dc705e55c0bc1ab51e7d45955')
        for field, digest_key in [('input_record','input_record_sha256'),
                                  ('map_full_path','map_full_sha256'), ('map_packet_path','map_packet_sha256')]:
            rel = Path(baseline[field]).relative_to(OLD)
            use(rel, ROOT/rel, baseline[digest_key])
        use(CASE/'resolved_real_parameters.yaml', origin/'resolved_real_parameters.yaml', baseline['parameters_sha256'])
        for rel, expected in [('src/my_description/robot/mm.urdf','a60563d176db315181fd2aa11d5e61a9aa3f4722ff5d96d75bdfdf3325941069'),
                              ('src/mm_remani/config/mppi_shoulder_wrist_proxy.json','78e555a843adab034ed808d93577f6fca31b7f87fef008cb43b1c9dd17448e84')]:
            use(rel, ROOT/rel, expected)
        driver = (origin/'benchmark.py').read_text()
        for old, new in [("Path('/tmp/remani_occupancy_h3_params.yaml')", "CASE/'resolved_real_parameters.yaml'"),
                         ("Path(record['map_path'])", "ROOT/Path(record['map_path']).relative_to('/home/l/remani_ws')")]:
            assert driver.count(old) == 1
            driver = driver.replace(old, new)
        staged_driver = stage/CASE/'benchmark.py'
        staged_driver.write_text(driver)
        if opts.check:
            print('Verified archived planner, geometry, first step, parameters, robot data, state, full and delta map, native source and migrated binary.')
            return
        subprocess.run(['/usr/bin/python3','-sB',str(staged_driver)], check=True)
        data = json.loads((stage/CASE/'benchmark.json').read_text())
        for field in ('derived_box','recorded_state','recorded_time','map_full_sha256','map_packet_sha256',
                      'input_record_sha256','parameters_sha256','historical_header','disabled_header','reference',
                      'base_limits','arm_velocity','arm_acceleration','map_shape','blas_threads'):
            check_same(baseline[field], data[field])
        for prev, now in zip(baseline['results'],data['results']):
            for field in ('scene','horizon','warmup','repeats'):
                check_same(prev[field], now[field])
        assert len(data['results']) == len(baseline['results']) == 4
        data['all_four_cases_non_timing_rows_match'] = True
        data['archived_source_and_driver_version'] = '20261118-201351-real-occupancy-h3'
        data['historical_result'] = str(CASE/'benchmark.json')
        data['original_driver_sha256'] = sha(origin/'benchmark.py')
        data['native_cpp_sha256'] = native['source_sha256']
        opts.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
