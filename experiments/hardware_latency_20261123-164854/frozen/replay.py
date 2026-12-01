"""Re-run the archived 24-pair frozen-state experiment, using an isolated file overlay.

From the workspace root, source devel/setup.bash and run
/usr/bin/python3 -sB experiments/hardware_latency_20261123-164854/frozen/replay.py /tmp/frozen-new.json
The comparison and raw rows are both written to the named output. Use --check for setup only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RATE = Path('rollback/20261119-165320-real-mppi-low-rate')
CAPTURE = Path('experiments/online_remani_validation/results/h3_live_stutter_20261118-204351')
LIBRARY = Path('devel/lib/libmppi_position_servo.so')
KERNEL = Path('src/mm_remani/scripts/mppi/active_arm_mppi.py')
LIBRARY_SOURCE = Path('src/mm_remani/src/mppi_position_servo.cpp')
RESULT = ROOT/RATE/'evidence/real_rate_pair_result.json'
DRIVER = ROOT/RATE/'evidence/real_rate_pair_replay.py'
CHECK_SCRIPT = Path('src/mm_remani/scripts/whole_body_mppi.py')
LAUNCH = Path('src/mm_remani/launch/exp0_real.launch')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_snapshot(stage, history):
    hashes = history['source_and_fixture_sha256']
    verified = {}
    for name, expected in hashes.items():
        relative = Path(name)
        source = ROOT/RATE/'files'/relative if relative in (KERNEL, CHECK_SCRIPT, LAUNCH) else ROOT/relative
        actual = digest(source)
        if relative not in (KERNEL, LIBRARY):
            assert actual == expected, name
        link = stage/relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source)
        verified[name] = dict(file=str(source.relative_to(ROOT)), historical=expected, actual=actual)
    old_native = json.loads((ROOT/'experiments/online_remani_validation/results/navigation_stutter_20261110/legacy_advance/install_manifest.json').read_text())
    assert old_native['after_sha256'] == hashes[str(LIBRARY)]
    assert old_native['source_sha256'] == digest(ROOT/LIBRARY_SOURCE)
    native_records = ROOT/'rollback/20261123-134806-migrate-x86/evidence/workspace-runtime-delta.jsonl'
    native = next(json.loads(r) for r in native_records.read_text().splitlines()
                  if json.loads(r)['path'] == str(LIBRARY))
    assert native['after']['sha256'] == digest(ROOT/LIBRARY)
    assert native['before']['sha256'] == old_native['after_sha256']
    verified[str(LIBRARY_SOURCE)] = dict(historical=old_native['source_sha256'], actual=digest(ROOT/LIBRARY_SOURCE))
    # Only the absolute path keys used to look up two existing hashes need relocating.
    name = CAPTURE/'replay_near_geometry.json'
    probe = json.loads((ROOT/name).read_text())
    probe['source_hashes'] = {str(stage/Path(p).relative_to('/home/l/remani_ws')): v
                              for p, v in probe['source_hashes'].items()}
    (stage/name).write_text(json.dumps(probe))
    return verified


def check_fields(previous, current, path=''):
    if isinstance(previous, dict):
        assert previous.keys() == current.keys(), path
        for k in previous:
            if k not in ('plan_ms', 'selection_and_first_check_ms', 'measured_total_ms',
                         'plan_within_budget', 'pair_within_budget'):
                check_fields(previous[k], current[k], path+'/'+k)
    elif isinstance(previous, list):
        assert len(previous) == len(current), path
        for i, (a, b) in enumerate(zip(previous, current)):
            check_fields(a, b, path+'/'+str(i))
    elif isinstance(previous, float):
        assert np.isclose(previous, current, rtol=1e-9, atol=1e-12), path
    else:
        assert previous == current, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check and (args.output is None or args.output.exists()):
        parser.error('specify a new output path')
    assert digest(DRIVER) == '64b98e685d4a25ea4ce8f9bcf37e1242727036310894d2d1643e693203f9e19a'
    assert digest(RESULT) == '013c130194f7976aef787add98a2ccb8fe51683d442a640636db531038bf3109'
    history = json.loads(RESULT.read_text())
    spec = importlib.util.spec_from_file_location('archived_pair', DRIVER)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    with tempfile.TemporaryDirectory(prefix='frozen-mppi-') as directory:
        stage = Path(directory)
        verified = archived_snapshot(stage, history)
        cfg = replay.resolved(stage/LAUNCH)
        assert cfg['whole_body_mppi'] == history['profiles']['new']
        assert json.loads((stage/CAPTURE/'live_parameters.json').read_text())['/whole_body_mppi'] == history['profiles']['old']
        if args.check:
            print('Inputs, both profiles and native sources verified. 10 Hz group planner SHA matches. '
                  'The 6 2/3 Hz group uses the later release SHA.')
            return
        raw = stage/'raw.json'
        sys.argv = [str(DRIVER), '--root', str(stage), '--output', str(raw), '--pairs', '24']
        replay.main()
        report = json.loads(raw.read_text())
        assert str(ROOT/LIBRARY) in Path('/proc/self/maps').read_text()
        assert report['profiles'] == history['profiles']
        comparison = {}
        for group in ('old', 'new'):
            strictly_matched = (group == 'old' or
                                verified[str(KERNEL)]['historical'] == verified[str(KERNEL)]['actual'])
            try:
                check_fields(history['untimed_geometry_probes'][group], report['untimed_geometry_probes'][group])
                check_fields(history['timed'][group], report['timed'][group])
                geometry_match = True
            except AssertionError:
                if strictly_matched:
                    raise
                geometry_match = False
            comparison[group] = dict(source_and_profile_match=strictly_matched,
                                     non_timing_probe_and_rows_match=geometry_match,
                                     historical=history['summary'][group], target=report['summary'][group])
        args.output.write_text(json.dumps(dict(comparison=comparison, verified_files=verified,
            driver_sha256=digest(DRIVER), historical_result_sha256=digest(RESULT),
            native_library_loaded=str(ROOT/LIBRARY), raw=report), ensure_ascii=False,
            indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
