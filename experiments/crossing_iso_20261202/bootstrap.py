#!/usr/bin/env python3
"""Prepare an isolated numerical ROS experiment using an existing deployed parent."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[1]
UPSTREAM = 'fd8417d069d63856eb03e4d3ef175bf6efc8df09'
PARENT = '20261201-224722-arm-avoidance-speed'
SLOW = Path('src/mm_remani_planner/plan_manage')
FAST = Path('src/mm_remani/scripts')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def upstream_source(relative, sha, workspace):
    for root in (REPO, workspace):
        path = root / relative
        if path.is_file() and digest(path.read_bytes()) == sha:
            return path.read_text()
    blob = subprocess.run(['git', '-C', str(REPO), 'show', UPSTREAM + ':' + relative],
                          check=True, stdout=subprocess.PIPE).stdout
    if digest(blob) != sha:
        raise ValueError('Upstream fixture SHA256 mismatch: ' + relative)
    return blob.decode()


def prepare_fixture(filename, source):
    if filename in ('run_scene.py', 'crossing_original.py', 'headon_original.py'):
        source, nroot = re.subn(r"(?m)^(ROOT|root) = Path\('[^']+'\)$",
                                r'\1 = Path(__file__).resolve().parents[3]', source)
        source, nimport = re.subn(r'(?m)^sys.path.insert\(0, str\((?:ROOT|root)/.*overnight_20261123_2308.*$',
                                  'sys.path.insert(0, str(Path(__file__).resolve().parent))', source)
        assert nroot == nimport == 1, filename
    elif filename == 'run_vehicle_pedestrian.py':
        source = source.replace('ROOT = HERE.parents[3]', 'ROOT = HERE.parents[2]')
        source, nkeys = re.subn(r'(?m)^CAPTURE = ROOT / .+$',
                                "CAPTURE = HERE / 'vehicle_profile_keys.json'", source)
        source = source.replace("saved = json.loads(CAPTURE.read_text())['params']",
                                'profile_keys = json.loads(CAPTURE.read_text())')
        start = source.index('    changed_from_capture = {}')
        end = source.index('    if predict:', start)
        source = source[:start] + (
            "    for key in profile_keys:\n        params[key] = config.params[key].value\n"
        ) + source[end:]
        source = source.replace('captured_params=str(CAPTURE)', 'profile_key_manifest=str(CAPTURE)')
        source = source.replace('current_launch_differences_from_capture=changed_from_capture,','')
        assert nkeys == 1 and 'profile_keys = json.loads' in source
    return source


def copy_relative(workspace, target, relative):
    dst = target / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = workspace / relative
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    else:
        shutil.copy2(src, dst)


def apply_overlay(name, destination, allowed_path):
    if name == 'none':
        return None
    if not re.fullmatch(r'[a-zA-Z0-9_-]+\.patch', name):
        raise ValueError('Select a single file name from patches/ or use none')
    patch = SUITE / 'patches' / name
    data = patch.read_bytes()
    paths = re.findall(r'(?m)^(?:---|\+\+\+) ([^\t\n]+)', data.decode())
    if not paths:
        raise ValueError('Empty patch: ' + name)
    for entry in paths:
        if entry == '/dev/null':
            continue
        path = PurePosixPath(entry)
        if path.parts[0] not in ('a', 'b') or '..' in path.parts:
            raise ValueError('Invalid patch destination: ' + entry)
        if PurePosixPath(allowed_path) not in PurePosixPath(*path.parts[1:]).parents:
            raise ValueError('Patch outside experiment package: ' + entry)
    command = ['patch', '--batch', '--fuzz=0', '-p1', '--input', str(patch)]
    subprocess.run(command + ['--dry-run'], check=True, cwd=destination)
    subprocess.run(command, check=True, cwd=destination)
    return {'file': name, 'sha256': digest(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path, help='Matching ROS Noetic deployment')
    parser.add_argument('--name', default='crossing_portable_20261202', help='New subdirectory of workspace/outputs')
    parser.add_argument('--slow', default='none', help='File name in patches/, or none for parent')
    parser.add_argument('--fast', default='none', help='File name in patches/, or none for parent')
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', args.name):
        parser.error('--name must be a single experiment name')
    if not (workspace / 'devel/setup.bash').is_file():
        parser.error('Missing parent devel/setup.bash')
    expected = json.loads((SUITE / 'parent_runtime.json').read_text())
    for relative, wanted in expected.items():
        if digest((workspace / relative).read_bytes()) != wanted:
            parser.error('Parent SHA256 mismatch: ' + relative)
    outputs = workspace / 'outputs'
    outputs.mkdir(exist_ok=True)
    if outputs.is_symlink():
        parser.error('Refusing a symlinked outputs root')
    destination = outputs / args.name
    if destination.exists() or destination.is_symlink():
        parser.error('Experiment already exists: ' + str(destination))
    fixtures = json.loads((SUITE / 'fixtures/upstream.json').read_text())
    with tempfile.TemporaryDirectory(prefix='.' + args.name + '-', dir=outputs) as temporary:
        lab = Path(temporary) / 'lab'
        for subdir in ('fixtures', 'runner'):
            shutil.copytree(SUITE / subdir, lab / subdir, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for relative, sha in fixtures.items():
            name = Path(relative).name
            (lab / 'fixtures' / name).write_text(prepare_fixture(name, upstream_source(relative, sha, workspace)))
        for name in ('runs', 'logs'):
            (lab / name).mkdir()
        copy_relative(workspace, lab / 'sandbox', SLOW)
        for file in (SUITE / 'build_tools').iterdir():
            if file.is_file():
                shutil.copy2(file, lab / 'sandbox' / file.name)
        for path in (FAST / 'whole_body_mppi.py', FAST / 'mppi',
                     Path('devel/lib/libmppi_position_servo.so'),
                     Path('src/mm_remani/config/mppi.yaml'),
                     Path('src/mm_remani/config/mppi_shoulder_wrist_proxy.json'),
                     Path('src/my_description/robot/mm.urdf')):
            copy_relative(workspace, lab / 'fast', path)
        patches = {'slow': apply_overlay(args.slow, lab / 'sandbox', SLOW),
                   'fast': apply_overlay(args.fast, lab / 'fast', FAST)}
        (lab / 'inputs.json').write_text(json.dumps({'parent': PARENT, 'upstream': UPSTREAM,
                  'patches': patches, 'runtime_sha256': expected, 'upstream_sha256': fixtures}, indent=2) + '\n')
        lab.rename(destination)
    print(destination)


if __name__ == '__main__':
    main()
