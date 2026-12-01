#!/usr/bin/python3
"""Trial-local side ranking candidate for the vehicle-profile numerical graph."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import run_vehicle_pedestrian as vehicle

PATCH = Path(__file__).resolve().with_name('side-preference.patch')
SCRIPT = 'src/mm_remani/scripts'
CANDIDATE = 'side_preference_candidate'


def main():
    prepare_original = vehicle.prepare

    def prepare(args, view, baseline, fixture, hold):
        if baseline:
            raise ValueError('use the unmodified vehicle runner for the baseline')
        out = prepare_original(args, view, False, fixture, hold)
        candidate = out/CANDIDATE
        dest = candidate/SCRIPT
        (dest/'mppi').mkdir(parents=True)
        files = [vehicle.ROOT/SCRIPT/'whole_body_mppi.py', *sorted((vehicle.ROOT/SCRIPT/'mppi').glob('*.py'))]
        for file in files:
            shutil.copy2(file, candidate/file.relative_to(vehicle.ROOT))
        # Apply only in a new per-trial tree, free from any workspace Git root.
        saved_patch = candidate/PATCH.name
        shutil.copy2(PATCH,saved_patch)
        subprocess.run(['patch','--batch','--forward','--fuzz=0','-p1','-i',str(saved_patch)],
                       cwd=candidate,check=True)
        meta = out/'experiment.json'
        info = json.loads(meta.read_text())
        diffs = {}
        for original in files:
            key=str(original.relative_to(vehicle.ROOT))
            before=info['artifact_sha256'][key]
            after=vehicle.sha(candidate/key)
            info['artifact_sha256'][key]=after
            if before!=after:
                diffs[key]=dict(production=before,candidate=after)
        assert set(diffs)=={SCRIPT+'/whole_body_mppi.py',SCRIPT+'/mppi/active_arm_mppi.py'}
        info['side_preference_experiment']=dict(root=str(candidate),files=diffs,
                    runner_sha256=vehicle.sha(Path(__file__).resolve()),patch_sha256=vehicle.sha(saved_patch),
                    scope='fresh-geometry candidate ranking only, memory expires after 1 second')
        info['simulation_exceptions']=[s.replace('unmodified production MPPI','experiment-overlay MPPI') for s in info['simulation_exceptions']]
        meta.write_text(json.dumps(info,indent=2)+'\n')
        launch=ET.parse(out/'trial.launch')
        node=next(k for k in launch.getroot().findall('node') if k.get('name')=='whole_body_mppi')
        prefix=['/usr/bin/python3','-B',str(Path(__file__).resolve()),'--candidate-node',str(out)]
        node.set('launch-prefix',' '.join(shlex.quote(w)for w in prefix))
        launch.write(out/'trial.launch',encoding='unicode')
        return out

    vehicle.prepare=prepare
    vehicle.main()


if __name__=='__main__':
    if sys.argv[1:2]==['--candidate-node']:
        out=Path(sys.argv[2]).resolve()
        vehicle.ROOT=out/CANDIDATE
        # Same isolation, remap, live parameter, SHA, startup and command gates.
        vehicle.exec_node('current','whole_body_mppi',out,sys.argv[4:])
    else:
        main()
