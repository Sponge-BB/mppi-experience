import sys
from pathlib import Path
import yaml
ws=Path.cwd()
sys.path.insert(0,str(ws/'outputs/standing_obstacle_repair_20261126'))
import run_trial as runner
def prepare(*args):
    out=runner.prepare(*args)
    for filename in ('parameters.yaml','planner_params.yaml'):
        file=out/filename
        params=yaml.safe_load(file.read_text())
        params['/remani_planner_node/mppi/use_detour_prefix']=True
        file.write_text(yaml.safe_dump(params))
    return out
runner.trials.planning_record.TOPICS.append('/planning/finish')
runner.trials.prepare_for=prepare
runner.trials.main()
