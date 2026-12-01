"""Record the planner's arrival along with the existing isolated vehicle trial."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'standing_obstacle_repair_20261126'))
import run_trial as trial

if __name__ == '__main__':
    trial.trials.planning_record.TOPICS.append('/planning/finish')
    trial.trials.prepare_for = trial.prepare
    trial.trials.main()
