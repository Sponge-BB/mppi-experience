"""Run the unchanged crossing fixture with the FSM completion topic in its bag."""
import runpy
from pathlib import Path
fixture=Path('experiments/rviz_dynamic_sim/crossing_detour/run.py').resolve()
runner=runpy.run_path(str(fixture))
runner['suite'].planning_record.TOPICS.append('/planning/finish')
runner['main']()
