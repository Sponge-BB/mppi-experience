"""Record synchronized range returns and qualified dynamic points in the crossing bag."""
from pathlib import Path
import sys

suite = Path('/home/h/remani_ws/outputs/dynamic_compare_20261125/baseline')
sys.path.insert(0, str(suite))
import run_scene

run_scene.planning_record.TOPICS.extend(['/sim/cloud', '/dynamic_points'])
run_scene.main()
