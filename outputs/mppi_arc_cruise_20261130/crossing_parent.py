"""Run the exact crossing fixture using the archived parent fast-layer entry point."""
from pathlib import Path
import importlib.util, shutil, sys, tempfile
out=Path(__file__).resolve().parent;ws=out.parents[1]
script=ws/'experiments/rviz_dynamic_sim/crossing_detour/run.py'
spec=importlib.util.spec_from_file_location('cart_runner',script)
cart=importlib.util.module_from_spec(spec);spec.loader.exec_module(cart)
baseline=ws/'rollback/20261130-194636-before-mppi-arc-cruise/files/src/mm_remani/scripts'
with tempfile.TemporaryDirectory(prefix='remani_184907_parent_') as temp:
    tree=Path(temp)/'scripts';shutil.copytree(ws/'src/mm_remani/scripts/mppi',tree/'mppi',ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('whole_body_mppi.py','mppi/active_arm_mppi.py'):shutil.copy2(baseline/f,tree/f)
    original=cart.suite.main
    def parent():
        sys.argv.extend(['--mppi-tree',str(tree)]);original()
    cart.suite.main=parent
    cart.main()
