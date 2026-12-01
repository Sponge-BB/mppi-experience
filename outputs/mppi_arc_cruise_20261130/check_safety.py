from pathlib import Path
import ast, hashlib, importlib.util, json, sys
import numpy as np
from scipy.spatial import cKDTree
from dataclasses import replace
out=Path(__file__).resolve().parent;ws=out.parents[1]
old=ws/'rollback/20261130-194636-before-mppi-arc-cruise/files'
def digest(b):return hashlib.sha256(b).hexdigest()
def fn(text,name):
    n=next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(text,n)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,str(p));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
active=Path('src/mm_remani/scripts/mppi/active_arm_mppi.py')
node=Path('src/mm_remani/scripts/whole_body_mppi.py')
guards={}
for p,names in ((node,('checked_first_step','base_command','capture','execution_ready','should_brake_for_new_scan')),
                (active,('evaluate','spheres','collision_geometry','lease_brake_states','position_lease_brake_states','shape_detour_controls','lease_brake'))):
    a=(old/p).read_text();b=(ws/p).read_text()
    for name in names:
        assert fn(a,name)==fn(b,name),name
        guards[name]=digest(fn(a,name).encode())
a,b=load('archived_parent',old/active),load('candidate_release',ws/active)
sys.path.insert(0,str(ws/active.parent))
from active_arm_model import PiperArmModel
import yaml
cfg=yaml.safe_load((ws/'experiments/online_remani_validation/results/real_test_20261130-184907/meta/end-params.yaml').read_text())
model=PiperArmModel.from_parameters(cfg['remani_planner_node'])
shape=model.body_spheres_batch(np.zeros((1,6)),np.zeros((1,3))).shape
assert shape==(1,67,4)
h=np.zeros(32);h[[3,4,8,9,10,11,15,16,18,25,26,27,28]]=[100.,1.,-1.,-1.,-1.,.1,.4,1.5,100.,.03,.25,.1,1.]
rng=np.random.RandomState(37);field=rng.random_sample((45,45,35));tree=cKDTree(rng.uniform(-.5,.5,(22,3)))
times=100.+np.array([-.06,-.01,0.,.15,.4,1.49,1.5,1.50001,3.,4.05])
geom=rng.uniform(-.9,1.2,(len(times),67,4));geom[:,:,3]=rng.uniform(.02,.14,(len(times),67))
n=0
for v in ((0.,0.,0.),(.00001,0.,0.),(.5,-.35,.2)):
    for credit in (0.,.3,1.):
        opts=dict(stationary_preview_weight={7:credit})
        args=(h,field,[(np.array(v),tree)],False,(7,))
        x,y=a.Snapshot(*args,**opts).query(geom,times),b.Snapshot(*args,**opts).query(geom,times)
        for u,w in zip(x,y):np.testing.assert_array_equal(u,w)
        n+=len(times)
evidence=dict(unchanged_function_sha256=guards,strict_query_paired_cases=n,spheres=shape[1],fixed_spheres=len(model.fixed_spheres),
              native_library=digest((ws/'devel/lib/libmppi_position_servo.so').read_bytes()),deployed_entrypoint=str(ws/node),
              before_native_integrator_available=a._load_legacy_velocity_library() is not None,
              after_native_integrator_available=b._load_legacy_velocity_library() is not None)
assert evidence['before_native_integrator_available'] and evidence['after_native_integrator_available']
(out/'safety.json').write_text(json.dumps(evidence,indent=2)+'\n')
