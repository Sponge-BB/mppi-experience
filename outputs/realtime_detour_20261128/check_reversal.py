"""A frozen native reference and one reversing obstacle, through two native input routes."""
import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial import cKDTree
root=Path.cwd()
sys.path[:0]=[str(root/'src/mm_remani/test'),str(root/'src/mm_remani/scripts'),str(root/'src/mm_remani/scripts/mppi')]
parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--controller',type=Path)
args=parser.parse_args()
if args.controller:
    spec=importlib.util.spec_from_file_location('active_arm_mppi',args.controller)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
from active_arm_mppi import Snapshot
import test_mppi_frozen_guidance as fixture
import test_mppi_native_phase as phases
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step,base_command

def episode(route,x=.40,width=.06,vel=.20,margin=.04):
    k=fixture.kernel(horizon=20)
    k.dt=.15
    k.limits.update(vmax=.25,accel=.25,angular_accel=.8)
    k.model.fixed_spheres=np.array([[0.,0.,0.,.05]])
    state=np.zeros(17)
    clock=[100.]
    adapter=NativeReferenceAdapter(k,k,clock=lambda:clock[0],continue_observed_detour=True)
    adapter.feed_goal(phases.goal(99.),99.)
    msg=phases.trajectory(99.1,x=0.)
    msg.trajectory[0].duration=12.
    data=np.zeros((8,8));data[0,-2]=.2
    msg.trajectory[0].data=data.ravel(order='F').tolist()
    adapter.feed_trajectory(msg,99.1)
    adapter.base_speed_limit=.2
    prev=None;out=[]
    # Left-right only tests crossing logic. The time-varying y is integrated from dy on each scan.
    y=-vel*.6
    groups=[vel]*7+[0.]*4+[-vel]*10
    for i,dy in enumerate(groups):
        t=clock[0]=100.+.15*i
        adapter.feed_progress(phases.progress(t,0.,0.,99.1),t)
        y+=dy*.15
        xy=np.array([x,y])
        pts=np.c_[xy+[[0,-width],[0,width],[.03,0.]], [0.,0.,.10]]
        h=np.zeros(32); h[[3,4,8,9,10,11,15,16,18,19,26,28]]=[t,1.,-1.,-1.,-.4,.05,.4,1.5,t,1.,margin,1.]
        snap=Snapshot(h,np.ones((65,65,40)),[(np.array([0.,dy,0.]),cKDTree(pts))],True,(7,))
        if route=='hint':
            # The physical point is at the observed surface.
            adapter.feed_base_obstruction(NS(header=phases.header(t),point=NS(x=x,y=y,z=99.1)),t)
        result,info=adapter.plan(state,np.zeros((2,4)),state[5:11],snap,t)
        a=info.get('base_obstruction_search',{});side=info.get('selected_family')
        row=dict(i=i,t=t,y=round(y,3),dy=dy,entry='local' if 'local_track_id' in a else ('hint' if a else None),
            side=side,encounter=a.get('encounter_xy'),event=info.get('selection'),state=[round(v,3) for v in state[:5]])
        strict=replace(snap,hold_obstacle_endpoint_in_preview=False)
        if result is not None:
            cmd=result[0][0].copy();cmd[:2]=base_command(cmd,k.limits)
            hit=adapter.detour_hit(t,strict,state)
            if 'local_track_id'in a:
                tr=adapter.route_track_at(t,strict,state)
                hit=tr[1] if tr and tr[0]==a['local_track_id'] else None
            try:
                checked_first_step(k,state,cmd,strict,t,base_hit=hit)
                if info.get('selection') in ('obstruction_arc','obstruction_retreat'):
                    if hit is None or np.linalg.norm(np.array(hit)-a['hit_xy'])>2*h[11]:raise ValueError('association_failed')
                    if a.get('clearance_track_id') is not None and adapter.clearance_track_at(t,strict,state)!=a['clearance_track_id']:
                        raise ValueError('clearance_track_changed')
                status=adapter.status(t,float(state[2]),current_local_detour=('local_track_id'in a and hit is not None and info.get('selection') in ('obstruction_arc','obstruction_retreat')))
                if status['reference_status']!='native_reference_ready' or status['native_gear_block']!=info['native_gear_block']:
                    raise ValueError('reference_changed')
                expected=info.get('observed_detour_track_id')
                if expected is not None and (adapter.observed_detour is None or adapter.observed_detour['identity'][2]!=expected):
                    raise ValueError('observed_track_changed')
                row['gate']='pass'
            except ValueError as exc:
                row['gate']=str(exc)
            if row['gate']=='pass':
                if side in ['left','right'] and np.linalg.norm(cmd[:2])>1e-6:
                    if 'arc_template' in a:k.note_delivered_arc(a,state,t)
                    adapter.mark_detour_delivered(t,strict,state,side)
                k.last_published_base=(t,tuple(cmd[:2]))
                state=k.advance(state,cmd)
            row['first']=[round(v,3) for v in cmd[:2]]
        out.append(row)
    return out
cases=[(.40,.06,.20,.04),(.35,.12,.12,.08),(.40,.12,.12,.10),(.40,.12,.20,.10),(.45,.12,.08,.08)]
out=[]
for case in cases:
    for route in ['hint','local']:
        rows=episode(route,*case)
        out.append(dict(case=case,route=route,rows=rows))
        print(case,route,''.join({'left':'L','right':'R'}.get(r.get('side'),'.') for r in rows),
            sum(r.get('gate')=='pass' for r in rows),flush=True)
args.output.write_text(json.dumps(out,indent=2))
