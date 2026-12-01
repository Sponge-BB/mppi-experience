#!/usr/bin/python3
"""Test local geometry against two saved closed-loop ESDFs, without any controller authority."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import Snapshot

def sample(model,snapshot,q,poses):
    allq=np.broadcast_to(q,(len(poses),6))
    spheres=model.body_spheres_batch(allq,poses)
    h=snapshot.header
    coords=(spheres[:,:,:3]-h[8:11])/h[11]-.5
    inside=np.all((coords>=0)&(coords<np.array(snapshot.distance.shape)-1),axis=-1)
    values=map_coordinates(snapshot.distance,np.moveaxis(coords,-1,0),order=1,prefilter=False,mode='nearest')
    radius=spheres[:,:,3].copy()
    radius[:,:len(model.fixed_spheres)]+=h[11]
    gap=np.where(inside,values-radius,-1000.)
    return gap.min(axis=1),gap[:,:len(model.fixed_spheres)].min(axis=1),inside.all(axis=1)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    args=parser.parse_args(); trial=args.trial.resolve()
    meta=json.loads((trial/'crossing_field_capture.json').read_text())
    params=json.loads((trial/'runtime_vehicle_params.json').read_text())
    model=PiperArmModel.from_parameters(params['remani_planner_node'],root/'src/my_description/robot/mm.urdf',
                                        root/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
    obs=json.loads((trial/'obstacle_appearance.json').read_text())
    if (trial/'result.json').is_file():
        start=json.loads((trial/'result.json').read_text())['start_time_s']
    else:
        with (trial/'control_events.jsonl').open() as f:
            start=next(e['data']['start_time_s'] for e in map(json.loads,f) if e['kind']=='scene' and e['data'].get('start_time_s') is not None)
    with (trial/'state.csv').open() as f: rows=list(csv.DictReader(f))
    times=np.array([float(r['t']) for r in rows])
    cx=float(obs['actor']['center'][0])
    report=dict(method='Frozen field geometry only. Remove separable dynamic track data to isolate already fused occupied map. Include all 47 fixed structure spheres, map resolution margin, and 20 arm spheres. No route rollout, dynamic timing or execution clearance is asserted.',crossing_x_m=cx,frames=[])
    for f in meta['records']:
        wire=np.load(trial/f['file'])['wire']
        sn=Snapshot.decode(wire); sn.groups=[]
        h=sn.header
        t=f['fusion']-1000.-start
        row=rows[int(np.argmin(abs(times-t)))];state_xy=[float(row[x]) for x in ('x','y')]
        qs={'measured':np.array([float(row[f'joint{k+1}']) for k in range(6)]),
            'standby':np.array([float(rows[0][f'joint{k+1}']) for k in range(6)])}
        for i,posture in enumerate(params['whole_body_mppi']['postures']):qs['library_'+str(i)]=np.array(posture)
        frame=dict(source=f,plant_time_s=t,base_xy=state_xy,geometry={})
        centers=[h[8+i]+(np.arange(sn.distance.shape[i])+.5)*h[11] for i in range(3)]
        xx,yy,zz=np.ix_(*centers)
        near=(np.abs(xx-cx)<=.30)&(zz>=.20)&(zz<=1.60)
        indices=np.where(near&(sn.distance<=.5*h[11]))
        occupied_xyz=np.column_stack([centers[i][indices[i]] for i in range(3)])
        bands=[]
        for lower in np.arange(-2.,2.,.20):
            band=occupied_xyz[(occupied_xyz[:,1]>=lower)&(occupied_xyz[:,1]<lower+.20)]
            if len(band):
                bands.append(dict(lower_y=round(float(lower),2),cells=len(band),
                                  low_z=round(float(min(band[:,2])),3),high_z=round(float(max(band[:,2])),3)))
        frame['near_crossing_low_distance_voxels']={'x_half_extent':.30,'z_limits':[.20,1.60],
                    'esdf_threshold_m':.5*h[11],'count':len(occupied_xyz),'y_bands':bands}
        ys=np.arange(-1.7,1.701,.025);yaws=np.deg2rad(np.arange(-180,180,10))
        frame['cross_section_yaw_step_deg']=10
        yp,ypaw=np.meshgrid(ys,yaws,indexing='ij')
        poses=np.c_[np.full(yp.size,cx),yp.ravel(),ypaw.ravel()]
        x0=float(max(state_xy[0],cx-1.2)); x1=cx+.72
        frame['trial_arc_x_range']=[x0,x1]
        for name,q in qs.items():
            qgap=float(model.configuration_gaps_batch(q[None])[0])
            batches=[sample(model,sn,q,poses[i:i+360]) for i in range(0,len(poses),360)]
            allgap,bgap,inside=(np.concatenate(v) for v in zip(*batches))
            if name=='measured':
                s=model.body_spheres_batch(np.tile(q,(len(poses[::35]),1)),poses[::35])
                production=sn.query(s,t)[0]
                if not np.allclose(allgap[::35][inside[::35]],production[inside[::35]]):
                    raise RuntimeError('ESDF geometry mismatch')
            stationary=[]
            span_bounds=[]
            for span in (.5,1.,1.25,1.5,1.7):
                considered=(np.abs(yp.ravel())<=span+1.e-7)&inside
                idx=np.flatnonzero(considered)
                if len(idx):
                    best=idx[np.argmax(bgap[idx])]
                    span_bounds.append(dict(half_width=span,poses=len(idx),
                        best_fixed_gap=float(bgap[best]),best_fixed_center_y=float(poses[best,1]),
                        best_fixed_yaw_deg=float(np.rad2deg(poses[best,2])),
                        best_all_gap=float(np.max(allgap[idx]))))
            for v in (0.,.25,-.25,.5,-.5,.75,-.75,1.,-1.,1.25,-1.25,1.5,-1.5):
                idx=np.abs(ys-v).argmin()
                considered=inside.reshape(yp.shape)[idx]
                g=allgap.reshape(yp.shape)[idx]
                b=bgap.reshape(yp.shape)[idx]
                stationary.append(dict(y=round(float(ys[idx]),3),covered=int(considered.sum()),
                    best_all_gap=float(g[considered].max()) if np.any(considered) else None,
                    best_fixed_gap=float(b[considered].max()) if np.any(considered) else None))
            curves=[]
            for amplitude in np.r_[0.,np.arange(.15,1.501,.15),-np.arange(.15,1.501,.15)]:
                if x1-x0<.15: break
                x=np.linspace(x0,x1,max(2,int((x1-x0)/.025)+1));frac=(x-x0)/(x1-x0)
                offset=amplitude*np.sin(np.pi*frac)**2
                y=state_xy[1]*(1-frac)+offset
                yaw=np.arctan((-state_xy[1]+amplitude*np.pi*np.sin(2*np.pi*frac))/(x1-x0))
                a,g,inside2=sample(model,sn,q,np.c_[x,y,yaw])
                curves.append(dict(amplitude=round(float(amplitude),3),covered=bool(inside2.all()),
                    fixed_gap=float(min(g)) if inside2.all() else None,all_gap=float(min(a)) if inside2.all() else None))
            frame['geometry'][name]={'q_rad':q.tolist(),'q_internal_gap':qgap,
                'cross_section_max_over_yaw':stationary,'best_gap_within_lateral_budget':span_bounds,
                'smooth_chord_arc_samples':curves}
        report['frames'].append(frame)
    (trial/'crossing_field_geometry.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
