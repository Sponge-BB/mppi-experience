"""Full-horizon terminal rotation probes against the original five source-stamped decisions."""
import json
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import rosbag

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parent))
from replay_stationary_margin import wire, Snapshot, PiperArmModel
from active_arm_mppi import WholeBodyMPPI, wrap

params = json.loads((RUN/'runtime_vehicle_params.json').read_text())
cfg = params['whole_body_mppi']
model = PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5], model.upper[5] = max(model.lower[5], -.35), min(model.upper[5], .35)
k = WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
                  cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],
                  random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
events = [e['data'] for e in map(json.loads,(RUN/'control_events.jsonl').open())
          if e['kind']=='mppi_full' and 1087.35 <= e['ros_time'] <= 1088.]
wanted = {int(e['candidate_diagnostics']['snapshot_header'][2]) for e in events}
snapshots = {}
previous = None
with rosbag.Bag(str(RUN/'planning.bag')) as bag:
    goal = next(bag.read_messages(['/sim/navigation_goal'])).message
    orientation = goal.pose.orientation
    yaw = np.arctan2(2*(orientation.w*orientation.z+orientation.x*orientation.y),
                     1-2*(orientation.y**2+orientation.z**2))
    goal_xy = np.array([goal.pose.position.x,goal.pose.position.y])
    for _,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1088.: break
        packet = wire(m)
        if previous is None and not packet[20]: continue
        previous = Snapshot.decode(packet,previous)
        if int(packet[2]) in wanted:
            snapshots[int(packet[2])] = replace(previous,hold_obstacle_endpoint_in_preview=True)
rows=[]
for event in events:
    d = event['candidate_diagnostics']
    snap = snapshots[int(d['snapshot_header'][2])]
    x,ref,arm = map(np.array,(d['measured_state'],d['native_base_samples'],d['native_arm_reference']))
    now = d['plan_time']
    context = dict(identity=d['reference_revision'],gear=d['native_gear'],
                   resume_distance=d['native_base_resume_distance'],base_samples=ref,
                   yaw_hold_speed=d['native_yaw_hold_speed'])
    control = k.proposals(x,ref[:,:4],arm,[(1.,0.)],tracking=context,reference_arm_only=True)[0][0]
    commands = [control]
    labels = ['nominal_native']
    for speed in (0.,.05,.1,.18,.25,.35):
        for arm_hold in (True,False):
            candidate = control.copy()
            z = x.copy()
            for i in range(k.H):
                candidate[i,0] = 0.
                candidate[i,1] = np.clip(wrap(yaw-z[2]),-speed,speed)
                if arm_hold: candidate[i,2:] = 0.
                z = k.advance(z,candidate[i])
            commands.append(candidate)
            labels.append('yaw_%s_arm_%s' % (speed,'hold' if arm_hold else 'reference'))
    _,valid,_,states = k.evaluate(x,np.array(commands),ref[:,:4],arm,snap,now,context)
    row=dict(now=now,age=now-snap.header[18],scan=snap.header[18],
             reported_speed_mps=float(np.linalg.norm(snap.groups[0][0])),native_end=ref[-1].tolist(),
             goal_xy=goal_xy.tolist(),goal_yaw=float(yaw),gear=d['native_gear'],phase=d['native_phase'],
             phase_end=d['native_block_end_phase'],arm_error=float(np.max(abs(x[5:11]-arm[-1]))),
             xy_error=float(np.linalg.norm(x[:2]-goal_xy)),yaw_error=float(wrap(yaw-x[2])),
             samples=[dict(label=label,valid=bool(valid[i]),external_m=float(k.last_external_gaps[i]),
                           final_yaw=float(states[i,-1,2]),cmd=commands[i][0,:2].tolist())
                      for i,label in enumerate(labels)])
    rows.append(row)
    print(now,'xy/arm/yaw',row['xy_error'],row['arm_error'],row['yaw_error'],'vobs',row['reported_speed_mps'],
          'stop',row['samples'][1]['external_m'],'best',max(v['external_m'] for v in row['samples']),
          'valid',sum(valid),'nominal',row['samples'][0])
(RUN/'terminal_yaw_replay.json').write_text(json.dumps(rows,indent=2)+'\n')
