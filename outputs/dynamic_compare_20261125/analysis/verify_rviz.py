#!/usr/bin/python3
"""Verify presented RViz frames against on-disk bag times and export actual crossing planning frames."""
import argparse
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont
import rosbag

HERE=Path(__file__).resolve().parent
PREFIX='/remani_planner_node/'
LAYERS=('kinoastar/path','init_waypoints','optimal_waypoints','optmizing_traj','failed_list')
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
SCENES=('crossing','headon','arm_moving','sequence')


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(512*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def first(frames,condition):
    return next((row for row in frames if condition(row)),None)


def verify(path,contact_sheet):
    doc=json.loads(path.read_text());trial=Path(doc['trial']);frames=doc['frames']
    selected=[e for e in map(json.loads,(trial/'control_events.jsonl').open()) if e['kind'] in ('auto_goal','controller_progress')]
    goal=next(e['ros_time'] for e in selected if e['kind']=='auto_goal')
    times=[r['after_goal_s'] for r in frames]
    count=Counter();within=Counter();max_delay=0.
    route_stamps=[];publication={};ack={}
    with rosbag.Bag(doc['bag']) as bag:
        for topic,msg,stamp in bag.read_messages(topics=[PREFIX+k for k in LAYERS]+['/planning/trajectory']):
            t=stamp.to_sec()-goal
            if topic=='/planning/trajectory':
                if msg.action==1 and msg.trajectory_id==1:
                    ns=msg.header.stamp.to_nsec()
                    if ns not in route_stamps:
                        route_stamps.append(ns);publication[len(route_stamps)]=t
                continue
            if msg.action!=0 or not msg.points or t>times[-1]+.00051:continue
            short=topic[len(PREFIX):];count[short]+=1
            j=bisect.bisect_left(times,t-.00051)
            if j<len(times):
                delta=max(0.,times[j]-t)
                max_delay=max(delta,max_delay)
                if delta<=.06 and short in frames[j]['observed_raw_marker_layers']:within[short]+=1
    for e in selected:
        if e['kind']!='controller_progress':continue
        stamp=int(round(e['data'][0]*1.e9))
        for i,ns in enumerate(route_stamps,1):
            if abs(ns-stamp)<=1:ack.setdefault(i,e['ros_time']-goal)
    no_early_publish=all(not f['published'] or f['after_goal_s']+.001>=publication.get(f['published'],float('inf')) for f in frames)
    no_early_active=all(not f['active'] or f['after_goal_s']+.001>=ack.get(f['active'],float('inf')) for f in frames)
    scenes=[
        ('搜索路径出现',first(frames,lambda r:'kinoastar/path' in r['observed_raw_marker_layers'])),
        ('优化点出现',first(frames,lambda r:'optimal_waypoints' in r['observed_raw_marker_layers'])),
        ('控制器确认首条路线',first(frames,lambda r:r['active']==1)),
        ('遇障后重新规划',first(frames,lambda r:r['obstacle_ids'] and ('重新规划' in r['planner'] or '搜索新' in r['planner']))),
        ('新路线已发，等待接管',first(frames,lambda r:(r['pending'] or 0)>=2)),
        ('控制器确认接管新路线',first(frames,lambda r:(r['active'] or 0)>=2))]
    actual=[(name,r) for name,r in scenes if r]
    if len(actual)<len(scenes):actual.append(('该轮结束',frames[-1]))
    present=[i for i,r in enumerate(frames) if r['obstacle_ids']]
    if present and present[-1]+1<len(frames):
        tail=frames[present[-1]+1:]
        after_guard=first(tail,lambda r:'高位避障收臂' in r['control'])
        if after_guard and frames[-1]['terminal_phase']=='记录截止 · 未到达':
            actual=[(name,row) for name,row in actual if row is not frames[-1]]
            actual.extend([('最后一个障碍离场',tail[0]),('离场后仍收到收臂动作',after_guard),('记录截止',frames[-1])])
    out=path.with_name(path.stem+'_process.png')
    with Image.open(path.with_suffix('.gif')) as gif:
        n=gif.n_frames
        if contact_sheet:
            cw,ch=520,342;rows=(len(actual)+2)//3
            sheet=Image.new('RGB',(3*cw,rows*ch+36),'#f7f9fa');d=ImageDraw.Draw(sheet)
            font=ImageFont.truetype(FONT,17);small=ImageFont.truetype(FONT,14)
            d.text((12,5),'REMANI 原始规划消息、控制器反馈与实走轨迹　|　RViz 原画面按录包时间截取',font=font,fill='#223948')
            for j,(title,r) in enumerate(actual):
                gif.seek(r['gif_frame']);view=gif.convert('RGB').crop((0,38,900,528)).resize((cw,283),Image.LANCZOS)
                x,y=(j%3)*cw,36+(j//3)*ch;sheet.paste(view,(x,y+30))
                d.text((x+9,y+1),f"{title}　{r['after_goal_s']:.3f} 秒",font=font,fill='#223948')
                d.text((x+9,y+316),f"发布 {r['published'] or '无'}　│　确认执行 {r['active'] or '无'}",font=small,fill='#223948')
            sheet.save(out)
    result=json.loads((trial/'result.json').read_text())
    expected=('发生碰撞 · 停止' if result.get('collision_physical') else '触发约束 · 停止' if result.get('first_violation') else
              '已到达' if result.get('goal_reached') else '记录截止 · 未到达')
    checks=dict(formal_bag_ready=json.loads((trial/'planning_bag_metadata.json').read_text())['presentation_ready'],
        actual_frame_count_matches=n==doc['encoded_frames'],
        final_status_matches_plant=frames[-1]['terminal_phase']==expected,
        no_route_drawn_before_initial_publication=frames[0]['active'] is None and frames[0]['published'] is None,
        no_published_route_shown_before_its_bag_packet=no_early_publish,
        no_executing_route_shown_before_matched_controller_feedback=no_early_active,
        each_frontend_geometry_observed_within_60ms=count==within,
        controller_acknowledgement_observed=any(f['active'] for f in frames))
    return dict(trial=str(trial),gif=str(path.with_suffix('.gif')),gif_sha256=sha(path.with_suffix('.gif')),gif_frames=n,checks=checks,
        nonempty_candidate_packets_before_cutoff=dict(count),packets_observed_within_60ms=dict(within),
        max_next_capture_delay_s=round(max_delay,4),selected_frames_after_goal_s={k:v['after_goal_s'] for k,v in actual},
        route_publication_after_goal_s=publication,first_matched_controller_report_after_goal_s=ack,
        end_after_goal_s=times[-1],end_status=frames[-1]['terminal_phase'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dir',type=Path,default=HERE/'rviz')
    opts=p.parse_args();checked={}
    for path in sorted(opts.dir.glob('*.json')):
        if path.name.startswith('verification') or path.name.endswith('.part.json'):continue
        doc=json.loads(path.read_text())
        if not doc.get('timeline_focus') or doc.get('preview'):continue
        checked[path.stem]=verify(path,contact_sheet=path.stem.endswith('crossing') or path.stem.endswith('sequence'))
    (opts.dir/'verification.json').write_text(json.dumps(checked,ensure_ascii=False,indent=2)+'\n')
    for variant in ('v3','v4','v5'):
        required=[name+'_'+scene for scene in SCENES for name in ('native','current','candidate_'+variant)]
        if not all(k in checked for k in required):continue
        joined={}
        for scene in SCENES:
            path=opts.dir/('comparison_'+variant+'_'+scene+'.gif')
            meta=path.with_suffix('.json')
            if not (path.is_file() and meta.is_file()):break
            rec=json.loads(meta.read_text());stems=[Path(k).stem for k in rec['source_movies']]
            expected=[name+'_'+scene for name in ('native','current','candidate_'+variant)]
            times=rec['frame_times_after_goal_s']
            with Image.open(path) as im:frames=im.n_frames;size=im.size
            joined[scene]=dict(file=str(path),sha256=sha(path),sources=stems,encoded_frames=frames,
                input_order_matches=stems==expected,time_is_monotonic=all(a<b for a,b in zip(times,times[1:])),
                all_three_panels_visible=size[0]==1650 and frames>1)
        if len(joined)!=len(SCENES):continue
        per_movie={k:checked[k] for k in required}
        verification=dict(variant=variant,independent_movies=len(per_movie),synchronized_movies=len(joined),
            all_checks_passed=all(all(rec['checks'].values()) for rec in per_movie.values()) and
                all(rec['input_order_matches'] and rec['time_is_monotonic'] and rec['all_three_panels_visible'] for rec in joined.values()),
            comparison_movies=joined,individual_movies=per_movie)
        (opts.dir/('verification_'+variant+'.json')).write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    for name,result in checked.items():print(name,result['checks'],flush=True)


if __name__=='__main__':main()
