#!/usr/bin/env python3
"""Create one result sheet and machine-readable table from compare_trials.py JSONs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--name',default='comparison')
    parser.add_argument('--verify-unified-label',help='verify the named controller uses identical algorithm files in each scene')
    parser.add_argument('scenes',nargs='+',metavar='场景名=指标JSON')
    args = parser.parse_args()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],
                         'axes.unicode_minus':False,'figure.facecolor':'white'})
    fields = [
        ('完成时间\n秒','first_scene_goal_confirmed_after_goal_s',1),
        ('目标前路长\n米','before_goal_or_cutoff_path_m',2),
        ('最近底盘\n间隙 · 米','min_base_actor_gap_m',3),
        ('最近机械臂\n间隙 · 米','min_arm_actor_gap_m',3),
        ('最大横移\n米','max_abs_lateral_m',2),
        ('最大航向变化\n度','max_abs_yaw_change_deg',1),
        ('倒车\n米','reverse_distance_m',2),
        ('障碍在场近停\n秒','near_stop_while_actor_present_total_s',1),
        ('离场后多走\n米','extra_path_after_last_actor_gone_m',2)]
    numerical = {}; grid = []; shades=[]; file_names={};identities={}
    for num,item in enumerate(args.scenes):
        name,raw = item.split('=',1)
        path = Path(raw).resolve()
        obj = json.loads(path.read_text())
        file_names[name] = str(path)
        numerical[name] = []
        for idx,v in enumerate(obj['trials']):
            result = v['outcome'] if v['outcome']=='到达' else f"{v['outcome']}\n{v['window_end_after_goal_s']:.1f} 秒"
            selected = {key:v[key] for _,key,_ in fields}
            selected.update(window_end_after_goal_s=v['window_end_after_goal_s'],outcome=v['outcome'],
                            run_directory=v['run_directory'],label=v['label'],
                            path_after_last_actor_gone_m=v['path_after_last_actor_gone_m'],
                            last_actor_gone_after_goal_s=v['last_actor_gone_after_goal_s'],
                            delivered_action_context=v.get('mppi_reported_new_actions_by_obstacle_presence',{}))
            numerical[name].append(selected)
            if args.verify_unified_label==v['label']:
                run=Path(v['run_directory'])
                exp=json.loads((run/'experiment.json').read_text())
                tree=exp['mppi_tree_sha256']
                executed={node:json.loads((run/(node+'_executed.json')).read_text())['sha256']
                          for node in ('whole_body_mppi','remani_planner_node','mm_controller_node')}
                if executed['whole_body_mppi']!=tree['whole_body_mppi.py']:
                    raise ValueError('executed MPPI runtime does not match hash manifest in '+str(run))
                identity=dict(mppi_files=tree,executables=executed,underlying_artifacts=exp['artifact_sha256'])
                digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                identities[name]=dict(sha256=digest,run_directory=str(run),components=identity)
            formatted=[]
            for _,key,prec in fields:
                value=v[key]
                if value is None:formatted.append('—')
                elif key in ('min_base_actor_gap_m','min_arm_actor_gap_m') and -.5*10**(-prec)<value<0:
                    formatted.append(f'{value:.5f}')
                else:formatted.append(f'{value:.{prec}f}')
            grid.append([name if idx==0 else '',v['label'],result]+formatted)
            shades.append('#f1f5f7' if num%2==0 else 'white')
    if args.verify_unified_label and (len(identities)!=len(args.scenes) or len({v['sha256'] for v in identities.values()})!=1):
        raise ValueError('The requested unified controller has missing scenes or differing algorithm hashes')
    n = len(grid)
    fig,ax = plt.subplots(figsize=(16.2,1.72+n*.54))
    ax.axis('off')
    ax.set_title('动态避障闭环仿真对照',loc='left',fontsize=19,pad=10,color='#223948')
    table = ax.table(cellText=grid,colLabels=['场景','控制方式','结果']+[name for name,_,_ in fields],
                     loc='upper left',cellLoc='center',bbox=(0,.09,1,.9),
                     colWidths=[.082,.112,.101,.067,.070,.077,.083,.065,.083,.051,.101,.081])
    table.auto_set_font_size(False);table.set_fontsize(10.6)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d2dbdf');cell.set_linewidth(.45)
        if row==0:
            cell.set_facecolor('#294456');cell.set_text_props(color='white',weight='bold')
        else:
            cell.set_facecolor(shades[row-1])
            if col in (0,1):cell.set_text_props(weight='bold',color='#294456')
            elif col==2 and grid[row-1][2]!='到达':cell.set_text_props(color='#a23930',weight='bold')
    ax.text(0,.046,'时间从下发目标起算，到达取仿真器首次确认。碰撞或超时的试次统计到截止时，路长对应已走路段。',fontsize=10,transform=ax.transAxes)
    ax.text(0,.007,'近停指线速和角速同时接近零。横移相对初始直线。离场后多走等于实走路长减去接近目标的直线距离。横线表示未观测到相应事件。',fontsize=10,transform=ax.transAxes)
    args.out.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out/(args.name+'.png'),dpi=155,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    (args.out/(args.name+'.json')).write_text(json.dumps(dict(scene_files=file_names,records=numerical,
                                                       unified_controller_identities=identities),
                                                       ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
