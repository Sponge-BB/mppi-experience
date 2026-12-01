#!/usr/bin/python3
"""Synchronize already captured RViz movies by their original goal timestamps."""
import argparse
import bisect
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CW=550


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--scene',required=True)
    parser.add_argument('movies',nargs='+',metavar='图例=RViz录像.gif')
    args=parser.parse_args()
    inputs=[]
    key_times=set();normal=set()
    for item in args.movies:
        title,path=item.split('=',1);path=Path(path).resolve()
        meta=json.loads(path.with_suffix('.json').read_text()); frames=meta['frames']
        if (meta.get('preview') or not meta.get('timeline_focus') or not meta['raw_marker_topics_displayed']
            or not meta['active_source'].startswith('controller_progress')):
            raise ValueError('incomplete formal presentation: '+str(path))
        gif=Image.open(path)
        if gif.n_frames!=meta['encoded_frames']:raise ValueError('encoded-frame index mismatch: '+str(path))
        ts=[f['after_goal_s'] for f in frames]
        last=(None,None);layers=set()
        for t,row in zip(ts,frames):
            state=(row['published'],row['active']);visible=set(row['observed_raw_marker_layers'])
            if state!=last or visible-layers:key_times.add(max(0.,t))
            last=state;layers.update(visible)
        key_times.add(ts[-1]);inputs.append((title,gif,ts,frames,path))
    normal.update(np.arange(0,max(x[2][-1] for x in inputs),.8))
    times=sorted(set(round(v,3) for v in normal.union(key_times)))
    width=CW*len(inputs);height=434;header=ImageFont.truetype(FONT,23);font=ImageFont.truetype(FONT,16)
    small=ImageFont.truetype(FONT,15)
    def make(t):
        im=Image.new('RGB',(width,height),'#f7f9fa');d=ImageDraw.Draw(im)
        d.rectangle((0,0,width,42),fill='#253e51')
        d.text((14,2),f'{args.scene}　|　从下发目标起 {t:.2f} 秒',font=header,fill='white')
        d.text((width-330,10),'各列同一比例尺 · 已结束的试次停帧',font=font,fill='white')
        d.text((14,45),'初始 / 历史',font=small,fill='#385b85')
        d.text((130,45),'橙色虚线　新线待接',font=small,fill='#ac6902')
        d.text((310,45),'蓝色　确认执行',font=small,fill='#0753b3')
        d.text((458,45),'绿色　实际行走',font=small,fill='#008658')
        d.text((610,45),'橙点　搜索 / 初值',font=small,fill='#c46c16')
        d.text((780,45),'紫点　优化点',font=small,fill='#913c90')
        for i,(label,gif,ts,rows,_) in enumerate(inputs):
            j=max(0,bisect.bisect_right(ts,t+1.e-6)-1); r=rows[j]
            gif.seek(r['gif_frame']);view=gif.convert('RGB').crop((0,38,900,528)).resize((CW,299),Image.LANCZOS)
            x=CW*i;im.paste(view,(x,91))
            d.text((x+10,66),label,font=font,fill='#20394b')
            d.text((x+10,389),f"录包 {max(0.,ts[j]):.2f} 秒　│　{r['terminal_phase']}　│　确认路线 {r['active'] or '无'}",font=small,fill='#253e51')
            d.text((x+10,412),f"{r['planner']}　│　{r['control']}",font=small,fill='#253e51')
            if i:d.line((x,70,x,height),fill='#bacbd1',width=2)
        return im
    samples=Image.new('RGB',(900,420))
    for i,x in enumerate(np.linspace(0,len(times)-1,6,dtype=int)):
        samples.paste(make(times[x]).resize((300,210)),((i%3)*300,(i//3)*210))
    pal=samples.quantize(colors=255)
    frames=[make(t).quantize(palette=pal,dither=Image.NONE) for t in times]
    max_key={round(t,3) for t in key_times}
    durations=[max(540 if a in max_key else 50,round((b-a)*250/10)*10) for a,b in zip(times,times[1:])]+[1300]
    args.out.parent.mkdir(exist_ok=True,parents=True)
    temp=args.out.with_suffix('.tmp.gif')
    frames[0].save(temp,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False,disposal=1)
    temp.replace(args.out)
    args.out.with_suffix('.json').write_text(json.dumps(dict(scene=args.scene,source_movies=[str(x[-1]) for x in inputs],
        frame_times_after_goal_s=times, note='All panels are crops from actual RViz recordings at or before the displayed time. Motion stops at each trial cutoff.'),ensure_ascii=False,indent=2)+'\n')
    print(args.out,len(frames))


if __name__=='__main__':main()
