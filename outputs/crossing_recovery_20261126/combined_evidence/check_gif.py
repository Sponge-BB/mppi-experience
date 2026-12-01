import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageOps

from planning_story import Story

root=Path('/home/h/remani_ws/outputs/crossing_recovery_20261126')
tr=root/'combined_B'
st=Story(tr)
with (tr/'state.csv').open() as f:
    rows=list(csv.DictReader(f))
times=np.r_[np.arange(max(float(rows[0]['t']),st.goal0),min(float(rows[-1]['t']),st.end),.2),st.end]
gif=root/'crossing_fixed.gif'
test=[.25,7.62,11.42,12.02,12.60,12.82,15.20,26.90]
labels=[]
sheet=Image.new('RGB',(4*315,2*180))
with Image.open(gif) as img:
    assert len(times)==img.n_frames
    n=img.n_frames
    for k,t in enumerate(test):
        i=int(np.argmin(abs(times-t)))
        img.seek(i)
        a=img.convert('RGB')
        sheet.paste(ImageOps.fit(a,(315,180)),(315*(k%4),180*(k//4)))
        b=np.asarray(a).astype('int16')
        near_blue=(b[:,:,2]-b[:,:,0]>40)&(b[:,:,2]-b[:,:,1]>15)&(b[:,:,0]<160)
        yy,xx=np.indices(near_blue.shape)
        near_blue &= (xx>438)&(yy>198)&(yy<394)
        y,x=np.where(near_blue)
        ref=st.at(float(times[i]))[0]
        labels.append(dict(frame=i,elapsed_s=round(float(times[i]),3),controller_confirmed_route=ref['active_id'],
                           blue_pixels_in_selected_window=int(x.size),blue_span_in_selected_window_px=([int(x.max()-x.min()),int(y.max()-y.min())] if len(x) else [0,0])))
    size=img.size
    elapsed=0
    for i in range(n):
        img.seek(i);elapsed+=img.info['duration']
old=next(row for row in labels if row['controller_confirmed_route']==2)
new=next(row for row in labels if row['controller_confirmed_route']==3)
assert old['blue_pixels_in_selected_window']>200
assert new['blue_pixels_in_selected_window']>50
assert old['blue_pixels_in_selected_window']>new['blue_pixels_in_selected_window']
sheet.save(str(Path(__file__).parent/'combined_review.jpg'))
(root/'crossing_fixed_frames.json').write_text(json.dumps(dict(trial='combined_B',sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),frames=n,size_px=size,playback_seconds=elapsed/1000,inspection_window_px='x>438,198<y<394; during the change this region excludes the actor and chassis; previous images may include the crossing actor.',sampled=labels),indent=2)+'\n')
print(n,size,elapsed/1000,old,new)
