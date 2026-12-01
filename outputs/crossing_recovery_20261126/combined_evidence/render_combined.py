"""Render one measured closed-loop trial as a text-free RViz GIF.

Run with the workspace ROS environment loaded. The private master has no control
publishers. Each chunk uses the same simulation-time samples and camera.
"""
from argparse import ArgumentParser
import csv
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops, GifImagePlugin


def snapshot(path, palette):
    with Image.open(path) as im:
        return im.convert('RGB').quantize(palette=palette, dither=Image.NONE)


def encode(paths, times, output, slow_window):
    with Image.open(paths[0]) as image:
        shape = image.size
    picks = np.linspace(0, len(paths) - 1, 16, dtype=int)
    sheet = Image.new('RGB', (4 * 260, 4 * 150))
    for n, i in enumerate(picks):
        with Image.open(paths[i]) as image:
            sheet.paste(image.resize((260, 150)), (n % 4 * 260, n // 4 * 150))
    palette = sheet.quantize(colors=255)
    durations, digests, bounds = [], [], None
    first = snapshot(paths[0], palette).convert('RGB')
    for i, path in enumerate(paths):
        frame = snapshot(path, palette).convert('RGB')
        delta = ImageChops.difference(frame, first).getbbox()
        if delta:
            bounds = delta if bounds is None else tuple(
                (min if k < 2 else max)(bounds[k], delta[k]) for k in range(4))
        digests.append(sha256(frame.tobytes()).digest())
        speed = 2.15 if times[i] < 21 else 4.3
        if slow_window and slow_window[0] <= times[i] <= slow_window[1]:
            speed = .60
        dt = 1000 if i+1 == len(times) else max(40, int(10*round(100*(times[i+1]-times[i])/speed)))
        durations.append(dt)
    durations[0] = 350
    if bounds is None:
        bounds = (0, 0, shape[0], shape[1])
    stage = output.with_suffix('.part.gif')
    with stage.open('wb') as sink:
        for i,p in enumerate(paths):
            frame = snapshot(p, palette)
            frame.info = {}
            if i == 0:
                header,_ = GifImagePlugin.getheader(frame, info={'optimize':False,'loop':0})
                for block in header:
                    sink.write(block)
                if not any(b'NETSCAPE2.0' in part for part in header):
                    sink.write(b'\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00')
                offset=(0,0)
            else:
                frame = frame.crop(bounds)
                offset = bounds[:2]
            for block in GifImagePlugin.getdata(frame, offset=offset, disposal=1, duration=durations[i]):
                sink.write(block)
        sink.write(b';')
    with Image.open(stage) as decoded:
        assert decoded.n_frames == len(paths)
        for i,digest in enumerate(digests):
            decoded.seek(i)
            decoded.load()
            assert sha256(decoded.convert('RGB').tobytes()).digest() == digest, i
    for i in (3, len(paths)//2, len(paths)-1):
        with Image.open(stage) as decoded:
            decoded.seek(i)
            assert sha256(decoded.convert('RGB').tobytes()).digest() == digests[i]
    stage.replace(output)
    print(output,len(paths),sum(durations)/1000.0,flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--slot',type=int,default=8)
    args=parser.parse_args()
    trial=args.trial.resolve()
    out=args.output.resolve()
    sys.path.insert(0,'/home/h/remani_ws/outputs/dynamic_compare_20261125/analysis')
    from planning_story import Story
    story=Story(trial)
    with (trial/'state.csv').open() as f:
        ts=[float(s['t']) for s in csv.DictReader(f)]
    t0=max(ts[0],story.goal0);end=min(ts[-1],story.end)
    times=list(np.arange(t0,end,.20))+[end]
    kit=Path('/tmp/remani_pure_rviz.UsKoTRyA')
    with TemporaryDirectory(prefix='remani-crossing-record-') as temp:
        stage=Path(temp)
        for folder in ('assets','extracted'):
            (stage/folder).symlink_to(kit/folder, target_is_directory=True)
        shutil.copy2(Path(__file__).parent/'render_active_chunk.py', stage/'render.py')
        frames=stage/'cross_frames'
        frames.mkdir()
        for first in range(0,len(times),82):
            subprocess.run([sys.executable,'-B',str(stage/'render.py'),'--trial',str(trial),
                            '--out',str(out),'--slot',str(args.slot),'--chunk',str(first),
                            str(min(first+82,len(times)))],check=True)
        paths=[frames/('snap%04d.png'%j) for j in range(len(times))]
        assert all(p.is_file() for p in paths)
        out.parent.mkdir(exist_ok=True,parents=True)
        report=json.loads((trial/'shortcut_audit.json').read_text())
        ref=report['published_references']
        slow_window=None
        for old,new in zip(ref,ref[1:]):
            if (report['accepted_count'] and new['first_matching_controller_progress_s'] is not None
                    and new['length_xy_m'] < .75*old['length_xy_m']):
                slow_window=(old['elapsed_s']-.25,new['first_matching_controller_progress_s']+.40)
        encode(paths,times,out,slow_window)


if __name__=='__main__':
    main()
