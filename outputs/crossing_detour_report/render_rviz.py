#!/usr/bin/python3
"""Replay the measured crossing with the previous experiment's text-free RViz renderer.

With the Noetic workspace sourced, run
    python3 -B render_rviz.py /path/to/trial /path/to/crossing_detour.gif
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RENDERER = ROOT / "outputs/crossing_recovery_20261126/map_only_evidence"
sys.path.insert(0, str(RENDERER))
from render_trial import encode
sys.path.insert(0, str(ROOT / "outputs/dynamic_compare_20261125/analysis"))
from planning_story import Story


def read_rows(path, start, end):
    with path.open() as source:
        return [{k: float(v) for k, v in row.items()}
                for row in csv.DictReader(source) if start <= float(row["t"]) <= end]


def camera(states, obstacles):
    # Keep the base's +X heading approximately screen-right and choose a
    # fixed range that fits the robot and the obstacle for the entire pass.
    corners = []
    for row in states + obstacles:
        if "size_x" in row:
            dx, dy = row["size_x"] / 2, row["size_y"] / 2
            low, high = row["z"] - row["size_z"] / 2, row["z"] + row["size_z"] / 2
        else:
            dx, dy, low, high = .65, .46, 0., 1.15
        for x in (row["x"] - dx, row["x"] + dx):
            for y in (row["y"] - dy, row["y"] + dy):
                corners.extend(((x, y, low), (x, y, high)))
    pts = np.asarray(corners)
    center = (pts.max(axis=0) + pts.min(axis=0)) / 2
    pitch, yaw = 1.17, -1.69
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    tang = math.tan(math.pi / 8)
    offsets = pts - center
    horiz = np.abs(offsets @ [-sy, cy, 0.]) / (tang * 880 / 500)
    vert = np.abs(offsets @ [-sp * cy, -sp * sy, cp]) / tang
    depth = offsets @ [cp * cy, cp * sy, sp]
    distance = float(np.max(depth + np.maximum(horiz, vert) / .92))
    return {"Distance": max(3.5, distance), "Pitch": pitch, "Yaw": yaw,
            "Focal Point": dict(zip(("X", "Y", "Z"), map(float, center))),
            "Target Frame": "world"}


def prepare_worker(stage, view):
    original = (RENDERER / "render_chunk.py").read_text()
    # The shared recorder loads its camera and fixed-frame settings immediately
    # before creating the Qt widget. All marker, timing and TF inputs stay intact.
    anchor = "    vm['Panels']=[];"
    assert original.count(anchor) == 1
    worker = stage / "render_chunk.py"
    worker.write_text(original.replace(
        anchor, "    mgr['Views']['Current'].update(" + repr(view) + ")\n" + anchor))
    assets = stage / "assets"
    assets.mkdir()
    subprocess.run(["tar", "-xzf", str(ROOT / "experiments/rviz_dynamic_sim/hai-display-deployment.tar.gz"),
                    "-C", str(assets)], check=True)
    if shutil.which("Xvfb") is None:
        deb = HERE / "render_support/xvfb.deb"
        digest = hashlib.sha256(deb.read_bytes()).hexdigest()
        if digest != "b671759ad2b8280723b0b55361368dc69c12cb301ea9a6a5e443e4f8d2745a2d":
            raise ValueError("Unexpected Xvfb package, expected Ubuntu xvfb 2:1.20.13-1ubuntu1~20.04.20 amd64")
        subprocess.run(["dpkg-deb", "-x", str(deb), str(stage / "extracted")], check=True)
    return worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slot", type=int, default=11, help="isolated display / ROS master slot")
    args = parser.parse_args()
    trial, output = args.trial.resolve(), args.output.resolve()
    story = Story(trial)
    if not story.result["goal_reached"] or story.result["collision_physical"]:
        raise ValueError("A completed collision-free trial is required")
    states = read_rows(trial / "state.csv", -float("inf"), float("inf"))
    start, end = max(story.goal0, states[0]["t"]), min(story.end, states[-1]["t"])
    states = [s for s in states if start <= s["t"] <= end]
    obstacles = read_rows(trial / "obstacles.csv", start, end)
    if not states or not obstacles:
        raise ValueError("Empty robot trace or obstacle trace")
    times = np.r_[np.arange(start, end, .20), end]
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="remani-crossing-detour-rviz-") as temp:
        stage = Path(temp)
        worker = prepare_worker(stage, camera(states, obstacles))
        frames = stage / "cross_frames"
        frames.mkdir()
        for first in range(0, len(times), 82):
            subprocess.run([sys.executable, "-B", str(worker), "--trial", str(trial),
                            "--out", str(output), "--slot", str(args.slot), "--chunk",
                            str(first), str(min(first + 82, len(times)))], check=True)
        paths = [frames / ("snap%04d.png" % i) for i in range(len(times))]
        encode(paths, times, output)
        # The still uses the largest actual lateral deviation while the obstacle
        # is present. The animation always includes the entire trip to goal.
        visible = {round(row["t"], 5) for row in obstacles}
        relevant = [row for row in states if round(row["t"], 5) in visible]
        peak = max(relevant or states, key=lambda row: abs(row["y"]))
        i = int(np.argmin(abs(times - peak["t"])))
        with Image.open(paths[i]) as im:
            im.save(output.with_suffix(".png"))
        print(json.dumps({"trial": str(trial), "frames": len(paths),
                          "first_sim_s": start, "last_sim_s": end,
                          "thumbnail_sim_s": float(times[i])}), flush=True)


if __name__ == "__main__":
    main()
