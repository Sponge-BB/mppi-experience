"""Compare capped far-future obstacle envelopes with later observations of the same track."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rosbag
from scipy.spatial import cKDTree

out = Path(__file__).resolve().parent
bags = out.parents[1] / "experiments/online_remani_validation/results/real_test_20261129-115953"
tracks = (5078, 6466)
scans = {}
for filename in sorted(bags.glob("geometry_*.bag")):
    with rosbag.Bag(str(filename)) as bag:
        for _, msg, _ in bag.read_messages(["/mppi/collision_snapshot"], raw=True):
            data = np.frombuffer(msg[1], "<f8", offset=12)
            h = data[:32]
            if h[0] != 3 or h[1] != 1 or h[4] != 1 or h[19] != 1:
                continue
            scan = float(h[18])
            if scan in scans:
                continue
            start = 32 + 7 * int(h[12])
            points = data[start:start + 7 * int(h[13])].reshape(-1, 7)
            groups = {ident: points[points[:, 6] == ident, :6].copy()
                      for ident in tracks if np.any(points[:, 6] == ident)}
            scans[scan] = (float(h[16]), h[25:28].copy(), groups)

times = np.array(sorted(scans))
samples = []
for i, stamp in enumerate(times):
    horizon, coeff, groups = scans[stamp]
    future = np.searchsorted(times, stamp + 3.0 - .045)
    if future >= len(times) or abs(times[future]-stamp-3.0) > .045:
        continue
    if np.max(np.diff(times[i:future+1])) > .18:
        continue
    for ident, points in groups.items():
        if not all(ident in scans[t][2] for t in times[i:future+1]):
            continue
        velocity = points[:, 3:6]
        if not np.all(velocity == velocity[0]) or np.linalg.norm(velocity[0]) < .05:
            continue
        lag = times[future] - stamp
        frozen = cKDTree(points[:, :3] + horizon * velocity)
        observed = scans[times[future]][2][ident][:, :3]
        distances = frozen.query(observed)[0]
        cap = coeff[0] + coeff[1]*horizon + .5*coeff[2]*horizon**2
        full = coeff[0] + coeff[1]*lag + .5*coeff[2]*lag**2
        zone = timezone(timedelta(hours=8))
        samples.append(dict(start=datetime.fromtimestamp(stamp,zone).isoformat(timespec="milliseconds"),
                            observed=datetime.fromtimestamp(times[future],zone).isoformat(timespec="milliseconds"),
                            track=ident, speed_m_s=float(np.linalg.norm(velocity[0])),
                            source_points=len(points), observed_points=len(observed),
                            cap_m=float(cap), uncapped_m=float(full),
                            minimum_m=float(np.min(distances)), median_m=float(np.median(distances)),
                            maximum_m=float(np.max(distances)), outside_cap=int(np.sum(distances>cap)),
                            outside_original=int(np.sum(distances>full))))
result = dict(method="Compare a moving track in a native collision snapshot with its own surface 3 seconds later. Require uninterrupted same-ID observations and scan gaps <=0.18 s. Each distance is to the closest extrapolated source point, center frozen after 1.5 s. This measures obstacle surface coverage, not collision with a robot trajectory. Neighboring windows overlap.", samples=samples)
(out/"future_observation_coverage.json").write_text(json.dumps(result,indent=2) + "\n")
print("Windows:",len(samples),"all observed points outside cap:",
      sum(row["outside_cap"]==row["observed_points"] for row in samples))
for row in samples:
    if row["start"].split("T")[1].startswith("12:06:01.53"):
        print(row)
