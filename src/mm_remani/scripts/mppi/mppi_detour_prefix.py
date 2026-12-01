"""World-frame base samples from a selected forward arc, bounded by its real scan horizon."""
import math

import numpy as np


def encode_prefix(info, states, controls, sent, dt, goal, reference, stamp, snapshot):
    if (info.get('selection') != 'obstruction_arc' or info.get('selected_family') not in ('left', 'right')
            or info.get('mode') == 'obstacle_retry_brake' or sent[0] <= 0.
            or goal is None or reference is None or not 0.02 <= dt <= 0.30):
        return []
    h = snapshot.header
    if not (h[4] == h[19] == h[28] == 1 and snapshot.fresh(stamp)):
        return []
    controls = np.asarray(controls)
    states = np.asarray(states)
    if (controls.ndim != 2 or len(controls) == 0 or controls.shape[1] < 2
            or states.shape != (len(controls)+1, 17)
            or not np.allclose(controls[0,:2], sent, rtol=0., atol=1e-6)):
        return []
    track = (info.get('base_obstruction_search') or {}).get('track_id') or 0
    if track and track not in snapshot.track_ids:
        return []
    until = h[18] + h[16]
    n = min(len(states), 16, 1+math.floor((until-stamp)/dt+1e-8))
    # A brake, reverse, or zero-speed suffix carries no forward guidance.
    for k in range(1, n):
        if controls[k-1,0] <= 0. or states[k,3] <= 0.:
            n = k
            break
    if n < 3 or states[0,3] < -1e-4 or not np.isfinite(states[:n,:4]).all():
        return []
    return [1., goal, reference, stamp, h[18], until, dt, float(track), *states[:n,:4].ravel()]
