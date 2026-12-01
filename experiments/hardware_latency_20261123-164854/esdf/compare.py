"""Compare the selected ESDF implementation on the Jetson and x86 hosts."""
import json
import sys
from pathlib import Path
from statistics import median

VARIANT = 'float32_scratch'
METRICS = ('compute_ms', 'submit_wait_ms')


def read_json(path):
    return json.loads(path.read_text())


def read_samples(run):
    rows = [r for r in read_json(run / 'all_rows.json')
            if r['variant'] == VARIANT and not r['warmup']]
    samples = {(r['round'], r['frame']): r for r in rows}
    assert len(samples) == len(rows) == 110
    return samples


def percentile95(values):
    values = sorted(values)
    index = 0.95 * (len(values) - 1)
    lo = int(index)
    return values[lo] + (index - lo) * (values[min(lo + 1, len(values) - 1)] - values[lo])


def timing_table(old, new, ids):
    summary = {}
    for metric in METRICS:
        a = [old[k][metric] for k in ids]
        b = [new[k][metric] for k in ids]
        for label, aggregate in [('median', median), ('p95', percentile95)]:
            x, y = aggregate(a), aggregate(b)
            summary[metric + '_' + label] = {
                'jetson_ms': x, 'intel_ms': y, 'reduction_ms': x - y,
                'reduction_percent': 100 * (x - y) / x, 'speedup': x / y}
    return {'samples_per_host': len(ids), **summary}


def digests(run):
    result = {}
    for batch in read_json(run / 'comparisons.json'):
        for frame in batch['frames']:
            assert frame['mismatch_count'] == 0 and frame['nonfinite_count'] == 0
            result[batch['round'], frame['frame']] = frame['sha256'][VARIANT]
    assert len(result) == 132
    return result


def compare(old_dir, new_dir):
    old, new = map(read_samples, (old_dir, new_dir))
    assert old.keys() == new.keys()
    for key in old:
        for field in ('round', 'frame', 'order', 'threads', 'group', 'voxels', 'repeat'):
            assert old[key][field] == new[key][field], (field, key)
    a, b = map(digests, (old_dir, new_dir))
    assert a.keys() == b.keys()
    mismatch = [key for key in a if a[key] != b[key]]
    real = [key for key in new if new[key]['group'] == 'real_crop']
    by_frame = {name: timing_table(old, new, [key for key in new if key[1] == name])
                for name in sorted({key[1] for key in new})}
    return {
        'implementation': VARIANT, 'threads': 3, 'measured_rounds': 5,
        'warmup_rounds_excluded': 1, 'scope': 'ESDF worker only; file I/O is outside timers',
        'raw_distance_fields_checked_cross_host_including_warmup': len(a),
        'raw_distance_sha256_mismatches': mismatch,
        'real_crop_pooled': timing_table(old, new, real),
        'real_crop_frame_median_reduction_percent': median(
            by_frame[key]['compute_ms_median']['reduction_percent'] for key in {k[1] for k in real}),
        'per_frame': by_frame}


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
