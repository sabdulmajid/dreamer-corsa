"""Fit a mirror-symmetric camera on verified TRAIN transitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from scripts.transfer6.camera import centers

DATA = {
    'dc_arc_b929ad63d39b0c50': 'df8df0afb90627d89060a59d2f06a457181b879bd83fb8a6619b77d586ae2a5c',
    'dc_arc_fce3902a4cd7464d': 'f7fe1e6050cf803d81306e9fecd3c0526b139f1076d12a06f5e08d519d111018',
}


def sample(course, episode, fresh=False):
    from scripts.variants.archive import validate_source, arrays
    summary = json.loads((episode/'summary.json').read_text())
    validate_source(course, summary)
    audit = json.loads((episode/'audit.json').read_text())
    sha = hashlib.sha256((episode/'data.npz').read_bytes()).hexdigest()
    if course.name not in DATA or audit['split']!='train' or audit['track_id']!=course.name:
        raise ValueError('Unregistered source')
    if sha!=audit['data_sha256'] or (not fresh and sha!=DATA[course.name]):
        raise ValueError('Unexpected data. Fresh collections must use --fresh.')
    original = arrays(episode/'observations.jsonl', summary['transitions'])
    with np.load(episode/'data.npz', allow_pickle=False) as data:
        if not all(np.array_equal(data[key], value) for key,value in original.items()):
            raise ValueError('Labels and observations differ')
        x = centers(data['image'][:-1])
        v = data['proprio'][:-1, 0]
    cmd = ['node_modules/node/bin/node', '--import', 'tsx', Path(__file__).with_name('labels.ts'),
           course, episode]
    env = dict(os.environ, TSX_TSCONFIG_PATH='packages/sim-runner/tsconfig.json')
    y = np.array(json.loads(subprocess.check_output(cmd, env=env)))
    if len(x)!=len(y) or not np.isfinite(y).all():
        raise ValueError('Missing or invalid curvature label')
    return x, y, v, sha


def fit(x, y, v):
    # The zero intercept enforces a sign reversal when the camera is mirrored.
    # Shrink noisy row coefficients toward a simple middle-depth projection.
    prior = np.array([.1, .16, .08])
    ridge = 5*len(y)
    gains = np.linalg.solve(x.T@x + np.eye(3)*ridge, x.T@y + ridge*prior)
    return dict(gains=gains.tolist(), cruise=round(float(np.median(v))+5, 2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('courses', type=Path)
    parser.add_argument('episodes', nargs=2, type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fresh', action='store_true', help='Fit on a new capture of the same training parents')
    args = parser.parse_args()
    batches = [sample(args.courses/key, episode, args.fresh) for key, episode in zip(DATA, args.episodes)]
    x, y, v = [np.concatenate(a) for a in list(zip(*batches))[:3]]
    result = fit(x, y, v)
    result['training'] = {k:sha for k, (*_,sha) in zip(DATA,batches)}
    report = {}
    for key, (x,y,v,sha) in zip(DATA,batches):
        report[key] = dict(transitions=len(y), data_sha256=sha,
            median_speed_mps=round(float(np.median(v)),3),
            mean_absolute_error_per_m=round(float(np.mean(np.abs(x@result['gains']-y)))/100,6))
    with args.output.with_suffix('.training.json').open('x') as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
    print(report)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(result)
