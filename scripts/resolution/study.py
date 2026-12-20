"""Offline camera-size comparison on five audited RISE recordings. No driving or control updates."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import platform
import time

import av
import jax
import jax.numpy as jnp
import numpy as np
import optax

from corsa_env import ROOT
from corsa_learning.centerline_teacher import CenterlineTeacher, TRACK_HASH
from corsa_learning.demonstrations import sha256
from corsa_learning.visual_actor import camera_init
from scripts.pace.fit_pace_camera import Pace, profile

SIZES = (32, 64, 96, 128)
TRAIN = ('race02', 'race03', 'race04')
TEST = ('race01', 'dreamer-55')
START, END, GAP = 1600, 3000, 300
STRIDE = 3
BATCH = 32
LOOKAHEAD = 35
PACE = Pace(max_speed_mps=66., lateral_accel_mps2=14.,
            brake_mps2=9.5, acceleration_mps2=9.5, reserve_m=14.)


def split(s):
    """300 m buffers isolate the region even for braking labels looking up to 244 m ahead."""
    return (s < START - GAP) | (s >= END + GAP), (s >= START) & (s < END)


def axes(size):
    """Pixel centers for the game's whole-canvas bilinear resize. Keep only the road crop."""
    def axis(n):
        source = (np.arange(size) + .5) * n / size - .5
        return np.floor(source).astype(int), np.array(source % 1, np.float32)
    x, a = axis(1280)
    y, b = axis(720)
    rows = slice(3*size//16, 9*size//16)
    return x, a[:, None], y[rows, None], b[rows, None, None]


def crop(image, grid):
    x, a, y, b = grid

    def line(row):
        return image[row, x] * (1 - a) + image[row, x + 1] * a

    return np.rint(line(y) * (1 - b) + line(y + 1) * b).astype(np.uint8)


def labels(road, speeds, rows, indices):
    """Return supervised targets. The model sees pixels only."""
    s = np.array([rows[i]['info']['track_s_m'] for i in indices])
    p = np.array([rows[i]['state']['position'] for i in indices])
    x, y, z, w = np.array([rows[i]['state']['quaternion'] for i in indices]).T
    left = np.stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)], axis=-1)
    forward = np.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], axis=-1)
    goal = np.stack([np.interp(s + LOOKAHEAD, road.distance, col, period=road.length)
                     for col in road.positions.T], axis=-1)
    angle = np.degrees(np.arctan2(-((goal - p)*left).sum(-1), ((goal - p)*forward).sum(-1)))
    target = np.interp(s, np.arange(len(speeds)), speeds, period=road.length) * 3.6
    return np.stack([angle, target], axis=-1).astype(np.float32)


def load(directory, name, road, speeds, stride):
    """Only the already released RISE drives are eligible. Verify both log and video."""
    actor = name == 'dreamer-55'
    audit = json.loads((ROOT / f'evidence/pace/{name}-audit.json').read_bytes())
    if actor:
        result, = audit['episodes']
        video = result
        log = directory/'states.json'
        expected = result['files_sha256']['states.json']
    else:
        result, video = audit, audit['video']
        log = directory/'drive.jsonl'
        expected = audit['drive_sha256']
    movie = directory/'native-canvas.mp4'
    if (not result['native_valid_lap'] or sha256(movie) != video['native_video_sha256']
            or sha256(log) != expected):
        raise ValueError(f'Unverified recording or labels for {name}')
    rows = json.loads(log.read_bytes()) if actor else [json.loads(r) for r in log.read_bytes().splitlines()]
    if (len(rows) != video['native_video_frames_verified'] or any(
            row['info']['track_id'] != 'rwanda_official_short' or row['info']['track_split'] != 'train'
            or row['state']['tick'] != 20*i for i, row in enumerate(rows))):
        raise ValueError('Invalid track, split or timestamps')
    valid = np.array([not r['info']['native_out_lap'] for r in rows[:-1]])
    distances = np.array([r['info']['track_s_m'] for r in rows[:-1]])
    known, hidden = split(distances)
    keep = valid & (known if name in TRAIN else known | hidden)
    indices = np.flatnonzero(keep & (np.arange(len(keep)) % stride == 0))
    targets = labels(road, speeds, rows, indices)
    # The audited raw camera is used only to check the 64-pixel reconstruction.
    calibration = None
    if not actor:
        if sha256(directory/'camera.npz') != audit['camera_sha256']:
            raise ValueError('Changed calibration frames')
        with np.load(directory/'camera.npz', allow_pickle=False) as data:
            calibration = data['image'][indices, 12:36]
    inputs = {n: np.empty((len(indices), 3*n//8, n, 3), np.uint8) for n in SIZES}
    grids = {n: axes(n) for n in SIZES}
    k = 0
    with av.open(str(movie)) as handle:
        stream = handle.streams.video[0]
        stream.thread_count = 2
        if (stream.width, stream.height, stream.average_rate, stream.frames) != (1280, 720, 25, len(rows)):
            raise ValueError('Unexpected stream profile')
        for i, frame in enumerate(handle.decode(stream)):
            if frame.pts * frame.time_base != Fraction(i, 25):
                raise ValueError('Inconsistent video clock')
            if k < len(indices) and i == indices[k]:
                image = frame.to_ndarray(format='rgb24')
                for size in SIZES:
                    inputs[size][k] = crop(image, grids[size])
                k += 1
    if i + 1 != len(rows) or k != len(indices):
        raise ValueError('Missing frames')
    meta = dict(video_sha256=video['native_video_sha256'], log_sha256=expected,
                known=int(known[indices].sum()), hidden=int(hidden[indices].sum()))
    if calibration is not None:
        meta['crop_64_rgb_mae'] = float(np.mean(np.abs(inputs[64].astype(np.int16) - calibration)))
    print(name, meta['known'], meta['hidden'], meta.get('crop_64_rgb_mae'), flush=True)
    return inputs, targets, hidden[indices], meta


def features(weights, image):
    """Same trainable shapes as the deployed visual actor at every size."""
    x = image.astype(jnp.float32) / 127.5 - 1
    for i in range(3):
        x = jax.lax.conv_general_dilated(x, weights[f'c{i}'], (2, 2), 'SAME',
                                        dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
        x = jax.nn.silu(x * jax.lax.rsqrt(1e-5 + (x*x).mean(-1, keepdims=True)))
    if x.shape[1:3] != (3, 8):
        x = jax.image.resize(x, (len(x), 3, 8, 24), method='linear')
    x = jax.nn.silu(x.reshape(len(x), -1) @ weights['w0'])
    return jax.nn.silu(x @ weights['w1']) @ weights['w2']


def training(updates):
    opt = optax.adamw(optax.warmup_cosine_decay_schedule(1e-4, .001, min(40, updates//4), updates, 5e-5))

    def loss(weights, images, targets):
        return jnp.mean(jnp.sqrt(.005 + (features(weights, images) - targets)**2))

    @jax.jit
    def update(weights, state, images, targets):
        grads = jax.grad(loss)(weights, images, targets)
        changes, state = opt.update(grads, state, weights)
        return optax.apply_updates(weights, changes), state

    return update, opt.init


@jax.jit
def predict(weights, images):
    batch = jnp.concatenate((images, images[:, :, ::-1]))
    first, mirrored = jnp.split(features(weights, batch), 2)
    return (first + mirrored * jnp.array([-1., 1.])) * .5


def score(y, pred):
    if not len(y) or not np.isfinite(pred).all():
        raise ValueError('Empty or nonfinite comparison')
    mae = np.abs(y - pred).mean(axis=0)
    bends = np.abs(y[:, 0]) >= 5
    if not np.any(bends):
        raise ValueError('No turns in comparison')
    correct = pred[bends, 0] * y[bends, 0] > 0
    return dict(bearing_mae_deg=float(mae[0]), pace_mae_kmh=float(mae[1]),
                bend_sign_accuracy=float(correct.mean()), bends=int(bends.sum()))


def fit(data, size, seed, updates, update, init):
    images = np.concatenate([data[label][0][size] for label in TRAIN])
    targets = np.concatenate([data[label][1] for label in TRAIN])
    center = np.array([0., targets[:, 1].mean()], dtype=np.float32)
    scale = targets.std(axis=0)
    targets = (targets - center) / scale
    weights = jax.device_put(camera_init(seed))
    state = init(weights)
    rng = np.random.default_rng(seed)
    for step in range(updates):
        ix = rng.integers(len(images), size=BATCH)
        x, y = images[ix], targets[ix]
        flip = rng.random(BATCH) < .5
        x[flip] = x[flip, :, ::-1]
        y[flip, 0] *= -1
        weights, state = update(weights, state, jax.device_put(x), jax.device_put(y))
        if step == 0:
            jax.block_until_ready(weights)
            start = time.perf_counter()
    jax.block_until_ready(weights)
    step_ms = (time.perf_counter() - start)*1000/(updates-1)
    # Batch of one, including the mirrored branch. Synchronize each call and exclude JIT.
    sample = jax.device_put(images[:1])
    elapsed = []
    for i in range(105):
        t0 = time.perf_counter()
        jax.block_until_ready(predict(weights, sample))
        if i >= 5:
            elapsed.append(1e3*(time.perf_counter() - t0))
    result = dict(seed=seed, width=size, rgb_bytes=size*size*3, step_ms=step_ms,
                  camera_ms=float(np.median(elapsed)), scores={})
    for label in TEST:
        batch, truth, hidden, _ = data[label]
        pred = np.array(predict(weights, jax.device_put(batch[size]))) * scale + center
        for segment, mask in [('known', ~hidden), ('hidden', hidden)]:
            result['scores'][f'{label}_{segment}'] = score(truth[mask], pred[mask])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--dreamer55', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.out.exists():
        p.error('Use a new JSON path')
    updates, stride, seeds = (8, 15, [367]) if args.smoke else (600, STRIDE, [367, 368, 369])
    road = CenterlineTeacher()
    speeds = profile(road, PACE)
    data = {name: load(args.dreamer55 if name == 'dreamer-55' else args.motion/name,
                       name, road, speeds, stride) for name in TRAIN+TEST}
    baseline = {}
    train_labels = np.concatenate([data[k][1] for k in TRAIN])
    med = np.median(train_labels, axis=0)
    for label in TEST:
        _, truth, hidden, _ = data[label]
        for segment, mask in [('known', ~hidden), ('hidden', hidden)]:
            baseline[f'{label}_{segment}'] = score(truth[mask], np.broadcast_to(med, truth[mask].shape))
    update, init = training(updates)
    reports = []
    for i, seed in enumerate(seeds):
        for size in SIZES[i:] + SIZES[:i]:
            result = fit(data, size, seed, updates, update, init)
            reports.append(result)
            print(seed, size, round(result['step_ms'], 3), round(result['camera_ms'], 3), flush=True)
    report = dict(scope='Offline RISE camera regression only. No actor evaluation or lap claim.',
        script_sha256=sha256(Path(__file__)), platform=platform.machine(), jax=jax.__version__,
        backend=jax.default_backend(), av=av.__version__, numpy=np.__version__, track_sha256=TRACK_HASH,
        smoke=args.smoke, updates=updates, stride=stride, seeds=seeds, batch_size=BATCH,
        train=TRAIN, test=TEST, hidden_m=[START, END], buffer_m=GAP, lookahead_m=LOOKAHEAD,
        constant_training_median=baseline,
        parameters=sum(int(a.size) for a in camera_init(0).values()),
        inputs={k:v[3] for k,v in data.items()}, results=reports)
    with args.out.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
