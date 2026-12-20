"""Distill the motion teacher's speed and steering into a camera estimator.

Track progress only aligns TRAIN sidecars with slower recovery examples.
The fit exports convolutional weights and no lookup table or route geometry.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from corsa_env.game import GameEnv
from corsa_learning.common import source_provenance, write_json
from corsa_learning.demonstrations import dataset_episodes, sha256
from corsa_learning.centerline_teacher import CenterlineTeacher, TRACK_HASH
from scripts.pace.fit_pace_camera import Pace, profile, labels, train
from scripts.distill.fit_world import load_motion


def measured_speed(rows, data, length):
    """Match each verified image to timing-line progress during TRAIN only."""
    if (len(rows) != len(data['image']) or any(
            row['info']['track_id'] != 'rwanda_official_short'
            or row['info']['track_split'] != 'train'
            or row['info']['mode'] != 'agent'
            or row['info']['teacher_enabled'] is not False
            for row in rows)):
        raise ValueError('Unexpected circuit, split, or control mode')
    s = np.array([r['info']['track_s_m'] for r in rows[:-1]])
    timed = np.array([not r['info']['native_out_lap'] for r in rows[:-1]])
    if (s[timed][0] > 5 or s[timed][-1] < length - 5 or
            np.any(np.diff(s[timed]) <= 0)):
        raise ValueError('Incomplete timed motion profile')
    v = data['proprio'][:-1, 0]
    return np.interp(np.arange(length), s[timed], v[timed], period=length), s


def envelope(road, profiles, cfg, fraction):
    """Transfer speed by distance, reserve grip, and bound braking and acceleration."""
    measured = np.median(profiles, axis=0)
    bounded = np.clip(fraction * measured, 13, cfg.max_speed_mps)
    # The teacher apex uses a racing line. A student can need a tighter turn.
    speed = np.minimum(bounded, profile(road, cfg))
    for step, rate in [(1, cfg.brake_mps2), (-1, cfg.acceleration_mps2)]:
        for _ in range(len(speed)):
            candidate = np.minimum(speed, np.sqrt(np.roll(speed, -step)**2 + 2 * rate))
            if np.array_equal(speed, candidate):
                break
            speed = candidate
    return speed


def inverse_steer(action, motion):
    """Invert the offline steering model to recover a teacher curvature label."""
    v, yaw = motion.T
    angle = np.deg2rad(270 / 14) * action[:, 0] + 1.7 * yaw / np.maximum(v, 10.)
    gain = .001 * v**2 + 1.7
    curvature = angle / (gain + 3.4)
    for _ in range(3):
        curvature -= (np.arctan(3.4*curvature) + gain*curvature - angle) / (
            gain + 3.4 / (1 + (3.4*curvature)**2))
    return curvature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=9500)
    parser.add_argument('--seed', type=int, default=367)
    parser.add_argument('--fraction', type=float, default=.84)
    parser.add_argument('--ceiling', type=float, default=66.)
    parser.add_argument('--lateral', type=float, default=14., help='Corner speed label, m/s²')
    parser.add_argument('--braking', type=float, default=9.5, help='Braking envelope, m/s²')
    parser.add_argument('--acceleration', type=float, default=9.5, help='Acceleration envelope, m/s²')
    parser.add_argument('--reserve', type=float, default=14., help='Earlier braking allowance in metres')
    parser.add_argument('--lookahead', type=float, default=.4)
    args = parser.parse_args()
    if not .5 <= args.fraction <= 1 or args.updates < 4:
        parser.error('Invalid speed fraction or updates')
    cfg = Pace(max_speed_mps=args.ceiling, lateral_accel_mps2=args.lateral,
               brake_mps2=args.braking, acceleration_mps2=args.acceleration,
               reserve_m=args.reserve, lookahead_s=args.lookahead)
    args.output.mkdir(parents=True, exist_ok=False)
    road = CenterlineTeacher()
    episodes, imports = load_motion(args.motion)
    profiles, distance = [], []
    for ep, meta in zip(episodes, imports, strict=True):
        path = args.logs / Path(meta['file']).stem / 'drive.jsonl'
        if sha256(path) != meta['drive_sha256']:
            raise ValueError('Changed teacher progress sidecar')
        rows = [json.loads(x) for x in path.read_bytes().splitlines()]
        p, d = measured_speed(rows, ep.data, road.length)
        profiles.append(p)
        distance.append(d)
    speeds = envelope(road, profiles, cfg, args.fraction)
    print('Teacher speed km/h', 3.6*np.percentile(speeds, [0,25,50,75,100]), flush=True)
    images, target, datasets = [], [], []
    for directory in args.dataset:
        manifest = directory / 'dataset.json'
        digest = sha256(manifest)
        if digest in datasets:
            raise ValueError('Duplicate camera dataset')
        datasets.append(digest)
        for meta, data in dataset_episodes(directory, GameEnv().obs_space):
            target.append(labels(directory, meta, road, cfg, speeds))
            images.append(data['image'][:-1, 12:36].copy())
        if digest != sha256(manifest):
            raise ValueError('Changed camera dataset')
    for ep, s in zip(episodes, distance, strict=True):
        curve = inverse_steer(ep.data['action'][:-1], ep.data['proprio'][:-1])
        speed = np.interp(s, np.arange(len(speeds)), speeds, period=road.length)
        target.append(np.stack([100 * curve, speed - 20], axis=-1).astype(np.float32))
        images.append(ep.data['image'][:-1, 12:36].copy())
    weights, metrics = train(np.concatenate(images), np.concatenate(target), cfg, args.updates, args.seed)
    path = args.output/'camera.npz'
    np.savez(path, **weights)
    write_json(args.output/'camera.json', {
        'source': source_provenance(), 'training_script_sha256': sha256(__file__),
        'training_track': 'rwanda_official_short', 'track_sha256': TRACK_HASH,
        'dataset_manifest_sha256': datasets, 'images': sum(map(len, images)),
        'motion_sha256': [m['sha256'] for m in imports],
        'motion_targets': '100 times curvature recovered from steering, yaw and speed',
        'reference_targets': '100 times pursuit curvature for recovery',
        'speed_targets': 'Median timed teacher speed times fraction, constrained by corner, braking and acceleration bounds',
        'speed_fraction': args.fraction,
        'speed_percentiles_mps_0_25_50_75_100': np.percentile(speeds,[0,25,50,75,100]).tolist(),
        'profile': asdict(cfg), 'camera_input': 'rows 12:36 of original image',
        'actor_controls_supplied': False, 'inference_inputs': ['image'],
        'camera_updates': args.updates, 'seed': args.seed, 'camera_sha256': sha256(path),
        'metrics': metrics})


if __name__ == '__main__':
    main()
