"""Replay both complete held-out drives per checkpoint from saved evidence.

PYTHONPATH=python:. python scripts/distill/compare.py DRIVES transfer.mp4 [--verify]
DRIVES is the sibling directory of the frozen pair.json. No policy or physics runs.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from corsa_env import ROOT
from scripts.distill.venues import HERE, SPEC
from scripts.evidence.audit_game import audit_frames, audit_records, digest_text, read_json, require
from scripts.pace.overlay import (AMBER, BG, BLUE, FPS, LIME, MUTE, RULE, TEXT,
                                  clock, compose, decode, digest, encode, inputs, text, verify)

PROTOCOL = ROOT / 'docs/protocols/transfer-v4.json'
TRACKS = {'sachsenring_short': 'Sachsenring Short', 'okayama_piper': 'Okayama Piper'}
ROLES = {'baseline': ('Dreamer 55', BLUE), 'student': ('Distilled Dreamer', LIME)}
OUTCOMES = {'off_track', 'collision', 'stalled', 'invalid_progress', 'nonfinite_state',
            'lap_complete', 'invalid_lap_complete', 'time_limit'}
HOLD = 2 * FPS


@dataclass(frozen=True)
class Reading:
    ms: int
    speed: float
    peak: float
    progress: float
    throttle: float
    brake: float
    steer: float


@dataclass(frozen=True)
class Drive:
    video: Path
    frames: tuple[Reading, ...]
    evidence: dict


def readings(records):
    peak = 0.
    for row in records:
        info = row['info']
        speed = row['state']['speed_mps'] * 3.6
        peak = max(peak, speed)
        ticks = info['applied_controls_per_tick']
        # The reset frame precedes the first action. Later frames show the last
        # applied native control, never the action selected for the next step.
        c = ticks[-1] if ticks else dict(throttle=0., brake=0., steer=0.)
        yield Reading(info['native_physics_time_ms'], speed, peak, info['valid_progress_m'],
                      c['throttle'], c['brake'], c['steer'])


def check_pair(pair, declared):
    require(pair['status'] == 'frozen_before_transfer'
            and pair['protocol_sha256'] == digest(PROTOCOL)
            and pair['venues_sha256'] == digest(HERE / 'venues.json')
            and declared['tests'] == list(TRACKS) and declared['policy_roles'] == list(ROLES),
            'The frozen transfer contract has changed')
    baseline = pair['learners']['baseline']['checkpoint_sha256']
    student = pair['learners']['student']['checkpoint_sha256']
    require(baseline == declared['frozen_baseline_sha256']
            and digest_text(student) and baseline != student,
            'Invalid baseline or identical checkpoints')


def load_drive(root, role, track, pair, frozen_sha, declared):
    run = root / f'{role}-{track}'
    folder = run / 'episode-000'
    summary = read_json(run / 'evaluation.json')
    result = read_json(folder / 'result.json')
    freeze = read_json(run / 'frozen-test-protocol.json')
    learner = pair['learners'][role]
    require(freeze == dict(record=pair, declared_protocol=declared, role=role, sha256=frozen_sha)
            and frozen_sha == summary['frozen_test_protocol_sha256'] == result['frozen_test_protocol_sha256']
            and summary['evaluation_source'] == pair['evaluation_source']
            and all(summary[k] == learner[k] for k in ('checkpoint_sha256', 'checkpoint_id')),
            'Run does not match its frozen checkpoint and protocol')
    venue = SPEC['tracks'][track]
    app = summary['heldout_app_source']
    require(app['base_commit'] == SPEC['source_commit'] and app['files_sha256'] == SPEC['files_sha256']
            and app['role'] == venue['role'] == 'test' and app['track_profile']['layout_id'] == track
            and app['length_m'] == venue['length_m'], 'Wrong test app or venue')
    require(summary['evaluation'] == [result] and result['track_id'] == track
            and summary['backend'] == 'game' and summary['teacher_enabled'] is False
            and summary['training_writes'] is False and summary['checkpoint_unchanged'] is True
            and result['fixed_start'] is True and result['seed'] == declared['settings']['seed']
            and summary['initial_speed_mps'] == declared['settings']['initial_speed_mps']
            and result['action_readout'] == declared['settings']['action_readout'],
            'Expected one fixed-start evaluation with frozen weights')
    records = read_json(folder / 'states.json')
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
        require(np.all(data['reward'] == 0), 'Unexpected test rewards')
        outcome = audit_records(records, data['action'])
        capture = audit_frames(folder, records, data['image'])
    final = records[-1]['info']
    require(result['final_info'] == final and outcome['track_id'] == track
            and final['track_length_m'] == venue['length_m'] and final['track_split'] == 'test'
            and result['steps'] == outcome['actions'] and result['valid_lap'] == outcome['native_valid_lap']
            and outcome['termination_reason'] in OUTCOMES, 'Run and retained trace disagree')
    frames = tuple(readings(records))
    return Drive(folder / 'native-canvas.mp4', frames, dict(
        role=role, driver=ROLES[role][0], checkpoint_sha256=summary['checkpoint_sha256'],
        evaluation_sha256=digest(run / 'evaluation.json'), states_sha256=digest(folder / 'states.json'),
        capture_index_sha256=digest(folder / 'native-canvas-frames.jsonl'), **capture,
        frames=len(frames), end_time_ms=frames[-1].ms, peak_kmh=frames[-1].peak,
        on_road_progress_m=frames[-1].progress, reason=outcome['termination_reason'],
        valid_lap=result['valid_lap'], lap_ms=outcome['native_lap_ms'] if result['valid_lap'] else None))


def panel(track, pair, i):
    pic = Image.new('RGB', (1280, 360), BG)
    d = ImageDraw.Draw(pic)
    number = list(TRACKS).index(track) + 1
    text(d, 24, 28, f'{number:02} / {len(TRACKS):02}', 18, MUTE)
    text(d, 116, 28, TRACKS[track], 27)
    text(d, 1256, 28, 'LibreCorsa   /   LC26     •     Unseen tracks     •     1× sim time', 20, MUTE, 'rm')
    d.line((0, 55, 1279, 55), RULE, 2)
    for x, drive in zip((0, 640), pair, strict=True):
        name, color = ROLES[drive.evidence['role']]
        end = len(drive.frames) - 1
        frame = drive.frames[min(i, end)]
        stopped = i >= end
        reason = drive.evidence['reason'].replace('_', ' ')
        status = f'Stopped · {reason}' if stopped else 'Driving'
        text(d, x+24, 83, name, 28, color, limit=292)
        text(d, x+616, 83, status, 22, AMBER if stopped else TEXT, 'rm', limit=280)
        d.rectangle((x, 112, x+639, 115), fill=color)
        text(d, x+24, 161, f'{frame.speed:.1f}', 48)
        text(d, x+230, 166, 'km/h', 22, MUTE, 'rm')
        text(d, x+24, 207, f'Peak   {frame.peak:.1f} km/h', 21, MUTE)
        inputs(d, x+278, 150, frame)
        d.line((x+24, 246, x+616, 246), RULE, 2)
        text(d, x+24, 278, 'Elapsed', 18, MUTE)
        text(d, x+113, 278, clock(frame.ms), 24)
        text(d, x+282, 278, 'On-road progress', 18, MUTE)
        text(d, x+616, 278, f'{frame.progress:,.1f} m', 25, color, 'rm')
    for y, bottom in ((56, 111), (116, 306)):
        d.line((640, y, 640, bottom), RULE, 2)
    d.line((0, 307, 1279, 307), RULE, 2)
    text(d, 24, 333, 'Trained on RISE Short    /    One start per driver', 19, MUTE)
    text(d, 1256, 333, 'Time and progress start at reset. Stopped views hold the final frame.', 18, TEXT, 'rm')
    return pic


def chapter_frames(pair):
    return max(len(drive.frames) for drive in pair) + HOLD


def render(chapters):
    for track, pair in chapters.items():
        streams = [decode(d, 0, len(d.frames)) for d in pair]
        cameras = [None, None]
        for i in range(chapter_frames(pair)):
            for j, drive in enumerate(pair):
                if i < len(drive.frames):
                    cameras[j] = next(streams[j]).reformat(width=640, height=360)
            yield compose(cameras, panel(track, pair, i), 116)


def compare(root, output, verify_only=False):
    if output.suffix.lower() != '.mp4':
        raise ValueError('Specify a .mp4 target')
    sidecar = output.with_suffix('.json')
    if not verify_only and (output.exists() or sidecar.exists()):
        raise FileExistsError('Use --verify to check an existing comparison')
    declared = read_json(PROTOCOL)
    pair = read_json(root.parent / 'pair.json')
    frozen_sha = digest(root.parent / 'pair.json')
    check_pair(pair, declared)
    chapters = {}
    entries = []
    count = 0
    for track, name in TRACKS.items():
        drives = tuple(load_drive(root, role, track, pair, frozen_sha, declared) for role in ROLES)
        chapters[track] = drives
        length = chapter_frames(drives)
        entries.append(dict(track_id=track, title=name, length_m=SPEC['tracks'][track]['length_m'],
                            start_frame=count, end_exclusive=count+length,
                            sources=[dict(**d.evidence, held_frames=length-len(d.frames)) for d in drives]))
        count += length
    if not verify_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        encode(output, render(chapters))
    checks = verify(output, render(chapters), count, comparison=True)
    report = dict(output_sha256=digest(output), fps=FPS, frames=count, duration_s=count/FPS,
                  frozen_test_protocol_sha256=frozen_sha, physics_reexecuted=False,
                  timing='1x simulator time from reset. Hold the last frame to the end of each chapter.',
                  controls='Last applied tick per observation. Neutral at reset.',
                  progress='On-road progress from reset including approach.',
                  chapters=entries, verification=checks)
    if verify_only:
        require(read_json(sidecar) == report, 'Comparison sidecar differs from the evidence')
    else:
        sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('drives', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    report = compare(args.drives, args.output, args.verify)
    print(report['output_sha256'], report['verification'])
