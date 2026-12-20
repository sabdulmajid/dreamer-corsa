"""Compare audited LC26 attempts at Savanna and South Hairpin. Replay only.

PYTHONPATH=python:. python scripts/limit/corner.py RUNS corner.mp4 [--verify]
RUNS contains pace5-{a,b,c}/run with audit.json and train-evaluation/episode-000.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from PIL import Image, ImageDraw

from corsa_env import ROOT
from scripts.pace.overlay import (BG, BLUE, FPS, LIME, MUTE, RED, RULE, TEXT, WIDTH,
                                  Drive, compose, decode, digest, encode, inputs, load_drive, text, verify)

START, T6, T7 = 3050, 3381, 3427
STATIONS = (3200, T6, 3400, 3420, T7)
HALF_WIDTH = 6.0
HOLD = 2*FPS


def read(path):
    return json.loads(path.read_bytes())


def check_road():
    track = ROOT/'vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json'
    if digest(track) != read(ROOT/'evidence/pace/race04-audit.json')['track_sha256']:
        raise ValueError('Expected the original RISE training track')
    road = read(track)
    if ([r['sApprox'] for r in road['turns'][5:7]] != [T6,T7]
            or {r['w'] for r in road['samples'] if 3000 <= r['s'] <= 3700} != {HALF_WIDTH*2}):
        raise ValueError('Different curve or width')


def first(frames, station):
    """First 25 Hz sample at or beyond the station on the timed section."""
    for frame in frames:
        if frame.ms is not None and frame.distance >= station:
            return frame.index
    raise ValueError(f'Attempt did not reach {station} m')


@dataclass(frozen=True)
class Trace:
    name: str
    drive: Drive
    start: int
    offsets: list
    off_ms: list
    evidence: dict

    def reading(self, frame):
        return dict(frame=frame.index, track_m=round(frame.distance, 3), speed_kmh=round(frame.speed, 2),
                    throttle_pct=round(100*frame.throttle, 1), brake_pct=round(100*frame.brake, 1),
                    steering_pct=round(100*frame.steer, 1), lateral_m=round(self.offsets[frame.index], 3),
                    center_margin_m=round(HALF_WIDTH-abs(self.offsets[frame.index]), 3),
                    off_track_ms=self.off_ms[frame.index])

    def report(self):
        frames = self.drive.frames
        stations = {str(s):self.reading(frames[first(frames,s)]) for s in STATIONS}
        departure = next((self.reading(f) for f in frames if self.off_ms[f.index]), None)
        return dict(**self.evidence, start=self.reading(frames[self.start]), stations=stations,
                    first_recorded_departure=departure, termination=self.drive.reason,
                    native_clean_lap=self.drive.valid, final_frame=len(frames)-1)


def load(root, name):
    path = root/f'pace5-{name}/run'
    episode = path/'train-evaluation/episode-000'
    evaluation = episode.parent/'evaluation.json'
    audit = read(path/'audit.json')
    replay = read(path/'policy-replay-audit.json')
    result, run = read(episode/'result.json'), read(evaluation)
    source = read(ROOT/'evidence/limit/training.json')['learners'][name]
    lap, = audit['episodes']
    if (not audit['trace_integrity_passed'] or not audit['source_artifacts_verified']
            or not audit['current_fidelity_verified'] or digest(evaluation) != audit['evaluation_sha256']
            or not replay['all_recorded_outputs_exact'] or not replay['exact_reproduction_passed']
            or audit['training_run_sha256'] != source['training_run_sha256']
            or any(x['checkpoint_sha256'] != source['checkpoint_sha256'] for x in (audit, replay, run))
            or run['backend'] != 'game' or run['teacher_enabled'] is not False
            or run['training_writes'] is not False or run['evaluation'] != [result]
            or not result['fixed_start'] or result['policy_seed'] != 1 or result['action_readout'] != 'mean'):
        raise ValueError('Unverified driver or settings')
    for key in ('states.json','result.json','native-canvas-frames.jsonl'):
        if digest(episode/key) != lap['files_sha256'][key]:
            raise ValueError(f'Changed recording file {key}')
    drive = load_drive(episode)
    if (drive.video_sha != lap['native_video_sha256'] or drive.checkpoint != source['checkpoint_sha256']
            or drive.reason != lap['termination_reason'] or drive.valid != lap['native_valid_lap']
            or len(drive.frames) != lap['native_video_frames_verified']):
        raise ValueError('Original video or outcome mismatch')
    rows = read(episode/'states.json')
    if rows[-1]['info'] != result['final_info'] or any(
            x['info']['teacher_recommendations_allowed'] or x['info']['auto_recovery_enabled'] for x in rows):
        raise ValueError('Unexpected controller or ending')
    offsets = [x['info']['lateral_offset_m'] for x in rows]
    times = [round(1000*x['info']['off_track_time_s']) for x in rows]
    evidence = dict(audit_sha256=digest(path/'audit.json'), checkpoint_sha256=drive.checkpoint,
                    video_sha256=drive.video_sha, states_sha256=drive.log_sha,
                    policy_replay_sha256=digest(path/'policy-replay-audit.json'))
    return Trace(name.upper(), drive, first(drive.frames, START), offsets, times, evidence)


def panel(traces, i):
    pic = Image.new('RGB', (WIDTH, 360), BG)
    d = ImageDraw.Draw(pic)
    text(d, 24, 28, 'RISE Short    /    T6 Savanna    →    T7 South Hairpin', 23)
    text(d, 1256, 28, 'LibreCorsa   •   LC26    /    1× from 3,050 m', 20, MUTE, 'rm')
    d.line((0,55,1279,55), RULE, 2)
    for x, trace, color in zip((0,640), traces, (BLUE,LIME), strict=True):
        frames = trace.drive.frames
        index = min(trace.start+i, len(frames)-1)
        f = frames[index]
        offset = trace.offsets[index]
        margin = HALF_WIDTH - abs(offset)
        outside = trace.off_ms[index] > 0
        held = index == len(frames)-1
        status = 'Stopped · off track' if held else ('Off track' if outside else 'Driving')
        text(d, x+24, 84, f'Pace {trace.name}', 27, color)
        text(d, x+162, 85, trace.drive.checkpoint[:10], 16, MUTE)
        text(d, x+616, 84, status, 22, RED if outside else TEXT, 'rm')
        d.rectangle((x,112,x+639,115), fill=color)
        text(d, x+24, 160, f'{f.speed:.1f}', 44)
        text(d, x+229, 165, 'km/h', 20, MUTE, 'rm')
        text(d, x+24, 210, f'{f.distance:,.1f} m', 25, color)
        inputs(d, x+278, 150, f)
        d.line((x+24,244,x+616,244), RULE, 2)
        text(d, x+24, 277, 'Road margin', 18, MUTE)
        text(d, x+241, 277, f'{margin:+.2f} m', 22, RED if margin < 0 else TEXT, 'rm')
        # Show centre position on a 12 m road. The camera looks toward positive travel.
        mid = x+446
        d.rounded_rectangle((mid-96,267,mid+96,287),5, RULE)
        for edge in (-96,96):
            d.line((mid+edge,264,mid+edge,290),MUTE,2)
        d.line((mid,269,mid,285),MUTE,1)
        pos = mid + round(offset*16)
        d.ellipse((pos-8,269,pos+8,285),fill=RED if margin < 0 else color)
    d.line((640,116,640,306),RULE,2)
    d.line((0,306,1279,306),RULE,2)
    text(d, 24, 333, 'Margin from car center to road edge. Negative means outside.', 18, MUTE)
    text(d, 1256, 333, 'Stopped views hold their last frame.', 18, TEXT, 'rm')
    return pic


def render(traces, count):
    cameras = [None, None]
    streams = [decode(t.drive,t.start,min(count,len(t.drive.frames)-t.start)) for t in traces]
    for i in range(count):
        for j,t in enumerate(traces):
            if t.start+i < len(t.drive.frames):
                cameras[j] = next(streams[j]).reformat(width=640,height=360)
        yield compose(cameras, panel(traces,i), 116)


def compare(root, output, verify_only=False):
    side = output.with_suffix('.json')
    if output.suffix != '.mp4' or (not verify_only and (output.exists() or side.exists())):
        raise ValueError('Use an unused .mp4 path for the first run')
    check_road()
    runs = {name:load(root,name) for name in 'abc'}
    pair = runs['a'], runs['c']
    if any(runs[n].drive.reason != 'off_track' for n in 'bc'):
        raise ValueError('Expected the recorded B and C departures')
    count = len(pair[1].drive.frames) - pair[1].start + HOLD
    for t in pair:
        if not (0 <= max(0, count-(len(t.drive.frames)-t.start)) <= HOLD
                and all(3000 < f.distance < 3700 for f in t.drive.frames[t.start:t.start+count])):
            raise ValueError('Cannot compare this passage in the specified window')
    report = dict(kind='Recorded LC26 RISE training drives. No simulation or model update.',
        fps=FPS, frames=count, duration_s=count/FPS, on_screen=['A','C'], c_held_seconds=HOLD/FPS,
        timing='First 25 Hz observation at or beyond 3050 m. Play both at 1x. Hold the last image when stopped.',
        measurements='First sample at or past each marker. Pedals and right-positive steering use '
            'the last applied tick of the 40 ms block. Distance follows the centerline. '
            'Margin = 6 m minus absolute lateral offset of car center. Negative values mean outside.',
        limits='This margin ignores vehicle width and wheel contacts. The game also checks its own off-track flag. '
            'It invalidates the lap on departure and stops after 400 ms continuously outside. '
            'Each reading is one sample. The three attempts cannot isolate a cause.',
        runs={t.name:t.report() for t in runs.values()})
    if not verify_only:
        encode(output, render(pair,count))
    report.update(output_sha256=digest(output), verification=verify(output,render(pair,count),count,True))
    if verify_only:
        if read(side) != report:
            raise ValueError('Comparison record does not match the source recordings')
    else:
        with side.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    print('Verified', report['frames'], 'frames', report['output_sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    compare(a.runs, a.output, a.verify)
