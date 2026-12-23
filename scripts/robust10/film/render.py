"""Render a matched camera event from three private, scored driver logs."""
import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess

import av
import numpy as np
from PIL import Image

from scripts.robust10.film.layout import Layout, SIZE, X, Y
from scripts.robust10.sensor import Faults
from scripts.robust10.verify import (
    FREEZE, PLAN, REPORT, ROOT, audit_trace, check, check_attempt, digest, key,
    read, schedules, verify_freeze,
)
from scripts.showcase.mux import mux


def capture(mode, log, prefix, start, end, arm):
    local = ROOT / 'node_modules/node/bin/node'
    subprocess.run([local if local.exists() else 'node', '--import', 'tsx',
                    Path(__file__).with_name('capture.mjs'), mode, log, prefix,
                    str(start), str(end), arm], check=True, cwd=ROOT,
                   env=dict(os.environ, TSX_TSCONFIG_PATH=str(ROOT / 'packages/sim-runner/tsconfig.json')))


def prepare(trial, source, out, plan, events, end):
    """Keep only the state and minimum information required for motion and audio."""
    audit_trace(source, trial, plan, events)
    log = out / (trial['arm']+'.jsonl')
    with gzip.open(source, 'rt') as rows, log.open('x') as dest:
        for i, line in enumerate(rows):
            if i == end:
                break
            row = json.loads(line)
            row['info'] = {k: row['info'][k] for k in
                           ('seed', 'vehicle', 'track_id', 'teacher_enabled', 'ai_autopilot')}
            print(json.dumps(row, separators=(',', ':')), file=dest)
    return log


def frames(files, out, trial, events, start, end):
    """The last observation has no command. Hold it and suppress telemetry."""
    path = out / trial['arm']
    clip = files.enter_context(av.open(str(path.with_suffix('.mp4'))))
    inputs = np.fromfile(path.with_suffix('.rgb'), np.uint8).reshape((-1, 64, 64, 3))
    first, stop = min(start, trial['actions']), min(trial['actions']+1, end)
    check(len(inputs) == stop-first == clip.streams.video[0].frames, 'Lane frame count')
    rows = path.with_suffix('.jsonl').read_text().splitlines()
    faults = Faults(events)
    for i, (frame, image) in enumerate(zip(clip.decode(video=0), inputs, strict=True), first):
        check(frame.pts*frame.time_base*25 == i-first, 'Lane clock')
        row, clean = json.loads(rows[i]), frame.to_image()
        if i == trial['actions']:
            for _ in range(max(start, i), end):
                yield trial, row, clean, None
            return
        inp, fault = faults.apply(i, image)
        check(row['fault'] == fault, 'Fault replay differs')
        yield trial, row, clean, inp


def signature(img):
    return np.asarray(img.convert('L').resize((64, 36)), dtype=np.int16)


def edit(out, trials, events, event, start, end, sound):
    cmd = ['ffmpeg', '-n', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '1920x1080', '-r', '25', '-i', 'pipe:0', '-c:v', 'libx264', '-threads',
           '4', '-crf', '17', '-preset', 'fast', '-pix_fmt', 'yuv420p', out / 'silent.mp4']
    expected = []
    with ExitStack() as files, subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        lanes = [frames(files, out, t, events, start, end) for t in trials]
        for i in range(start, end):
            tile = Layout(trials[0]['fit_seed'], trials[0]['case'], event, start, end, sound)
            expected.append([])
            for col, lane in enumerate(lanes):
                args = next(lane)
                tile.pane(col, *args)
                expected[-1].append(signature(args[2]))
            tile.timeline(i)
            writer.stdin.write(tile.image.tobytes())
    check(writer.returncode == 0, 'Cannot encode film')
    return expected


def verify_edit(out, expected, poster):
    """Decode the delivery file. Compare all panels to the source at each timestamp."""
    errors = []
    with av.open(str(out / 'camera-faults.mp4')) as clip:
        for i, (frame, sources) in enumerate(zip(clip.decode(video=0), expected, strict=True)):
            check(frame.pts*frame.time_base*25 == i, 'Final frame clock')
            img = frame.to_image()
            check(img.size == SIZE, 'Output dimensions')
            if i == poster:
                img.resize((1280, 720), Image.Resampling.LANCZOS).save(out / 'poster.png')
            for x, source in zip(X, sources, strict=True):
                pane = img.crop((x, Y, x+608, Y+342))
                errors.append(float(abs(signature(pane)-source).mean()))
    check(max(errors) < 3, 'Final pane differs from source')
    return dict(checked_panes=len(errors), max_mean_luma_error=max(errors),
                poster_frame=poster, poster_sha256=digest(out / 'poster.png'))


def run(args):
    plan, freeze = read(PLAN), read(FREEZE)
    verify_freeze(plan, freeze)
    events = schedules(plan)[args.case]
    event = events[args.event-1]
    start = event['start'] - args.before
    end = start + args.frames
    check(start > 0 and args.before >= 1 and event['start']+event['steps'] < end, 'Event outside clip')
    overlap = [e for e in events if e['start'] < end and e['start']+e['steps'] > start]
    check(overlap == [event], 'Choose a clip with a single event')
    trials, paths = [], []
    for arm in (args.third, 'fallback', 'memory'):
        path = args.trials / f'{args.seed}-{args.case}-{arm}'
        t = read(path / 'result.json')
        check(key(t) == (args.seed, args.case, arm), 'Wrong trial')
        check_attempt(t, plan, freeze, events)
        if REPORT.exists():
            check(t in read(REPORT)['attempts'], 'Trial differs from published results')
        check(arm == args.third or t['actions'] > event['start'], 'Selected run ended too early')
        trials.append(t)
        paths.append(path / 'trace.jsonl.gz')
    check(len({t['renderer'] for t in trials}) == 1, 'Mismatched GPU')
    sound = next((t['arm'] for t in reversed(trials[1:]) if t['actions'] >= end), None)
    check(sound, 'Use an interval with uninterrupted engine sound')
    out = args.out.resolve()
    out.mkdir(parents=True)
    logs = [prepare(t, p, out, plan, events, end) for t, p in zip(trials, paths, strict=True)]
    panes = []
    for t, log in zip(trials, logs, strict=True):
        arm, stop = t['arm'], min(end, t['actions']+1)
        capture('video', log, out / arm, min(start, t['actions']), stop, arm)
        panes.append(dict(arm=arm, trace_sha256=t['trace_sha256'], actions=t['actions'],
                          termination_reason=t['termination_reason'], **read(out / (arm+'.json'))))
    expected = edit(out, trials, events, event, start, end, sound)
    capture('sound', out / (sound+'.jsonl'), out / 'silent', start, end, sound)
    film = mux(out / 'silent.mp4', out / 'silent.m4a', out / 'camera-faults.mp4')
    check(film['frames'] == args.frames and film['replay']['silent_tail_s'] == 0, 'Film duration')
    review = verify_edit(out, expected, args.before + event['steps']//2)
    report = dict(fit_seed=args.seed, case=args.case, event=event, start=start, end=end, sound=sound,
                  control_hz=25, plan_sha256=digest(PLAN), game_commit=plan['game_commit'],
                  panes=panes, film=film, **review)
    (out / 'film.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(film['sha256'], out / 'camera-faults.mp4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=367)
    parser.add_argument('--case', type=int, choices=range(1, 11), required=True)
    parser.add_argument('--event', type=int, choices=range(1, 5), required=True)
    parser.add_argument('--before', type=int, default=55, help='Number of frames before the fault')
    parser.add_argument('--frames', type=int, default=175)
    parser.add_argument('--third', choices=('original', 'robust'), default='original')
    run(parser.parse_args())
