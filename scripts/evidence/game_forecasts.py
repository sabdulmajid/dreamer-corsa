"""Compare every available preselected Dreamer forecast with the original game and a fixed-frame baseline."""
import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from corsa_learning.video import encode_video


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def verified_windows(episode):
    index = read(episode / 'prediction-index.json')
    starts = index['requested_start_steps']
    if not starts or starts != [w['sequence_prefix_start_step'] for w in index['windows']]:
        raise ValueError('Missing or reordered forecast window')
    with np.load(episode / 'trajectory.npz', allow_pickle=False) as data:
        images, actions = data['image'], data['action']
    result = read(episode / 'result.json')
    if result['steps'] + 1 != len(images) or result['prediction_windows'] != index['windows']:
        raise ValueError('Forecast windows or observation count differ from the evaluation')
    for w in index['windows']:
        info = read(episode / w['metadata_path'])
        if info['available'] != w['available']:
            raise ValueError('Prediction availability mismatch')
        if not w['available']:
            if info['sequence_prefix_start_step'] + info['required_observations'] <= len(images):
                raise ValueError('A complete forecast window was omitted')
            yield dict(start=w['sequence_prefix_start_step'], available=False, reason=w['reason']), {}
            continue
        if (info['source'] != 'native Dreamer Agent.report openloop/image'
                or info['online_planning'] is not False or info['decision_seconds'] != .04):
            raise ValueError('Unexpected prediction source or time scale')
        start = w['sequence_prefix_start_step']
        observed = info['observed_warmup_steps']
        first = start + info['context_observations']
        end = first + observed + info['future_steps']
        origin = first + observed
        if (not 0 <= first < origin < end <= len(images) or info['origin_step'] != origin
                or info['future_action_indices'] != [origin - 1, end - 2]
                or info['trajectory_observation_indices'] != [first, end - 1]):
            raise ValueError('Forecast phase or action alignment error')
        report = episode / w['arrays_path']
        with np.load(report, allow_pickle=False) as archive:
            grid = archive['openloop_image'][:end - first]
            if (not np.array_equal(archive['actions'], actions[start:end])
                    or not np.array_equal(archive['action_indices'], np.arange(start, end))
                    or not np.array_equal(archive['observation_indices'], np.arange(first, end))):
                raise ValueError('Forecast used different actions or observation indices')
        actual = grid[:, 2:66, 2:66]
        predicted = grid[:, 66:130, 2:66]
        if not np.array_equal(actual, images[first:end]):
            raise ValueError('Forecast target pixels differ from the original trajectory')
        last = actual[observed - 1]
        err = np.abs(predicted[observed:].astype(np.float32) - actual[observed:]).mean(axis=(1, 2, 3))
        hold = np.abs(last.astype(np.float32) - actual[observed:]).mean(axis=(1, 2, 3))
        for key, values in [('future_mae', err), ('persistence_mae', hold)]:
            if abs(float(values.mean()) - info['prediction_error'][key]) > 0.0001:
                raise ValueError(f'{key} differs from the exported forecast')
        record = dict(start=start, available=True, origin=origin, end_exclusive=end,
                      future_mae=float(err.mean()), persistence_mae=float(hold.mean()),
                      report_sha256=digest(report), horizon_steps=len(err))
        yield record, {i: (actual[i-first], predicted[i-first], last) for i in range(first, end)}


def label_font(size):
    return ImageFont.load_default(size=size)


def render(episode, result, rows, blocks):
    top = label_font(30)
    normal = label_font(21)
    small = label_font(17)
    teal, gold, white, grey = '#73e8cb', '#ffb05d', '#fafbff', '#acbdd4'
    circuit = {'rwanda_official_short': 'RISE Motordrome Short',
               'spielberg_inner': 'Spielberg Inner'}[result['track_id']]
    times = sorted(blocks)
    index = 0
    with av.open(str(episode / 'native-canvas.mp4')) as source:
        for i, frame in enumerate(source.decode(video=0)):
            if index >= len(times):
                break
            if i != times[index]:
                continue
            if frame.time is None or abs(frame.time - i * .04) > 1e-6:
                raise ValueError('Native video time differs from the forecast target')
            number, (actual, prediction, last) = blocks[i]
            window = rows[number]
            ahead = i - window['origin'] + 1
            future = ahead > 0
            accent = gold if future else teal
            canvas = Image.new('RGB', (1440, 810), '#0a121e')
            draw = ImageDraw.Draw(canvas)
            draw.text((28, 20), 'LibreCorsa   /   LC26     ' + circuit, fill=white, font=top)
            draw.text((29, 62), f'Window {number+1} of {len(rows)}     |     Simulation time {i*.04:.2f} s     |     Half-speed playback', fill=grey, font=normal)
            phase = f'Forecast   +{ahead*.04:.2f} s' if future else 'Observed history'
            draw.text((1411, 27), phase, anchor='ra', fill=accent, font=top)
            canvas.paste(frame.to_image().resize((960, 540), Image.Resampling.LANCZOS), (28, 108))
            draw.text((28, 666), 'Original game camera', fill=white, font=normal)
            draw.text((28, 707), 'Dreamer receives the recorded controls during the forecast.' if future
                      else 'Dreamer observes the camera history and reconstructs each image.', fill=grey, font=normal)
            draw.text((28, 739), 'It receives no new camera images during this part of the prediction.' if future
                      else 'The forecast begins when the time bar turns orange.', fill=grey, font=normal)
            for x, image, title in [(1010, actual, 'Actual input'), (1218, prediction, 'Dreamer forecast' if future else 'Reconstruction')]:
                canvas.paste(Image.fromarray(image).resize((192, 192), Image.Resampling.NEAREST), (x, 108))
                draw.text((x, 315), title, font=normal, fill=white if x == 1010 else accent)
            if future:
                canvas.paste(Image.fromarray(last).resize((192, 192), Image.Resampling.NEAREST), (1010, 380))
                draw.text((1010, 589), 'Last observed', font=normal, fill=white)
                draw.text((1220, 382), 'Pixel error now', font=normal, fill=grey)
                for j, (estimate, title, color) in enumerate([(prediction, 'Dreamer', gold), (last, 'Last frame', white)]):
                    mae = np.abs(estimate.astype(float) - actual).mean()
                    draw.text((1220, 429+86*j), title, font=small, fill=grey)
                    draw.text((1220, 456+86*j), f'{mae:.2f}', font=top, fill=color)
                draw.text((1010, 643), 'Mean absolute error on RGB values', fill=grey, font=normal)
                draw.text((1010, 676), 'from 0 to 255. Lower is better.', fill=grey, font=normal)
            else:
                draw.text((1010, 392), 'The model sees the reduced', font=normal, fill=grey)
                draw.text((1010, 425), '64 x 64 image, speed, yaw rate', font=normal, fill=grey)
                draw.text((1010, 458), 'and the previous control.', font=normal, fill=grey)
            n = window['horizon_steps']
            progress = (i - window['origin'] + n + 1) / (2 * n)
            draw.rectangle((28, 784, 1411, 790), fill='#354259')
            draw.rectangle((28, 784, 28 + round(1383 * min(progress, .5)), 790), fill=teal)
            if future:
                draw.rectangle((720, 784, 28 + round(1383 * progress), 790), fill=gold)
            index += 1
            yield np.asarray(canvas)
    if index != len(times):
        raise ValueError('Native recording ended before forecast targets')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    episode = args.episode
    summary = read(episode.parent / 'evaluation.json')
    result = read(episode / 'result.json')
    if (summary['backend'] != 'game' or summary['teacher_enabled'] is not False
            or summary['evaluation'][result['episode']] != result
            or result['final_info']['controller_kind'] != 'external_agent'):
        raise ValueError('Expected a recorded original-game actor evaluation')
    rows, blocks = [], {}
    for number, (row, samples) in enumerate(verified_windows(episode)):
        if set(blocks).intersection(samples):
            raise ValueError('Reel requires non-overlapping windows')
        rows.append(row)
        blocks.update({i: (number, block) for i, block in samples.items()})
    if not blocks:
        raise ValueError('No complete prediction windows')
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise ValueError('Choose a new reel path')
    encode_video(args.output, render(episode, result, rows, blocks), fps=Fraction(25, 2))
    valid = [r for r in rows if r['available']]
    report = dict(kind='selected_forecast_windows', playback_speed=0.5, frames=len(blocks),
        checkpoint_sha256=summary['checkpoint_sha256'], source_sha256=digest(episode / 'native-canvas.mp4'),
        video_sha256=digest(args.output), track_id=result['track_id'], windows=rows,
        available=len(valid), requested=len(rows),
        mean_window_mae=float(np.mean([w['future_mae'] for w in valid])),
        mean_window_persistence_mae=float(np.mean([w['persistence_mae'] for w in valid])))
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'windows'}))


if __name__ == '__main__':
    main()
