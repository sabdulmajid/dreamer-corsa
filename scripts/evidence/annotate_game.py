"""Label recorded original-game video; never render replacement geometry."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from corsa_learning.video import encode_video
from corsa_env.game_lap import valid_native_lap


def typeface(size, bold=False):
    candidates = ['DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',
                  'Arial Bold.ttf' if bold else 'Arial.ttf']
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def clock(ms):
    minutes, ms = divmod(round(ms or 0), 60000)
    return f'{minutes}:{ms / 1000:06.3f}'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    episode = args.episode.resolve()
    source = episode / 'native-canvas.mp4'
    sidecar = episode / 'native-canvas-frames.jsonl'
    records = json.loads((episode / 'states.json').read_text())
    capture_rows = [json.loads(line) for line in sidecar.read_text().splitlines() if line]
    evaluation = json.loads((episode.parent / 'evaluation.json').read_text())
    result = json.loads((episode / 'result.json').read_text())
    if evaluation.get('backend') != 'game' or evaluation.get('teacher_enabled') is not False:
        raise ValueError('This presentation requires an actual-game learned evaluation')
    if not records or len(capture_rows) != len(records):
        raise ValueError('Every state must have one original-canvas capture')
    with np.load(episode / 'trajectory.npz') as trajectory:
        images = trajectory['image'].copy()
    if len(images) != len(records):
        raise ValueError('Policy observations and game captures differ in length')

    first = records[0]
    identity = (first['state']['episode_id'], first['info']['track_id'], first['info']['vehicle'])
    for index, (record, capture) in enumerate(zip(records, capture_rows)):
        state, info = record['state'], record['info']
        if (state['episode_id'], info['track_id'], info['vehicle']) != identity:
            raise ValueError('Episode, circuit, or car changed during the recording')
        if (info.get('environment') != 'actual_librecorsa_drive_session_v1'
                or info.get('mode') != 'agent'
                or info.get('controller_kind') != 'external_agent'
                or info.get('teacher_enabled') is not False
                or info.get('ai_autopilot') is not False):
            raise ValueError('The learned actor did not retain sole control')
        fidelity = info.get('fidelity', {})
        if (fidelity.get('original_car_mesh_loaded') is not True
                or fidelity.get('original_track_mesh_loaded') is not True
                or fidelity.get('procedural_fallback_visible') is not False):
            raise ValueError('Original car and circuit assets are not verified')
        if (state['step_id'] != index or state['tick'] != index * 20
                or abs(state['sim_time'] - index * .04) > 1e-8):
            raise ValueError('Missing or irregular game steps')
        if capture['frame_index'] != index:
            raise ValueError('Missing or reordered original-canvas frame')
        for key in ('episode_id', 'step_id', 'tick', 'sim_time'):
            if capture[key] != state[key]:
                raise ValueError(f'Capture and state disagree: {key}')
        digest = capture.get('source_frame_sha256', '')
        if len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
            raise ValueError('Missing raw source-frame hash')
        if capture.get('policy_rgb_sha256') != hashlib.sha256(images[index].tobytes()).hexdigest():
            raise ValueError('Policy inset differs from the captured observation')

    output = args.output or episode / 'annotated-native-canvas.mp4'
    if output.resolve() == source.resolve():
        raise ValueError('Preserve the original canvas recording')
    font, small = typeface(18), typeface(15, True)
    title, number = typeface(25, True), typeface(36, True)
    lime, dim, muted, pink = '#d2fb50', '#b1becb', '#303b49', '#ff896e'
    method = 'Dreamer + BC' if evaluation.get('behavior_cloning_assisted') else 'Dreamer'
    if evaluation.get('visual_actor_variant'):
        method = 'DreamerV3 + visual actor'
    elif any(seg.get('stage_type') == 'joint_world_model_sequence_imitation'
            for seg in evaluation.get('training_source_segments', [])):
        method = 'DreamerV3 + joint imitation'
    circuit = {'rwanda_official_short': 'RISE Motordrome Short',
               'spielberg_inner': 'Spielberg Inner'}[identity[1]]
    finish = records[-1]['info']
    completed = valid_native_lap(finish)
    if completed != result['valid_lap'] or finish != result['final_info']:
        raise ValueError('Game finish differs from the reported result')
    status = ('Valid lap   ' + clock(finish['native_last_lap_ms']) if completed
              else 'No lap   /   ' + str(finish['termination_reason']).replace('_', ' '))
    checkpoint = evaluation['checkpoint_sha256']
    readout = evaluation.get('action_readout', 'sample')
    native_updates = evaluation['training_updates']
    bc_updates = evaluation.get('behavior_cloning_updates', 0)
    width, height = capture_rows[0]['width'], capture_rows[0]['height']
    if any((row['width'], row['height']) != (width, height) for row in capture_rows):
        raise ValueError('Native canvas size changed during the episode')

    def frames():
        count = 0
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            if stream.average_rate != Fraction(25, 1):
                raise ValueError('Native video must preserve the 25 Hz action clock')
            for index, frame in enumerate(container.decode(stream)):
                if index >= len(records):
                    raise ValueError('Video has more frames than the state trace')
                if frame.time is None or abs(float(frame.time) - index / 25) > 1e-6:
                    raise ValueError('Native video has missing or irregular timestamps')
                view = frame.to_image()
                if view.size != (width, height):
                    raise ValueError('Native video dimensions differ from capture metadata')
                state, info = records[index]['state'], records[index]['info']
                canvas = Image.new('RGB', (width + 240, height + 96), '#0d131b')
                canvas.paste(view, (0, 64))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, 7, 63), fill=lime)
                draw.text((24, 31), 'DREAMER CORSA', font=title, fill=lime, anchor='lm')
                draw.text((285, 31), f'LibreCorsa    /    LC26    /    {circuit}', font=title,
                          fill='white', anchor='lm')
                draw.text((1492, 14), 'RECORDED RESULT', font=small, fill=dim, anchor='rm')
                draw.text((1492, 41), status, font=title, fill=lime if completed else pink, anchor='rm')
                x = width + 16
                draw.text((x, 79), 'ACTOR INPUT   64 × 64', font=small, fill=dim)
                canvas.paste(Image.fromarray(images[index]).resize((192, 192), Image.Resampling.NEAREST), (x, 112))
                lap_ms = info.get('native_last_lap_ms') if info.get('termination_reason') == 'lap_complete' else info.get('native_current_lap_ms')
                draw.text((x, 326), 'GAME LAP', font=small, fill=dim)
                draw.text((x, 353), 'Out lap' if info['native_out_lap'] else clock(lap_ms),
                          font=number, fill='white')
                draw.text((x, 417), f"{state['speed_mps'] * 3.6:.1f}", font=number, fill=lime)
                draw.text((x+192, 449), 'km/h', font=font, fill=dim, anchor='rs')
                steer, pedal = state['requested_action']
                for pos, tag, value, color in ((492, 'Steering', steer, '#86bcfc'),
                        (558, 'Brake' if pedal < 0 else 'Throttle', pedal, pink if pedal < 0 else lime)):
                    draw.text((x, pos), tag, font=font, fill=dim)
                    draw.text((x+192, pos), f'{value:+.3f}', font=font, fill='white', anchor='ra')
                    draw.rectangle((x, pos+30, x+192, pos+37), fill=muted)
                    if tag == 'Steering':
                        point = x + 96 + round(96 * value)
                        draw.rectangle((min(point, x+96), pos+30, max(point, x+96), pos+37), fill=color)
                        draw.rectangle((x+95, pos+27, x+97, pos+40), fill='white')
                    elif value:
                        draw.rectangle((x, pos+30, x+round(192*abs(value)), pos+37), fill=color)
                for i, (tag, value) in enumerate([
                    ('Sim time', f"{state['sim_time']:.2f} s"),
                    ('Progress', f"{info['valid_progress_m']:.0f} m"),
                    ('Off track', f"{info['off_track_time_s']:.3f} s"),
                    ('Contact', f"{info['wall_contact_time_s']:.3f} s")]):
                    draw.text((x, 631+i*36), tag, font=font, fill=dim)
                    draw.text((x+192, 631+i*36), value, font=font, fill='white', anchor='ra')
                caption = f'{method}    /    {readout} actions    /    {native_updates:,} native updates    /    {bc_updates:,} imitation updates'
                draw.text((16, height+79), caption, font=font, fill=dim, anchor='lm')
                draw.text((1490, height+79), f'Checkpoint {checkpoint[:16]}    /    Frame {index:,}',
                          font=font, fill=dim, anchor='rm')
                count += 1
                yield np.asarray(canvas)
        if count != len(records):
            raise ValueError('Video ended before the state trace')

    encode_video(output, frames(), fps=25)
    metadata = {
        'kind': 'annotated_original_game_capture', 'method': method,
        'native_training_updates': native_updates, 'behavior_cloning_updates': bc_updates,
        'checkpoint_sha256': checkpoint, 'frames': len(records), 'fps': 25,
        'native_dimensions': [width, height], 'physics_reexecuted': False,
        'replacement_geometry': False, 'frame_interpolation': False,
        'source_video_sha256': sha256(source), 'capture_sidecar_sha256': sha256(sidecar),
        'states_sha256': sha256(episode / 'states.json'), 'video_sha256': sha256(output),
        'source_frame_hash_definition': 'Uncompressed row-major RGB uint8, not lossy MP4 pixels',
        'result': result,
    }
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'frames': len(records), 'video_sha256': metadata['video_sha256']}))


if __name__ == '__main__':
    main()
