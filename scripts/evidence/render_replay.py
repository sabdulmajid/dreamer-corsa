"""Render a continuous spectator video from saved evaluation poses and sensor data."""
import argparse
import base64
import hashlib
import json
import uuid
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from corsa_env import ROOT
from corsa_env.transport import Renderer
from corsa_learning.video import encode_video


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--renderer-url')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    episode = args.episode.resolve()
    states = json.loads((episode / 'states.json').read_text())
    result = json.loads((episode / 'result.json').read_text())
    evaluation = json.loads((episode.parent / 'evaluation.json').read_text())
    if evaluation['backend'] != 'sim':
        raise ValueError('Spectator evidence requires the real simulator')
    if evaluation.get('teacher_enabled') is not False:
        raise ValueError('Learned-policy evidence requires an explicitly disabled teacher')
    for index, record in enumerate(states):
        state, info = record['state'], record['info']
        if info.get('mode') != 'agent' or info.get('controller_kind') != 'external_agent':
            raise ValueError('Reference-controlled episodes are not learned-policy evidence')
        if state['step_id'] != index or abs(state['sim_time'] - index * .04) > 1e-8:
            raise ValueError('Episode contains missing or irregular steps')
    with np.load(episode / 'trajectory.npz') as trajectory:
        images = trajectory['image']
    if len(images) != len(states):
        raise ValueError('Sensor frames and saved states differ in length')
    output = args.output or episode / 'spectator.mp4'
    renderer = Renderer(ROOT, args.renderer_url)
    env_id = 'replay-' + uuid.uuid4().hex
    font = ImageFont.load_default(size=18)
    title_font = ImageFont.load_default(size=26)
    checkpoint = evaluation['checkpoint_sha256']
    method = 'Dreamer + BC' if evaluation.get('behavior_cloning_assisted') else 'Dreamer'
    readout = evaluation.get('action_readout', 'sample')
    bc_updates = evaluation.get('behavior_cloning_updates', 0)
    run_label = f'{method} | {readout} actions | recorded replay'
    update_label = f'RL updates: {evaluation["training_updates"]:,} | BC updates: {bc_updates:,}'
    track = states[0]['info']['track_id']
    renderer.request('/reset', {'env_id': env_id,
        'track_glb_path': states[0]['info']['track_glb_path'],
        'width': 960, 'height': 540, 'fov': 70})

    def frames():
        for index, record in enumerate(states):
            state, info = record['state'], record['info']
            frame = renderer.request('/render', {
                'env_id': env_id, 'state': state, 'view': 'spectator', 'format': 'rgb'})
            if frame['tick'] != state['tick'] or frame['step_id'] != index:
                raise ValueError('Stale replay frame')
            raw = base64.b64decode(frame['rgb_base64'], validate=True)
            view = Image.frombytes('RGB', (960, 540), raw)
            out = Image.new('RGB', (1280, 720), '#0b1220')
            out.paste(view, (20, 70))
            sensor = Image.fromarray(images[index]).resize((256, 256), Image.Resampling.NEAREST)
            out.paste(sensor, (1004, 112))
            draw = ImageDraw.Draw(out)
            draw.text((20, 19), 'Dreamer Corsa', font=title_font, fill='#f3f6ff')
            draw.text((245, 25), run_label, font=font, fill='#8eb8ef')
            draw.text((1004, 78), f'Policy camera: {images.shape[2]} x {images.shape[1]}', font=font, fill='white')
            draw.text((1004, 395), f'Time: {state["sim_time"]:.2f} s', font=title_font, fill='white')
            draw.text((1004, 438), f'Speed: {state["speed_mps"] * 3.6:.1f} km/h', font=font, fill='white')
            draw.text((1004, 474), f'Progress: {info["valid_progress_m"]:.1f} m', font=font, fill='white')
            draw.text((1004, 510), f'Off track: {info["off_track_time_s"]:.2f} s', font=font, fill='white')
            control = state['requested_action']
            draw.text((1004, 548), f'Steer: {control[0]:+.2f}', font=font, fill='#8eb8ef')
            draw.text((1004, 580), f'Pedal: {control[1]:+.2f}', font=font, fill='#8eb8ef')
            draw.text((20, 632), f'Track: {track}   |   Checkpoint: {checkpoint[:16]}', font=font, fill='white')
            status = info.get('termination_reason') or 'Driving'
            draw.text((20, 666), f'{status}   |   {update_label}   |   25 actions / second', font=font, fill='#a4b1c7')
            yield np.asarray(out)
            if index and index % 250 == 0:
                print(f'Rendered {index}/{len(states)} frames', flush=True)

    try:
        encode_video(output, frames())
    finally:
        renderer.request('/close', {'env_id': env_id})
        renderer.close()
    metadata = {'kind': 'recorded_pose_replay', 'policy': evaluation['policy'],
        'method_label': method, 'action_readout': readout,
        'native_training_updates': evaluation['training_updates'],
        'behavior_cloning_updates': bc_updates,
        'checkpoint_sha256': checkpoint, 'track_id': track, 'frames': len(states),
        'fps': 25, 'physics_reexecuted': False, 'pose_interpolation': False,
        'sensor_source': 'Saved policy observations from this exact episode',
        'spectator_geometry': 'Original presentation car; upstream vehicle physics',
        'source_states_sha256': hashlib.sha256((episode / 'states.json').read_bytes()).hexdigest(),
        'video_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'result': result}
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'video': str(output), 'frames': len(states)}))


if __name__ == '__main__':
    main()
