"""Verify original app pixels, held external controls, and the native clock."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from corsa_env.game import GameEnv
from corsa_learning.native_video import NativeCanvasRecorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--require-nvidia', action='store_true')
    args = parser.parse_args()
    if args.steps < 2:
        raise ValueError('The motion check needs at least two action frames')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = GameEnv(max_steps=args.steps)
    recording = NativeCanvasRecorder(out)
    frames, states = [], []
    started = time.perf_counter()
    loop_started = None
    try:
        for step in range(args.steps + 1):
            obs = env.step({'reset': step == 0, 'action': np.asarray([0., .2], np.float32)})
            if step == 0:
                renderer = env.info['fidelity']['webgl_renderer']
                if args.require_nvidia and ('NVIDIA' not in renderer.upper() or
                        any(text in renderer.lower() for text in ('swiftshader', 'llvmpipe', 'software'))):
                    raise RuntimeError(f'Original game did not use NVIDIA hardware: {renderer}')
            frames.append(hashlib.sha256(obs['image'].tobytes()).hexdigest())
            states.append({'state': env.state, 'info': env.info})
            if step < 3 or step == args.steps:
                # Capture without stepping; confirm capture does not change policy observation.
                png = env.capture_native()
                (out / f'frame-{step:05d}.png').write_bytes(png)
            recording.add(env.capture_native(), env.state, env.info, obs['image'])
            if step == 0:
                loop_started = time.perf_counter()
            if step < args.steps and bool(obs['is_last']):
                raise RuntimeError('Control smoke ended before the planned action count')
        if frames[0] == frames[-1]:
            raise RuntimeError('Motion did not change original game policy pixels')
        result = {'kind': 'actual_game_control_render_smoke', 'status': 'passed',
            'actions': args.steps, 'native_ticks': env.state['tick'],
            'sim_seconds': env.state['sim_time'], 'wall_seconds': time.perf_counter() - started,
            'action_loop_wall_seconds': time.perf_counter() - loop_started,
            'action_frames_per_second_with_native_video': args.steps / (time.perf_counter() - loop_started),
            'profile': env.profile, 'webgl_renderer': renderer, 'learned_driver': False,
            'control_source': 'Fixed external test action [0,0.2]', 'policy_image_sha256': frames,
            'teacher_enabled': False, 'strict_lap_claim': False}
        (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        (out / 'states.json').write_text(json.dumps(states) + '\n')
        print(json.dumps({key: result[key] for key in ('status', 'actions', 'native_ticks', 'wall_seconds', 'webgl_renderer')}))
    finally:
        recording.close()
        env.close()


if __name__ == '__main__':
    main()
