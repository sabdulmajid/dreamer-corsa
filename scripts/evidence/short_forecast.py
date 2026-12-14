"""Offline post-test diagnostic for the three short Spielberg recordings.

Use PYTHONPATH=python python scripts/evidence/short_forecast.py --help.
This never writes into the evaluation, restores a game, or computes a new
benchmark score. Only load the original trusted checkpoint.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import av
import elements
import numpy as np
from PIL import Image, ImageDraw
import portal

from corsa_env import ROOT
from corsa_learning.audit_policy import (HELDOUT, load_adapter, load_attempt,
    observation_spaces, policy_runtime, validate_heldout_replay)
from corsa_learning.common import agent_for
from corsa_learning.evaluate import checkpoint_digest, export_predictions
from corsa_learning.video import encode_video
from game_forecasts import digest, label_font, read, render, verified_windows


def array_hash(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def validate_frames(folder, data, states):
    rows = (folder / 'native-canvas-frames.jsonl').read_text().splitlines()
    for i, (line, image) in enumerate(zip(rows, data['image'], strict=True)):
        row = json.loads(line)
        if (row['frame_index'] != i or row['step_id'] != i
                or row['policy_rgb_sha256'] != array_hash(image)):
            raise ValueError('Mismatched native policy image')
    actions = np.asarray([row['state']['requested_action'] for row in states[1:]], np.float32)
    if actions.tobytes() != data['action'][:-1].tobytes():
        raise ValueError('Applied actions differ from saved action bytes')


def validate_report(path, info, data, counter):
    if (not info['available'] or info['origin_step'] != 17 or info['report_rng'] != counter
            or info['context_observations'] != 1 or info['observed_warmup_steps'] != 16
            or info['future_steps'] != 16 or info['future_action_indices'] != [16, 31]
            or info['trajectory_observation_indices'] != [1, 32]
            or info['online_planning'] or info['source'] != 'native Dreamer Agent.report openloop/image'):
        raise ValueError('Unexpected diagnostic report')
    with np.load(path, allow_pickle=False) as npz:
        if (not np.array_equal(npz['action_indices'], np.arange(33))
                or not np.array_equal(npz['observation_indices'], np.arange(1, 33))
                or npz['actions'].dtype != data['action'].dtype
                or npz['actions'].shape != data['action'][:33].shape
                or npz['actions'].tobytes() != data['action'][:33].tobytes()):
            raise ValueError('Action bytes or observation indices differ')
        grid = npz['openloop_image'][:32]
    actual, predicted = grid[:, 2:66, 2:66], grid[:, 66:130, 2:66]
    if (actual.dtype != np.uint8 or actual.shape != (32, 64, 64, 3)
            or predicted.shape != actual.shape or actual.tobytes() != data['image'][1:33].tobytes()):
        raise ValueError('Target pixels differ from the recorded trajectory')
    return actual, predicted


def forecast(agent, config, attempt, scratch):
    folder, result, data, states, _ = attempt
    index = result['episode']
    validate_frames(folder, data, states)
    windows = list(verified_windows(folder))
    if (result['valid_lap'] or result['final_info']['termination_reason'] != 'collision'
            or result['steps'] != 34 or len(data['image']) != 35 or not data['is_last'][-1]
            or [row['start'] for row, _ in windows] != [0, 400, 800, 1200, 1600, 2000]
            or any(row['available'] for row, _ in windows)):
        raise ValueError('Expected the complete short collision and six unavailable original windows')

    def run(inputs, mode):
        transitions = [{key: value[i] for key, value in inputs.items()} for i in range(33)]
        out = scratch / folder.name / mode
        info = export_predictions(agent, config, transitions, out, start_step=0, episode_index=index)
        arrays = out / 'prediction-report.npz'
        actual, pred = validate_report(arrays, info, inputs, result['predictions']['report_rng'])
        return actual, pred, info, arrays

    actual, predicted, info, arrays = run(data, 'recorded')
    # The upstream report also computes losses against future observations.
    # Check that no future image, motion, reward or saved state affects its decoder.
    hidden = {key: value.copy() for key, value in data.items()}
    for key in ['image', 'proprio', 'reward', 'dyn/deter', 'dyn/stoch']:
        hidden[key][17:33] = 0
    _, blind, _, _ = run(hidden, 'masked')
    if predicted.tobytes() != blind.tobytes():
        raise ValueError('Decoder output changed when future observations were hidden')

    record = dict(episode=index, trajectory_sha256=digest(folder / 'trajectory.npz'),
        source_video_sha256=digest(folder / 'native-canvas.mp4'), report_sha256=digest(arrays),
        simulation_seconds=result['simulation_time_s'], termination='collision',
        concurrent_image_hashes_verified=len(data['image']), action_pairs_verified=len(data['action'])-1,
        future_actions_sha256=array_hash(data['action'][16:32]),
        target_rgb_sha256=array_hash(actual[16:]), predicted_rgb_sha256=array_hash(predicted[16:]),
        hidden_future_inputs_identical_decoder_output=True, report_counter=info['report_rng']['counter'],
        future_mae=info['prediction_error']['future_mae'],
        persistence_mae=info['prediction_error']['persistence_mae'])
    return record, actual, predicted


def presentation(attempts, predictions):
    # Keep all camera panels from the full-length comparison. Only the headings,
    # step count and playback speed differ in this short, post-test diagnostic.
    for attempt, (record, actual, predicted) in zip(attempts, predictions, strict=True):
        folder, result = attempt[:2]
        blocks = {i+1: (0, (a, p, actual[15])) for i, (a, p) in enumerate(zip(actual, predicted))}
        rows = [{'origin': 17, 'horizon_steps': 16}]
        for i, frame in enumerate(render(folder, result, rows, blocks), start=1):
            canvas = Image.fromarray(frame)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, 950, 105), fill='#0a121e')
            draw.text((28, 20), 'Post-test diagnostic    /    Spielberg Inner    /    LC26', font=label_font(30), fill='#fafbff')
            title = (f'Attempt {record["episode"]+1} of 3    |    Simulation time {i*.04:.2f} s'
                     '    |    Quarter speed    |    Shorter forecast  0.64 s')
            draw.text((29, 62), title, font=label_font(21), fill='#acbdd4')
            draw.text((1010, 711), 'Collision at 1.36 s in all three drives.', font=label_font(20), fill='#ffb05d')
            draw.text((1010, 741), 'Official forecast windows available   0 / 18', font=label_font(19), fill='#acbdd4')
            yield np.asarray(canvas)


def make_report(run, directory, output, scratch):
    selection = ROOT / 'evidence/actual-game-v2/freeze.json'
    training, evaluation = read(run / 'run.json'), read(directory / 'evaluation.json')
    freeze = read(directory / 'frozen-test-protocol.json')
    if (freeze['record'] != read(selection) or freeze['sha256'] != digest(selection)
            or evaluation['backend'] != 'game' or evaluation['training_writes'] is not False
            or evaluation['teacher_enabled'] is not False or evaluation['checkpoint_unchanged'] is not True
            or evaluation['lap_successes'] != 0 or evaluation['episodes'] != 3):
        raise ValueError('Expected the published freeze and all three unchanged test attempts')
    selected = run / 'ckpt' / freeze['record']['checkpoint_id']
    checkpoint_hash = checkpoint_digest(selected)
    if checkpoint_hash != evaluation['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from recorded evaluation')
    protocol = ROOT / 'docs/protocols/actual-game-v2.json'

    def hashes():
        files = [selection, protocol, run / 'run.json', run / 'config.yaml',
                 *selected.glob('agent*.pkl'), *(p for p in directory.rglob('*') if p.is_file())]
        return {p: digest(p) for p in files}

    before = hashes()
    attempts = [(folder, *load_attempt(folder, HELDOUT)) for folder in sorted(directory.glob('episode-*'))]
    if len(attempts) != 3 or [attempt[1] for attempt in attempts] != evaluation['evaluation']:
        raise ValueError('Missing or altered test results')
    validate_heldout_replay(directory, evaluation, training, attempts, checkpoint_hash)
    with (selected / 'agent.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    load_adapter(saved, training, evaluation)
    config = elements.Config.load(run / 'config.yaml').update({
        'logdir': str(scratch), 'seed': attempts[0][1]['policy_seed'], 'report_length': 32,
        'jax.platform': 'cpu', 'jax.compute_dtype': 'float32', 'jax.prealloc': False})
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
        act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    agent = agent_for(config, shape)
    agent.load(saved)
    if int(agent.n_updates) != evaluation['training_updates'] or config.replay_context != 1:
        raise ValueError('Unexpected learner or recurrent context')
    predictions = [forecast(agent, config, attempt, scratch) for attempt in attempts]
    video = scratch / output.name
    encode_video(video, presentation(attempts, predictions), fps=Fraction(25, 4))
    with av.open(str(video)) as source:
        times = [frame.time for frame in source.decode(video=0)]
    if len(times) != 96 or not np.allclose(times, np.arange(96) * .16, rtol=0, atol=1e-6):
        raise ValueError('Unexpected video length or timing')
    if before != hashes() or checkpoint_hash != checkpoint_digest(selected):
        raise ValueError('Source artifacts changed')
    report = dict(kind='post_test_short_forecast_diagnostic', official_windows_available=0,
        official_windows_requested=18, official_valid_laps=0, benchmark_changed=False,
        observation='64x64 RGB, speed and yaw rate', context_index=0, warmup_indices=[1, 16],
        predicted_indices=[17, 32], conditioning_action_indices=[16, 31], indices_inclusive=True,
        horizon_seconds=.64, playback_speed=.25, frames=len(times), policy_seed=config.seed,
        report_source='native Dreamer Agent.report openloop/image', device='cpu',
        policy_runtime_matches=policy_runtime(agent, config)==evaluation['policy_runtime'],
        freeze_sha256=freeze['sha256'], evaluation_sha256=digest(directory / 'evaluation.json'),
        source_files_unchanged=len(before), checkpoint_sha256=checkpoint_hash,
        video_sha256=digest(video), script_sha256=digest(Path(__file__)),
        attempts=[pred[0] for pred in predictions])
    sidecar = video.with_suffix('.json')
    sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    shutil.copyfile(video, output)
    shutil.copyfile(sidecar, output.with_suffix('.json'))
    print(json.dumps({key: report[key] for key in ['frames', 'video_sha256', 'source_files_unchanged']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Trusted learner folder with ckpt/')
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, directory, output = (path.resolve() for path in (args.run, args.evaluation, args.output))
    if (output.suffix != '.mp4' or output.exists() or output.with_suffix('.json').exists()
            or output.is_relative_to(run) or output.is_relative_to(directory)):
        raise ValueError('Use a new MP4 path outside all source evidence')
    with TemporaryDirectory() as temporary:
        make_report(run, directory, output, Path(temporary))
