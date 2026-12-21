"""Compare one Dreamer forecast with 32 later LC26 observations after a drive."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import elements
import jax
import numpy as np
from PIL import Image, ImageDraw
import portal

from corsa_learning.audit_policy import observation_spaces
from corsa_learning.common import agent_for, configuration, write_json
from corsa_learning.portable import load_policy
from scripts.distill.fit_probe import forecast, metrics, summary, windows
from scripts.distill.fit_world import GROUPS
from scripts.pace.overlay import BG, BLUE, LIME, MUTE, RULE, TEXT, font


def _window(samples):
    fields = {'image': ((64, 64, 3), np.uint8), 'proprio': ((2,), np.float32),
              'action': ((2,), np.float32)}
    if len(samples) != 64 or any(row.keys() != fields.keys() for row in samples):
        raise ValueError('Expected exactly 64 image, proprio and action samples')
    data = {}
    for key, (shape, dtype) in fields.items():
        for row in samples:
            value = np.asarray(row[key])
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f'Invalid {key} sample')
        data[key] = np.stack([row[key] for row in samples])
    if np.abs(data['action']).max() > 1:
        raise ValueError('Commands must be in [-1, 1]')
    return windows(data)


def _decode(weights, observed, previous, commands, seed):
    """Only context observations and recorded commands cross this boundary."""
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    config = configuration(SimpleNamespace(model='size1m', seed=seed, platform='cpu',
                                           logdir='.', batch_size=8, batch_length=64))
    with redirect_stdout(StringIO()):
        agent = agent_for(config, shape)
        load_policy(agent, weights)
    params = {k: v for k, v in agent.policy_params.items() if k.startswith(GROUPS)}
    rng = np.random.SeedSequence(seed).generate_state(2)
    inputs = jax.device_put((observed, previous, commands, rng))
    return jax.device_get(forecast(agent.model)(params, *inputs))


def _plot(truth, prediction, repeat, scores):
    """Display the source pixels at 3x, without interpolation or reconstruction."""
    canvas = Image.new('RGB', (1080, 886), BG)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, title, size, color=TEXT, anchor='lm', bold=False):
        draw.text((x, y), title, font=font(size, bold), fill=color, anchor=anchor)

    label(28, 38, 'LibreCorsa   /   Camera forecast', 31, bold=True)
    label(1052, 38, '32 observed frames   /   32 recorded commands', 19, MUTE, 'rm')
    label(28, 94, 'Time ahead', 18, MUTE)
    steps = (1, 8, 16, 32)
    for col, step in enumerate(steps):
        x = 241 + col*208
        label(x+96, 94, f'+{step*.04:.2f} s', 22, TEXT, 'mm', True)
    for row, (title, caption, values, color) in enumerate([
        ('Actual', 'Game camera', truth, TEXT),
        ('Dreamer', 'Decoder output', prediction, LIME),
        ('Repeat', 'Last observation', repeat, BLUE),
    ]):
        y = 124 + row*235
        label(28, y+78, title, 27, color, bold=True)
        label(28, y+111, caption, 18, MUTE)
        for col, step in enumerate(steps):
            x = 241 + col*208
            i = 0 if values is repeat else step-1
            frame = Image.fromarray(values['image'][0, i])
            canvas.paste(frame.resize((192, 192), Image.Resampling.NEAREST), (x, y))
            speed = values['proprio'][0, i, 0]*3.6
            label(x+96, y+209, f'{speed:.1f} km/h', 19, color, 'mm', True)
    draw.line((28, 832, 1052, 832), fill=RULE)
    label(28, 859, 'Mean pixel error across all 32 frames (0–255)', 19, MUTE)
    for x, name, key, color in [(725, 'Dreamer', 'dreamer', LIME), (1052, 'Repeat', 'repeat_last', BLUE)]:
        label(x, 859, f"{name}   {scores[key]['mean']['rgb_mae_0_255']:.2f}", 22, color, 'rm', True)
    return canvas


def predict(weights: Path, samples: list[dict], out: Path, seed: int):
    """Use a fresh recurrent state, then score one 1.28-second, action-conditioned forecast."""
    observed, previous, commands, truth = _window(samples)
    out.mkdir(parents=True, exist_ok=True)
    image, report = out / 'forecast.png', out / 'forecast.json'
    if image.exists() or report.exists():
        raise FileExistsError('Forecast already exists in the output directory')
    prediction = _decode(weights, observed, previous, commands, seed)
    if any(prediction[k].shape != v.shape or prediction[k].dtype != v.dtype
           or not np.isfinite(prediction[k]).all() for k, v in truth.items()):
        raise ValueError('Invalid Dreamer forecast')
    repeat = {k: v[:, -1:] for k, v in observed.items()}
    scores = dict(seed=seed, step_ms=40, observed_frames=32, predicted_frames=32,
                  last_observed_index=31, first_command_index=31,
                  commands_steer_signed_pedal=commands[0].tolist(),
                  dreamer=summary([metrics(truth, prediction)]),
                  repeat_last=summary([metrics(truth, repeat)]))
    _plot(truth, prediction, repeat, scores).save(image)
    write_json(report, scores)
    return scores
