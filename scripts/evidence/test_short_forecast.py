"""Small synthetic checks for the offline diagnostic. No driving results."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from short_forecast import array_hash, validate_frames, validate_report


@pytest.fixture
def case(tmp_path):
    images = np.broadcast_to(np.arange(35, dtype=np.uint8)[:, None, None, None], (35, 64, 64, 3))
    data = {'action': np.arange(70, dtype=np.float32).reshape(35, 2) / 100, 'image': images}
    grid = np.zeros((32, 130, 66, 3), dtype=np.uint8)
    grid[:, 2:66, 2:66] = images[1:33]
    arrays = dict(actions=data['action'][:33].copy(), action_indices=np.arange(33),
                  observation_indices=np.arange(1, 33), openloop_image=grid)
    info = dict(available=True, origin_step=17, report_rng=123, context_observations=1,
                observed_warmup_steps=16, future_steps=16, future_action_indices=[16, 31],
                trajectory_observation_indices=[1, 32], online_planning=False,
                source='native Dreamer Agent.report openloop/image')
    path = tmp_path / 'prediction-report.npz'

    def check():
        np.savez(path, **arrays)
        return validate_report(path, info, data, 123)

    return SimpleNamespace(check=check, data=data, info=info, arrays=arrays)


def test_inclusive_indices(case):
    actual, _ = case.check()
    assert actual[[0, 15, 16, 31], 0, 0, 0].tolist() == [1, 16, 17, 32]


@pytest.mark.parametrize('field', ['actions', 'action_indices', 'observation_indices'])
def test_bad_inputs(case, field):
    case.arrays[field][0] += 1
    with pytest.raises(ValueError, match='Action bytes or observation indices'):
        case.check()


def test_signed_zero_in_action(case):
    case.arrays['actions'][0, 0] = -0.0
    with pytest.raises(ValueError, match='Action bytes'):
        case.check()


def test_wrong_target(case):
    case.arrays['openloop_image'][16, 2, 2, 0] += 1
    with pytest.raises(ValueError, match='Target pixels'):
        case.check()


def test_wrong_shift(case):
    case.info['future_action_indices'] = [17, 32]
    with pytest.raises(ValueError, match='Unexpected diagnostic'):
        case.check()


def test_mismatched_capture_and_control(case, tmp_path):
    rows = [json.dumps(dict(frame_index=i, step_id=i, policy_rgb_sha256=array_hash(image)))
            for i, image in enumerate(case.data['image'])]
    states = [{}] + [{'state': {'requested_action': action.tolist()}} for action in case.data['action'][:-1]]
    capture = tmp_path / 'native-canvas-frames.jsonl'
    capture.write_text('\n'.join(rows))
    validate_frames(tmp_path, case.data, states)
    states[1]['state']['requested_action'][0] += .01
    with pytest.raises(ValueError, match='Applied actions'):
        validate_frames(tmp_path, case.data, states)
    rows[0] = rows[1]
    capture.write_text('\n'.join(rows))
    with pytest.raises(ValueError, match='native policy image'):
        validate_frames(tmp_path, case.data, states)
