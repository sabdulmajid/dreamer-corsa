"""Check the camera gate on archived training laps. No browser or test sources."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_env import ROOT
from corsa_learning.audit_policy import OBSERVATIONS, observation_spaces
from corsa_learning.common import agent_for, configuration, write_json
from corsa_learning.policy import executed_action_carry
from corsa_learning.portable import WEIGHTS_SHA256, load_policy
from corsa_learning.transfer import digest, read
from scripts.guidance8.camera import EdgeGate, GuidedPolicy, support
from scripts.transfer6.camera import apply_calibration


def sources():
    training = read(ROOT/'evidence/pace/high-speed-data.json')['episodes'][1:]
    calibration = read(ROOT/'evidence/transfer/calibration.json')
    hashes = {r['file']: r['sha256'] for r in training}
    hashes['rise'] = read(ROOT/'evidence/speed/higher-target/audit.json')[
        'episodes'][0]['files_sha256']['trajectory.npz']
    for name in ('arc-park', 'switchback'):
        audit = read(ROOT/f'evidence/transfer/{name}-audit.json')
        if audit['split'] != 'train':
            raise ValueError('Only training roads are allowed')
        hashes[name] = audit['raw_trajectory_sha256']
        hashes[name+'-reference'] = calibration['training'][audit['track_id']]
    return hashes


def inspect(images):
    raw = support(images)
    gate, smoothed = EdgeGate(), []
    for value in raw:
        gate.update(float(value))
        smoothed.append(gate.filtered)
    return dict(**gate.stats(), raw_min=round(float(min(raw)), 5),
                raw_max=round(float(max(raw)), 5), initial=round(smoothed[0], 5),
                filtered_min=round(min(smoothed), 5), filtered_max=round(max(smoothed), 5))


def decisions(agent, policy, data):
    carry = agent.init_policy(1)
    actions = []
    for i in range(len(data['image']) - 1):
        obs = {k: data[k][i:i+1] for k in OBSERVATIONS}
        carry, result, _ = policy(carry, obs)
        actions.append(result['action'][0].copy())
        # Compare the same observations under exactly the same previous commands.
        carry = executed_action_carry(carry, data['action'][i:i+1])
    return np.stack(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('weights', 'motion', 'rise', 'arc-park', 'switchback',
                 'arc-park-reference', 'switchback-reference', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    cfg = configuration(SimpleNamespace(model='size1m', logdir=args.out, seed=1,
                                        platform='cpu', batch_size=8, batch_length=64))
    agent = agent_for(cfg, shape)
    path = ROOT/'evidence/transfer/calibration.json'
    calibration = json.loads(path.read_bytes())
    study = dict(weights_sha256=WEIGHTS_SHA256, calibration_sha256=digest(path),
                 gate_sha256=digest(Path(__file__).with_name('camera.py')),
                 check_sha256=digest(__file__), records={})
    for name, sha in sources().items():
        path = (args.motion/name if name.endswith('.npz') else getattr(args, name.replace('-', '_')))
        if digest(path) != sha:
            raise ValueError('Wrong training recording for '+name)
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files if k in (*OBSERVATIONS, 'action')}
        result = dict(sha256=sha, **inspect(data['image'][:-1]))
        if name in ('rise', 'arc-park', 'switchback'):
            direct = load_policy(agent, args.weights, baseline=name != 'rise')
            if name != 'rise':
                apply_calibration(direct, calibration)
            original = decisions(agent, direct, data)
            hybrid = GuidedPolicy(load_policy(agent, args.weights), calibration)
            paired = decisions(agent, hybrid, data)
            np.testing.assert_array_equal(original, paired)
            if any(result[k] != v for k, v in hybrid.stats().items()):
                raise ValueError('Camera selection differed in batch mode')
            result.update(cpu_decisions=len(paired), max_cpu_delta=float(np.max(abs(original-paired))),
                          cpu_action_sha256=hashlib.sha256(paired.tobytes()).hexdigest())
        study['records'][name] = result
        print(name, result, flush=True)
    write_json(args.out/'development.json', study)


if __name__ == '__main__':
    main()
