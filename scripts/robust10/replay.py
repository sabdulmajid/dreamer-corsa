"""Run one policy on Motion 01. Always feed the preceding recorded command."""
import argparse
import json
from pathlib import Path

import numpy as np
import portal

from corsa_learning.policy import executed_action_carry
from scripts.distill.fit_world import load_motion
from scripts.robust10.drive import EVIDENCE, MODEL, PLAN, ROOT, digest, initialize, read
from scripts.robust10.sensor import Controller, Faults
from scripts.robust10.verify import check, verify_freeze


def run(args):
    plan, freeze = read(PLAN), read(EVIDENCE / 'freeze.json')
    verify_freeze(plan, freeze)
    f = args.weights / f'full-{args.seed}.npz'
    w = args.weights / MODEL
    check(digest(f) == freeze['weights_sha256'][str(args.seed)]
          and digest(w) == freeze['model_sha256'], 'Wrong driver or repair model')
    episodes, sources = load_motion(args.motion, probe=True)
    reference = read(ROOT / 'evidence/memory9/replay.json')
    check(len(episodes) == 1 and sources[0]['sha256'] == reference['probe_sha256']
          and sources[0]['sha256'] not in reference['motion'], 'Test recording changed')
    recording = episodes[0].data
    target = recording['action'][:-1]
    n = len(target)
    ends = range(64, n + 1, 64)
    faults = Faults([dict(start=i-8, steps=8, kind='black') for i in ends]
                    if args.condition == 'black' else [])
    out = args.out / f'{args.seed}-{args.arm}-{args.condition}'
    out.mkdir(parents=True, exist_ok=False)
    portal.setup(ipv6=False)
    base, carry = initialize(f, out.resolve())
    policy = Controller(args.arm, base, w)
    commands, flagged = [], []
    for i in range(n):
        image, _ = faults.apply(i, recording['image'][i])
        obs = {k: recording[k][i] for k in ('proprio', 'is_first', 'is_terminal', 'is_last')}
        obs.update(image=image, reward=np.float32(0))
        carry, prediction, bad = policy.step(carry, obs)
        commands.append(prediction)
        flagged.append(bad)
        # Only *after* the current command has been predicted. This is a replay.
        carry = executed_action_carry(carry, target[i:i+1])
    pred = np.stack(commands)
    bad = np.asarray(flagged, bool)
    diff = np.abs(pred.astype(np.float64) - target)
    mask = np.zeros(n, bool)
    for i in ends:
        mask[i-8:i] = True

    def stats(slice_):
        brake = target[slice_, 1] < 0
        request = pred[slice_, 1]
        return [len(brake), int(brake.sum()), int((brake & (request >= 0)).sum()),
                int((~brake & (request < 0)).sum()), int((brake & (request >= .99)).sum()),
                int(bad[slice_].sum()), *diff[slice_].sum(0).tolist()]

    archive = out / 'signals.npz'
    np.savez(archive, commands=pred, detected=bad, mask=mask, target=target)
    row = dict(fit_seed=args.seed, arm=args.arm, condition=args.condition, frames=n,
               inputs_sha256=sources[0]['sha256'], signals_sha256=digest(archive),
               source_sha256=digest(Path(__file__)), freeze_sha256=digest(EVIDENCE / 'freeze.json'),
               windows=[stats(slice(i-8, i)) for i in ends], other=stats(~mask))
    path = out / 'result.json'
    path.write_text(json.dumps(row, allow_nan=False, indent=2) + '\n')
    print(out.name, np.sum(row['windows'], axis=0).round(4).tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('weights', 'motion', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--arm', choices=read(PLAN)['arms'], required=True)
    parser.add_argument('--seed', type=int, choices=read(PLAN)['fit_seeds'], required=True)
    parser.add_argument('--condition', choices=('clean', 'black'), required=True)
    run(parser.parse_args())
