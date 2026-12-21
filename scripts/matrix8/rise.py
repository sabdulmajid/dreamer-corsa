"""Evaluate or replay the frozen road-edge camera on the bundled RISE layout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from corsa_learning import evaluate, audit_policy
from corsa_learning.policy import PolicyReadout
from scripts.transfer6 import camera


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('drive', 'replay'))
    parser.add_argument('learner', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--platform', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    ckpt = args.learner / 'ckpt'
    actor = ckpt / (ckpt / 'latest').read_text().strip() / 'agent.pkl'
    identity = dict(
        checkpoint_sha256=digest(actor),
        calibration_sha256=digest(args.calibration),
        camera_sha256=digest(camera.__file__),
        launcher_sha256=digest(__file__),
        platform=args.platform, action_readout='mean', seed=1, smoke=args.smoke, training=False,
        track='rwanda_official_short', driver='road-edge-guidance',
        max_steps=25 if args.smoke else 9000,
    )
    expected = {
        'checkpoint_sha256': 'fbcb61adffb392b4a43d38646c28da6195abc87796334433ddbe7ba5f6ecda13',
        'calibration_sha256': '931e64ceca94fe643f74e855b4de343885ab0351c2965db08fef6088f0ab7b2f',
        'camera_sha256': '23ef84d072771f6d25acf0ccc1319deb7f77569a960678c345b6aafdca901cf1',
    }
    if any(identity[k] != v for k, v in expected.items()):
        raise ValueError('Expected the archived weights and camera calibration')
    calibration = json.loads(args.calibration.read_text())

    class RoadEdges(PolicyReadout):
        def __init__(self, agent, mode, visual_adapter):
            super().__init__(agent, mode, visual_adapter)
            if not self.visual or self.mode != 'mean':
                raise ValueError('Missing mean visual policy')
            camera.apply_calibration(self, calibration)
            print('Using road-edge guidance', identity['calibration_sha256'], flush=True)

    # Only in this dedicated process. The archived evaluation code stays intact.
    protocol = args.output / 'camera.json'
    folder = str(args.output / 'train-evaluation')
    options = ['--platform', args.platform, '--checkpoint', str(ckpt)]
    if args.mode == 'drive':
        args.output.mkdir(exist_ok=True)
        with protocol.open('x') as f:
            json.dump(identity, f, indent=2)
        evaluate.PolicyReadout = RoadEdges
        evaluate.main(options + ['--backend', 'game', '--tracks', identity['track'],
            '--logdir', folder, '--episodes', '1', '--seed', '1',
            '--max-episode-steps', str(identity['max_steps']), '--initial-speed-mps', '5',
            '--action-readout', 'mean'])
    else:
        if json.loads(protocol.read_text()) != identity:
            raise ValueError('Cannot replay a different camera, actor or run')
        audit_policy.PolicyReadout = RoadEdges
        audit_policy.main(options + ['--evaluation', folder, '--comparison', 'exact',
            '--output', str(args.output / 'policy-replay-audit.json')])


if __name__ == '__main__':
    main()
