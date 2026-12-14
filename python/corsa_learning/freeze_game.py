"""Bind a RISE evaluation to its exact checkpoint before the first test drive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from corsa_env import ROOT
from corsa_env.game import GAME_TRACK
from .common import source_provenance
from .evaluate import checkpoint_digest, validate_frozen_test


def freeze(run_dir, evaluation_file, output):
    """Do not open a browser, restore a pickle or touch the reserved venue."""
    run_dir, output = Path(run_dir), Path(output)
    if output.exists():
        raise FileExistsError('Use a new directory to retain the original selection')
    protocol = ROOT / 'docs/protocols/actual-game-v2.json'
    declared = json.loads(protocol.read_bytes())
    test = declared['test']
    run = json.loads((run_dir / 'run.json').read_bytes())
    summary = json.loads((run_dir / 'summary.json').read_bytes())
    ckpt = (run_dir / 'ckpt').resolve()
    name = (ckpt / 'latest').read_text().strip()
    folder = (ckpt / name).resolve()
    if folder.parent != ckpt or folder.name != name:
        raise ValueError('Invalid latest checkpoint directory')
    digest = checkpoint_digest(folder)
    data = Path(evaluation_file).read_bytes()
    dev = json.loads(data)
    if (summary.get('status') != 'complete'
            or summary.get('checkpoint_sha256', digest) != digest
            or dev.get('checkpoint_id') != name or dev.get('checkpoint_sha256') != digest
            or dev.get('training_source') != run['source']
            or dev.get('training_source_segments') != run['training_source_segments']
            or dev.get('training_updates') != summary['updates']
            or dev.get('behavior_cloning_updates') != run.get('behavior_cloning_updates', 0)
            or dev.get('teacher_enabled') is not False or dev.get('training_writes') is not False
            or dev.get('episodes') != len(dev['evaluation'])
            or any(r.get('game_evaluation_profile') != 'training' for r in dev['evaluation'])):
        raise ValueError('Development evidence disagrees with the selected run or checkpoint')
    source = source_provenance()
    datasets = sorted({seg['import']['dataset_manifest_sha256']
        for seg in run['training_source_segments']
        if seg.get('import', {}).get('dataset_manifest_sha256')})
    if not datasets or not all(re.fullmatch('[0-9a-f]{64}', value) for value in datasets):
        raise ValueError('Expected a complete set of RISE dataset digests')
    selection = {'schema_version': 1, 'status': 'frozen_before_test',
        'protocol_sha256': hashlib.sha256(protocol.read_bytes()).hexdigest(),
        'checkpoint_sha256': digest, 'checkpoint_id': name,
        'training_project_commit': run['source']['project_commit'],
        'evaluation_project_commit': source['project_commit'],
        'training_dataset_manifest_sha256': datasets,
        'native_dreamer_update_count': summary['updates'],
        'imitation_update_count': run.get('behavior_cloning_updates', 0),
        'selected_rise_development_result': {'path': 'rise-evaluation.json',
            'sha256': hashlib.sha256(data).hexdigest(), 'track_id': GAME_TRACK,
            'checkpoint_sha256': digest}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        draft = Path(scratch) / 'selection'
        draft.mkdir()
        (draft / 'rise-evaluation.json').write_bytes(data)
        record = draft / 'freeze.json'
        record.write_text(json.dumps(selection, indent=2, allow_nan=False) + '\n')
        args = SimpleNamespace(heldout_protocol=str(record), backend=run['backend'],
            tracks=test['track_id'], episodes=test['episodes'], action_readout=test['action_readout'],
            seed=test['policy_seed'], max_episode_steps=test['max_episode_steps'],
            initial_speed_mps=test['initial_speed_mps'], size=run['size'], predictions=True,
            prediction_start_steps=declared['prediction']['sequence_prefix_start_steps'], no_video=False)
        validated = validate_frozen_test(args, run, digest, name, summary['updates'], source)
        draft.rename(output)
    return validated['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Directory with run.json, summary.json and ckpt/')
    parser.add_argument('--development', type=Path, required=True, help='Selected RISE evaluation.json')
    parser.add_argument('--output', type=Path, required=True, help='New selection directory')
    args = parser.parse_args()
    print(json.dumps({'freeze_sha256': freeze(args.run, args.development, args.output)}))


if __name__ == '__main__':
    main()
