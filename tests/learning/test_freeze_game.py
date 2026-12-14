import hashlib
import json
import pytest
from corsa_env.game import GAME_TRACK
from corsa_env.game_profiles import TRAIN_APP_COMMIT
from corsa_learning import freeze_game


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    root = tmp_path / 'learner'
    weights = root / 'ckpt/checkpoint-test'
    weights.mkdir(parents=True)
    (weights.parent / 'latest').write_text(weights.name)
    (weights / 'agent.pkl').write_bytes(b'placeholder, never deserialized')
    digest = hashlib.sha256((weights / 'agent.pkl').read_bytes()).hexdigest()
    source = {'project_commit': 'a' * 40, 'simulator_commit': TRAIN_APP_COMMIT,
              'project_has_uncommitted_changes': False}
    monkeypatch.setattr(freeze_game, 'source_provenance', lambda: {**source, 'project_commit': 'b' * 40})
    history = [{'source': source, 'import': {'dataset_manifest_sha256': c * 64}} for c in 'dcd']
    run = {'source': source, 'size': 64, 'backend': 'game', 'tracks': GAME_TRACK,
           'training_source_segments': history, 'behavior_cloning_updates': 10}
    (root / 'run.json').write_text(json.dumps(run))
    (root / 'summary.json').write_text(json.dumps({'status': 'complete', 'updates': 17,
                                                  'checkpoint_sha256': digest}))
    development = {'backend': 'game', 'checkpoint_id': weights.name, 'checkpoint_sha256': digest,
        'training_updates': 17, 'training_source': source, 'training_source_segments': history,
        'behavior_cloning_updates': 10, 'action_readout': 'mean', 'teacher_enabled': False,
        'training_writes': False, 'episodes': 1,
        'evaluation': [{'track_id': GAME_TRACK, 'game_evaluation_profile': 'training'}]}
    path = tmp_path / 'evaluation.json'
    path.write_bytes(json.dumps(development).encode() + b'\r\n')
    return root, path, tmp_path / 'selected'


def test_freeze_exact_bytes_deduplicated_imports_and_no_overwrite(candidate):
    _, path, output = candidate
    digest = freeze_game.freeze(*candidate)
    record = (output / 'freeze.json').read_bytes()
    assert hashlib.sha256(record).hexdigest() == digest
    assert (output / 'rise-evaluation.json').read_bytes() == path.read_bytes()
    result = json.loads(record)
    assert result['training_dataset_manifest_sha256'] == ['c' * 64, 'd' * 64]
    assert result['evaluation_project_commit'] == 'b' * 40
    with pytest.raises(FileExistsError):
        freeze_game.freeze(*candidate)


@pytest.mark.parametrize('changes', [{'teacher_enabled': True}, {'training_writes': True},
    {'action_readout': 'sample'}, {'training_updates': 18}, {'behavior_cloning_updates': 99},
    {'training_source_segments': []}, {'checkpoint_id': 'changed'},
    {'evaluation': [{'track_id': 'different', 'game_evaluation_profile': 'training'}]}])
def test_ineligible_selection_never_exported(candidate, changes):
    _, path, output = candidate
    path.write_text(json.dumps({**json.loads(path.read_bytes()), **changes}))
    with pytest.raises(ValueError):
        freeze_game.freeze(*candidate)
    assert not output.exists()


def test_modified_weights_never_selected(candidate):
    root, _, output = candidate
    (root / 'ckpt/checkpoint-test/agent.pkl').write_bytes(b'different weights')
    with pytest.raises(ValueError, match='checkpoint'):
        freeze_game.freeze(*candidate)
    assert not output.exists()
