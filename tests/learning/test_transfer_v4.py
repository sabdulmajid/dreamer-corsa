"""Transfer guards. These tests do not start the browser or score a lap."""
import json
from types import SimpleNamespace

import pytest

from corsa_env.game import GameEnv
from corsa_env.game_profiles import (TRANSFER_PROFILE, TRAIN_APP_COMMIT,
    validate_evaluation_profile, transfer_venues)
from corsa_learning import transfer


def test_split_is_by_venue():
    spec = transfer.read(transfer.PROTOCOL)
    tracks = transfer_venues()['tracks']
    assert len(spec['tests']) == 2
    assert {tracks[k]['venue_id'] for k in spec['tests']} == {'sachsenring', 'okayama'}
    assert 'spielberg_inner' in spec['exposed']
    assert set(spec['tests']).isdisjoint([*spec['exposed'], spec['training_track']])
    assert spec['prediction_probe'] not in spec['motion_training']


@pytest.mark.parametrize('option', [
    dict(tracks=['rwanda_official_short']), dict(mode='native_reference'),
    dict(random_start=True), dict(initial_speed_mps=8), dict(size=128)])
def test_isolation(option):
    with pytest.raises(ValueError):
        GameEnv(evaluation_profile=TRANSFER_PROFILE, **dict({'tracks':['okayama_piper']}, **option))


def test_only_venue_fields_can_change():
    def profile(track):
        return dict(track_id=track, fidelity=dict(actual_track_id=track,
                    authored_track_children=3), vehicle='lc26')
    train = profile('rwanda_official_short')
    observed = profile('sachsenring_short')
    validate_evaluation_profile(train, observed, TRANSFER_PROFILE)
    with pytest.raises(ValueError):
        validate_evaluation_profile(train, dict(observed, vehicle='another'), TRANSFER_PROFILE)
    with pytest.raises(ValueError):
        validate_evaluation_profile(train, profile('rwanda_official'), TRANSFER_PROFILE)


def test_reject_motion_data_overlap_or_missing_updates():
    data = transfer.read(transfer.MOTION)['episodes']
    stage = dict(stage_type='rise_motion_dynamics', data=data[1:], world_updates=1,
                 before=dict.fromkeys(('enc/', 'dyn/', 'dec/'), 'a'),
                 after=dict.fromkeys(('enc/', 'dyn/', 'dec/'), 'b'))
    run = dict(training_source_segments=[stage])
    transfer.validate_data(run)
    stage.update(data=data)
    with pytest.raises(ValueError):
        transfer.validate_data(run)
    stage.update(data=data[1:], world_updates=0)
    with pytest.raises(ValueError):
        transfer.validate_data(run)


def test_no_post_freeze_substitution(tmp_path, monkeypatch):
    spec = transfer.read(transfer.PROTOCOL)
    frozen = tmp_path/'pair.json'
    source = dict(project_has_uncommitted_changes=False, simulator_commit=TRAIN_APP_COMMIT)
    student = dict(checkpoint_sha256='student')
    baseline = dict(checkpoint_sha256=spec['frozen_baseline_sha256'])
    learners = dict(student=student, baseline=baseline)
    frozen.write_text(json.dumps(dict(learners=learners, status='frozen_before_transfer',
                                      **transfer.pins(source))))
    monkeypatch.setattr(transfer,'identity',lambda x: baseline)
    args = SimpleNamespace(heldout_protocol=frozen, tracks='okayama_piper',
        game_url='http://localhost:3000/play?track=okayama_piper&research=1',
        game_evaluation_profile=TRANSFER_PROFILE, checkpoint=tmp_path/'ckpt', **spec['settings'])
    key = baseline['checkpoint_sha256']
    assert transfer.authorize(args,key,source)['role'] == 'baseline'
    with pytest.raises(ValueError):
        transfer.authorize(args,'substituted',source)
    for field, bad in [('tracks','spielberg_inner'), ('seed',2), ('episodes',2),
                       ('action_readout','sample'), ('no_video',True), ('size',32)]:
        changed = SimpleNamespace(**{**vars(args), field: bad})
        with pytest.raises(ValueError):
            transfer.authorize(changed,key,source)
    record = transfer.read(frozen)
    record['learners'] = dict(baseline=student, student=baseline)
    frozen.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='roles'):
        transfer.authorize(args,key,source)
