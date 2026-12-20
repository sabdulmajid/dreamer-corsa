"""Offline checks of the motion teaching boundary and forecast timeline."""
from dataclasses import FrozenInstanceError
import hashlib
import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from corsa_learning.centerline_teacher import CenterlineTeacher
from corsa_learning.sequence_data import SequenceBatches
from scripts.distill import fit_world, fit_fresh
from scripts.distill.fit_actor import student_batch
from scripts.distill.fit_camera import measured_speed, envelope, inverse_steer
from scripts.distill.fit_probe import windows, physical_motion, metrics
from scripts.pace.fit_pace_actor import control_labels
from scripts.pace.fit_pace_camera import Pace


def test_default_loader_rejects_foreign_manifest(tmp_path):
    fake = json.loads(fit_world.PROOF.read_bytes())
    fake['track'] = 'other'
    (tmp_path/'manifest.json').write_text(json.dumps(fake))
    with pytest.raises(ValueError, match='verified RISE'):
        fit_world.load_motion(tmp_path)


def test_motion_alignment_excluded_probe_and_no_privileged_arrays(tmp_path, monkeypatch):
    entries = []
    for i in range(1,5):
        path = tmp_path/f'race0{i}.npz'
        np.savez(path, image=np.full((3,64,64,3), i, np.uint8),
                 proprio=np.array([[4.,0],[6.,.1],[7.,.2]],np.float32),
                 is_first=np.array([True,False,False]), is_terminal=np.array([False,False,True]),
                 action=np.array([[.2,.4],[.3,-.8]],np.float32),
                 applied=np.ones((2,20,4)), privileged=np.array([77,88,99]))
        entries.append(dict(file=path.name,observations=3,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    payload = json.dumps(dict(episodes=entries)).encode()
    (tmp_path/'manifest.json').write_bytes(payload)
    monkeypatch.setattr(fit_world,'PROOF',fit_fresh.VerifiedManifest(payload))
    train, used = fit_world.load_motion(tmp_path)
    probe, excluded = fit_world.load_motion(tmp_path,probe=True)
    assert used == entries[1:] and excluded == entries[:1]
    assert {e.episode_index for e in train} == {1,2,3} and probe[0].episode_index == 0
    ep = train[0]
    assert set(ep.data) == {'image','proprio','action','is_first','is_last','is_terminal'}
    assert ep.imitation_mask.tolist() == [True, True, False]
    batch,_ = SequenceBatches([ep],1,3,0,0.).next()
    np.testing.assert_allclose(batch['previous_action'][0],[[0,0],[.2,.4],[.3,-.8]])
    np.testing.assert_array_equal(batch['action'][0,-1],np.zeros(2))
    (tmp_path/'race01.npz').write_bytes(b'altered')
    fit_world.load_motion(tmp_path)
    with pytest.raises(ValueError,match='Changed motion'):
        fit_world.load_motion(tmp_path,probe=True)


@pytest.mark.parametrize('column,value',[('teacher_enabled',True),('track_id','another'),
                                          ('track_split','test'),('mode','native_reference')])
def test_training_sidecar_rejects_wrong_split_mode_or_teacher(column,value):
    info = dict(track_id='rwanda_official_short',track_split='train',mode='agent',teacher_enabled=False)
    rows = [{'info': {**info, column:value}}]
    with pytest.raises(ValueError,match='Unexpected circuit'):
        measured_speed(rows, {'image': np.zeros(1)}, 10.)


def test_teacher_corner_speed_and_acceleration_bounds():
    road = CenterlineTeacher()
    cfg = Pace(max_speed_mps=66., brake_mps2=9.5, acceleration_mps2=9.5)
    typical = np.full(int(road.length),60.)
    typical[100:300] = 19.
    profiles = [typical,typical,np.full_like(typical,90.)]
    v = envelope(road,profiles,cfg,.84)
    assert v[200] <= 19*.84 + 1e-6
    delta = np.roll(v,-1)**2 - v**2
    assert delta.min() >= -2 * cfg.brake_mps2 - 1e-6
    assert delta.max() <= 2 * cfg.acceleration_mps2 + 1e-6
    assert v.max() <= cfg.max_speed_mps


def test_invert_measured_steer_and_yaw():
    motion = np.array([[35., .2], [35., -.2], [21., .1]], np.float32)
    action = np.array([[.25,1.],[-.25,1.],[.01,-.55]],np.float32)
    k = inverse_steer(action,motion)
    demand = np.stack([k*100,np.ones(3)],axis=-1)
    np.testing.assert_allclose(control_labels(demand,motion,66.)[:,0],action[:,0],atol=1e-6)


def test_direct_teacher_suffix_matches_observation():
    idx = np.arange(96, dtype=np.float32)
    features = (idx[:,None], np.stack([idx*.001,idx*.01],axis=-1),
                np.stack([idx+5,idx*.01],axis=-1))
    controls = np.stack([idx[-16:]*.001, -idx[-16:]*.01],axis=-1)
    copied = [x.copy() for x in features]
    latent, camera, motion, commands = student_batch(
        features, controls, np.random.default_rng(0), np.arange(96), 66.)
    assert len(latent) == len(commands) == 256
    rows = latent[-16:,0].astype(int)
    assert np.all(rows>=80)
    np.testing.assert_array_equal(commands[-16:],controls[rows-80])
    np.testing.assert_array_equal(camera[-16:],features[1][rows])
    np.testing.assert_array_equal(motion[-16:],features[2][rows])
    for before,after in zip(copied,features):
        np.testing.assert_array_equal(before,after)


def test_forecast_only_sees_past_observations_and_correct_future_commands():
    ids = np.arange(132)
    data = {k: np.stack([ids,ids],axis=-1) for k in ('proprio','action','image')}
    context,prev,commands,truth = windows(data)
    assert len(commands) == 2
    for lane in range(2):
        start = lane*64
        np.testing.assert_array_equal(context['image'][lane,:,0], np.arange(start,start+32))
        assert prev[lane,0,0] == 0
        np.testing.assert_array_equal(prev[lane,1:,0], np.arange(start,start+31))
        np.testing.assert_array_equal(commands[lane,:,0],np.arange(start+31,start+63))
        np.testing.assert_array_equal(truth['image'][lane,:,0],np.arange(start+32,start+64))


def test_speed_metrics_inverse_symlog_before_physical_units():
    v = np.array([[0., -.2],[82.,.68]],np.float32)
    x = np.sign(v) * np.log1p(np.abs(v))
    decoded = jax.jit(lambda z: physical_motion(z, True))(jax.device_put(x))
    np.testing.assert_allclose(jax.device_get(decoded), v, rtol=1e-6)
    np.testing.assert_array_equal(physical_motion(v,False),v)
    pixels = np.zeros((1,2,2,2,3))
    score = metrics(dict(image=pixels,proprio=v[None]),dict(image=pixels,proprio=np.zeros_like(v[None])))
    np.testing.assert_allclose(score[:,1], [0.,82.*3.6])


def test_fresh_run_cannot_reuse_supplied_arrays_or_edit_reference(tmp_path):
    folder = tmp_path/'untrusted'
    folder.mkdir()
    prior = fit_world.PROOF.read_bytes()
    with pytest.raises(FileExistsError):
        fit_fresh.audit_new_runs(tmp_path,folder)
    assert fit_world.PROOF.read_bytes() == prior
    with pytest.raises(FrozenInstanceError):
        fit_fresh.VerifiedManifest(b'original').payload = b'new'


def test_fresh_recipe_keeps_probe_separate(tmp_path):
    stages = fit_fresh.recipe(SimpleNamespace(
        source_run='worldmodel',runs='runs',dataset=['a','b','c','d'],logdir=tmp_path,smoke=False))
    assert list(stages) == ['world','camera','student','probe','check']
    assert '--dataset' not in stages['world'] and '--logs' not in stages['student']
    assert stages['student'].count('--dataset') == 4
    assert '--source-run' not in stages['probe']


def test_action_ablation_preserves_each_complete_command_window():
    from scripts.distill.fit_check import displace
    commands = np.arange(7*32*2).reshape(7,32,2)
    shifted = displace(commands)
    assert shifted.shape == commands.shape
    assert np.all(shifted[:,0,0] != commands[:,0,0])
    np.testing.assert_array_equal(shifted[np.argsort(shifted[:,0,0])],commands)
    with pytest.raises(ValueError,match='two windows'):
        displace(commands[:1])


def test_named_pace_profiles(tmp_path):
    def options(name):
        return fit_fresh.recipe(SimpleNamespace(
            source_run='worldmodel', runs='runs', dataset=['a','b','c','d'],
            logdir=tmp_path, smoke=False, pace=name))

    for legacy, label in zip('abcd', ('balanced', 'late-brake', 'attack', 'early-brake')):
        assert options(legacy) == options(label)
    early = options('early-brake')
    exit_fit = options('corner-exit')
    sprint = options('sprint')
    assert exit_fit['camera'] == early['camera']
    assert exit_fit['student'] != early['student']
    assert sprint['camera'] != early['camera']
    for stage in ('camera', 'student'):
        assert '--updates' in sprint[stage]
        assert sprint[stage].count('--seed') == 1
    assert '--bend-accel' not in sprint['camera']
    assert '--braking' not in sprint['student']
