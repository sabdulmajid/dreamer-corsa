"""Training labels and open-loop motion prediction in the RISE pace experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.limit.motion import design, evaluate, fit, rollout
from scripts.pace.fit_pace_actor import control_labels

ROOT = Path(__file__).resolve().parents[2]


def test_comparison_source_and_seed():
    plan = json.loads((ROOT/'evidence/limit/plan.json').read_bytes())
    assert plan['training_circuit_only'] and plan['track']=='rwanda_official_short'
    assert plan['evaluation_seed']==1 and plan['output']=='mean'
    assert list(plan['profiles'])==['a','b','c']
    for path,expected in plan['training_files_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected


def test_higher_lateral_budget_opens_pedal_without_changing_steering():
    curve = np.array([[1.5, 45], [-1.5,45], [0, 45.]])
    state = np.array([[36.,0],[36.,0],[80.,0]])
    original = control_labels(curve, state, 85.)
    tuned = control_labels(curve, state, 85., 26.,.24)
    assert np.array_equal(original[:,0],tuned[:,0])
    assert original[0,1]<0<tuned[0,1]
    assert tuned[0,0]==-tuned[1,0]
    assert tuned[-1,1]<0 and np.max(np.abs(tuned))<=1.


def test_causal_motion_and_control_alignment():
    rng = np.random.default_rng(7)
    prev = np.zeros((2,32,2))
    context = np.zeros_like(prev)
    actions = rng.normal(size=(2,32,2))*.2
    d = design(context,context,actions,prev)
    weights = fit(d,actions*.02)
    before = rollout(weights,context,prev,actions)
    actions[:,13:,1] += .7
    after = rollout(weights,context,prev,actions)
    np.testing.assert_array_equal(before[:,:13],after[:,:13])
    assert not np.array_equal(before[:,13:],after[:,13:])
    assert np.isfinite(after).all()


def test_probe_never_sees_future_sensors():
    data = dict(image=np.zeros((128,2,2,3),np.uint8),
                proprio=np.zeros((128,2)),action=np.zeros((128,2)))
    data['image'][32:64]=1
    data['proprio'][32:64]=[5.,.2]
    count = design(*(np.zeros((1,2)) for _ in range(4))).shape[-1]
    weights = dict(action_motion=np.zeros((count,2)),augmented=np.zeros((count+2,2)))
    def imagine(obs,prev,act,seed):
        assert not obs['image'].any() and not obs['proprio'].any()
        return np.zeros((2,32,2))
    result = evaluate(data,weights,imagine)
    assert result['disjoint_windows']==2
    assert result['augmented']['mean']['speed_mae_kmh']==9.
    for name,row in result['augmented']['steps'].items():
        np.testing.assert_allclose(list(row.values()),list(result['repeat_last']['steps'][name].values()))


def test_development_counts_keep_whole_windows():
    from scripts.limit.expand import datasets
    def example(n,start):
        return (np.arange(start,start+n).reshape(n,1,1),)*3
    data = datasets(example(8,0),example(3,20))
    assert [len(a[0]) for a in data.values()]==[8,8,11]
    assert data['equal_count'][0][-3:].ravel().tolist()==[20,21,22]
    assert len(np.unique(data['equal_count'][0]))==8


def test_new_runs_keep_profile_controls_out_of_evaluation(tmp_path):
    from types import SimpleNamespace
    from scripts.distill.fit_fresh import recipe
    args = SimpleNamespace(source_run='world', runs='runs', dataset=['a','b','c','d'],
                           logdir=tmp_path,smoke=False,pace=None)
    old = recipe(args)
    for profile in 'abc':
        args.pace=profile
        new = recipe(args)
        for name in ('world','probe','check'):
            assert old[name]==new[name]
        assert '--fraction' in new['camera'] and '--fraction' not in new['student']
        assert '--bend-accel' in new['student'] and '--bend-accel' not in new['camera']
        assert '9500' in new['student'] and '11500' in new['camera']
    args.smoke=True
    tiny=recipe(args)
    for name in ('student','camera'):
        assert tiny[name].count('--updates')==1
        assert tiny[name][tiny[name].index('--updates')+1]=='4'


def test_world_adaptation_streams_are_causal_and_disjoint():
    from scripts.limit.adapt import blocks, paired
    def drive(n, value):
        return dict(image=np.full((n,1,1,3),value,np.uint8),
                    proprio=np.full((n,2),value,np.float32),
                    action=np.tile(np.arange(1,n,dtype=np.float32)[:,None],(1,2)))
    observed=blocks(drive(193,1))
    extra=blocks(drive(64,2))
    assert observed['image'].shape[:2]==(3,64)
    assert observed['is_first'].sum()==3 and observed['is_first'][:,0].all()
    assert (observed['previous_action'][:,0]==0).all()
    np.testing.assert_array_equal(observed['previous_action'][:,32,0],[32,96,160])
    np.testing.assert_array_equal(observed['previous_action'][:,-1,0],[63,127,191])
    pair=paired(observed,extra)
    changed=pair['mixed']['image'][:,0,0,0,0]==2
    assert changed.sum()==1 and (pair['rise']['image']==1).all()
    for key in observed:
        np.testing.assert_array_equal(pair['mixed'][key][changed],extra[key])
        np.testing.assert_array_equal(pair['mixed'][key][~changed],observed[key][~changed])


def test_straight_modes_keep_same_synthetic_road():
    proofs=[json.loads((ROOT/f'evidence/limit/{n}.json').read_bytes()) for n in
            ['straight','straight-x','straight-rise','straight-rise-x']]
    assert len({r['road_sha256'] for r in proofs})==1
    assert len({r['mesh_sha256'] for r in proofs})==1
    for i,r in enumerate(proofs):
        assert r['base_altitude_m']==(0 if i<2 else 1328)
        assert r['overtaking_rules']=='straight-mode-2026'
        assert (r['low_drag_seconds']>0)==r['requested_low_drag_when_available']==bool(i%2)
        assert r['split']=='bench' and not r['policy'] and not r['timed_lap']
        assert r['milestones'][0]['battery_kj']==4000
        assert r['milestones'][-1]['m']>=6000
        assert r['peak']['speed_kmh']>=max(s['speed_kmh'] for s in r['milestones'])


def test_published_comparison_and_attempt_integrity(monkeypatch):
    import pytest
    from scripts.limit import verify
    verify.verify()
    original=verify.read
    def incorrect(name):
        result=original(name)
        if name=='b/compact':
            result['clean_lap']=True
        return result
    monkeypatch.setattr(verify,'read',incorrect)
    with pytest.raises(ValueError,match='b audit'):
        verify.verify()


def test_published_comparison_rejects_relabelled_replay(monkeypatch):
    import pytest
    from scripts.limit import verify
    original=verify.read
    def incorrect(name):
        result=original(name)
        if name=='d/policy-replay-audit':
            result['input_sha256'][0]['sha256']='0'*64
        return result
    monkeypatch.setattr(verify,'read',incorrect)
    with pytest.raises(ValueError,match='d replay inputs'):
        verify.verify()
