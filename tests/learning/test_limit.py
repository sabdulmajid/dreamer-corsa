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
