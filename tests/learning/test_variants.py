"""Geometry checks, split isolation and causally aligned training samples."""
from base64 import b64encode
import json

import numpy as np
import pytest

from scripts.variants.archive import arrays
from scripts.variants.generate import bench, build, check, family, layout, signature


def test_family_never_splits_parent_or_mirror():
    plan = [family(seed) for seed in range(1000)]
    assert {n for n,s in plan if s=='train'} == {4,5,6}
    assert {n for n,s in plan if s=='validation'} == {7}
    assert {n for n,s in plan if s=='test'} == {8}
    a,b,c = layout(0),layout(0,1),layout(0,1,True)
    assert a['parent_id']==b['parent_id']==c['parent_id'] and c['split']=='train'
    assert len({signature(x) for x in (a,b,c)}) == 3
    assert a==layout(0)
    mirror = {'str':'str','rgt':'lft','lft':'rgt'}
    assert c['segments']==[(mirror[s],*args) for s,*args in b['segments']]


def test_rejected_manually_relabelled_split(tmp_path):
    with pytest.raises(ValueError,match="split"):
        build(tmp_path,{**layout(0),'split':'test'})
    with pytest.raises(ValueError):
        family(-1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('seed',[0,1,2,5,7,20])
def test_both_directions_and_exact_closure(seed):
    report=check(layout(seed)['segments'])
    assert min(report['left_arcs'],report['right_arcs'])>=2
    assert report['closure_m']<.001
    assert report['samples']>=report['length_m']>1000


def test_reject_gap_or_retraced_path():
    with pytest.raises(ValueError,match="Unclosed"):
        check([("str",10),("lft",60,90)])
    with pytest.raises(ValueError,match="overlap"):
        check([("lft",50,90)]*8+[("rgt",50,90)]*4)


def test_bench_can_never_be_training_course():
    course=bench(6000)
    assert course['split']=='bench'
    assert course['segments'][0]==('str',6000)
    assert check(course['segments'])['right_arcs']==0
    with pytest.raises(ValueError):
        bench(-1)


def test_requested_action_precedes_next_frame(tmp_path):
    def row(tick,value,command):
        return json.dumps(dict(tick=tick,rgb=b64encode(bytes([value])*64*64*3).decode(),
                               speed_mps=5+.01*tick,yaw_rad_s=-.1,action=command))+'\n'
    path=tmp_path/'summary.jsonl'
    path.write_text(row(0,7,[.5,.1])+row(20,8,None))
    data=arrays(path,1)
    assert set(data)=={'image','proprio','action'}
    assert data['image'].shape==(2,64,64,3)
    assert data['image'][:,0,0,0].tolist()==[7,8]
    assert data['action'].shape==(1,2)
    assert data['action'][0,0]==.5
    np.testing.assert_allclose(data['proprio'][:,0],[5,5.2])
    path.write_text(row(0,7,[.5,.1])+row(40,8,None))
    with pytest.raises(ValueError,match='misaligned'):
        arrays(path,1)
    path.write_text(row(0,7,[.5,-1.01])+row(20,8,None))
    with pytest.raises(ValueError,match='steering'):
        arrays(path,1)


def test_actor_has_no_route_geometry_or_time_input():
    from scripts.variants.development import observation

    row = dict(image=dict(rgb_base64=b64encode(bytes(64*64*3)).decode()),
               reward=0,terminated=False,truncated=False,
               state=dict(speed_mps=42,yaw_rate=.4,step_id=1,tick=20,position=[2,3,4]),
               info=dict(track_id="one",track_s_m=32))
    original=observation(row)
    assert set(original)=={'image','proprio','reward','is_first','is_last','is_terminal'}
    row['state'].update(step_id=300,tick=6000,position=[-4,1,9])
    row['info'].update(track_id="two",track_s_m=800)
    for key,value in observation(row).items():
        np.testing.assert_array_equal(value,original[key])
    row.update(reward=3)
    with pytest.raises(ValueError,match="Nonzero reward"):
        observation(row)
