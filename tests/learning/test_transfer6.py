"""The transfer branch can only see pixels. Test circuits must remain separate."""
from base64 import b64encode
import inspect
import numpy as np
import pytest

from scripts.transfer6.camera import centers, estimate
from scripts.transfer6.fit import fit
from scripts.transfer6.drive import course_record, observation
from scripts.variants.generate import family


def road(offset):
    image = np.zeros((64,64,3),np.uint8)
    for i, half in enumerate((7,10,13)):
        middle = 32+offset
        image[i+20, middle-half-half//2:middle-half, 1] = 80
        image[i+20, middle+half:middle+half+half//2, 1] = 80
    return image


def test_image_projection_and_reflection():
    batch = np.array([road(i) for i in (-5,0,5)])
    calibration = {'gains':[.1,.16,.08], 'cruise':30.}
    x = centers(batch)
    np.testing.assert_allclose(x, np.array([[-5]*3,[0]*3,[5]*3]),atol=.1)
    y = estimate(batch,calibration)
    np.testing.assert_allclose(estimate(batch[:,:,::-1],calibration), y*[-1,1],atol=1e-5)
    assert y[0,0]<0<y[2,0] and y[1,1]>y[0,1]
    assert tuple(inspect.signature(estimate).parameters)==('images','calibration')
    with pytest.raises(ValueError):
        centers(batch.astype(float))


def test_calibration_preserves_symmetry_and_ignores_unused_pixels():
    batch = np.array([road(i) for i in (-5,0,5)])
    calibration = fit(centers(batch), np.array([-1.,0.,1.]), np.array([22.,24.,26.]))
    result = estimate(batch,calibration)
    assert np.isclose(result[1,0], 0) and result[1,1]==9.
    batch[:,:20] = 255
    batch[:,23:] = 255
    np.testing.assert_array_equal(result, estimate(batch,calibration))


def test_sensor_allowlist_and_no_progress_channel():
    row = dict(image={'rgb_base64':b64encode(road(2).tobytes())},state=dict(
        speed_mps=15, yaw_rate=.05, step_id=12),reward=0,terminated=False,truncated=False)
    first = observation(row)
    row['state'].update(position=[100, 100, 100],tick=345,step_id=90)
    row['info'] = dict(track_s_m=123, lateral_offset_m=5, track_id='private')
    second = observation(row)
    assert first.keys()==second.keys()=={'image','proprio','reward','is_first','is_last','is_terminal'}
    for k in first:
        np.testing.assert_array_equal(first[k], second[k])
    row['reward']=1
    with pytest.raises(ValueError):
        observation(row)


def test_disjoint_split_without_constructing_test_geometry(tmp_path):
    from scripts.transfer6.drive import TEST
    assert all(family(seed)==(8,'test') for seed in TEST)
    (tmp_path/'manifest.json').write_text('{"seed": 0}')
    with pytest.raises(ValueError, match='Unregistered seed'):
        course_record(tmp_path,True)
    (tmp_path/'manifest.json').write_text('{"seed": 9}')
    with pytest.raises(ValueError, match='Unregistered seed'):
        course_record(tmp_path,False)


def test_attempt_is_consumed_before_driving_and_hash_matches_file(tmp_path):
    from scripts.transfer6.drive import claim, digest, freeze_digest, save
    plan = dict(trials=1, drivers=['d','calibrated'])
    save(tmp_path/'freeze.json',plan)
    assert freeze_digest(plan)==digest(tmp_path/'freeze.json')
    meta = dict(track_id='example',parent_id='parent')
    claim(tmp_path,meta,'d',plan)
    with pytest.raises(FileExistsError):
        claim(tmp_path,meta,'d',plan)
    claim(tmp_path,meta,'calibrated',plan)


def test_plan_matches_registered_captures_and_test_seeds():
    from scripts.transfer6.drive import DATA, DRIVERS, ROOT, TEST, read
    plan = read(ROOT/'evidence/transfer/plan.json')
    assert {item['seed']:item['mirror'] for item in plan['test']}==TEST
    assert tuple(plan['drivers'])==DRIVERS
    assert tuple(item['data_sha256'] for item in plan['training'])==tuple(DATA.values())
    assert sum(item['transitions'] for item in plan['training'])==5363
