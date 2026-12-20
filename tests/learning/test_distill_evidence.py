"""Public numerical evidence and independent checks of the transfer analysis."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from corsa_learning.transfer import MOTION, PROTOCOL, digest, read
from scripts.distill.audit_transfer import measure
from scripts.distill.paired import clips, compare

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'evidence/distill'


def test_release_links_the_frozen_pair_and_all_drives():
    pair = read(DATA/'frozen-pair.json')
    study = read(PROTOCOL)
    report = read(DATA/'transfer.json')
    assert pair['protocol_sha256'] == digest(PROTOCOL)
    assert pair['venues_sha256'] == digest(ROOT/'scripts/distill/venues.json')
    assert pair['motion_manifest_sha256'] == digest(MOTION)
    assert report['freeze_sha256'] == digest(DATA/'frozen-pair.json')
    assert report['evaluation_source'] == pair['evaluation_source']
    checks = read(DATA/'training-check.json')
    assert checks['checkpoint_sha256'] == pair['learners']['student']['checkpoint_sha256']
    assert checks['world_training_data'] == read(MOTION)['episodes'][1:]
    assert read(DATA/'probe.json')['archive_sha256'] == read(MOTION)['episodes'][0]['sha256']
    # The published hashes refer to the v0.4 source. v0.5 adds training-only
    # arguments to two of these files. Check their active hashes separately.
    active = read(ROOT/'evidence/limit/plan.json')['training_files_sha256']
    for script, checksum in checks['scripts'].items():
        path = 'scripts/distill/'+script
        assert digest(ROOT/path) == active.get(path, checksum)
    assert [(r['role'],r['track_id']) for r in report['results']] == [
        (role,track) for role in study['policy_roles'] for track in study['exposed']+study['tests']]
    for row in report['results']:
        assert row['checkpoint_sha256'] == pair['learners'][row['role']]['checkpoint_sha256']
        assert row['exact_replay'] and row['zero_reward_verified'] and not row['native_teacher_enabled']
        assert row['policy_rgb_hashes_verified'] == row['native_video_frames_verified'] == row['actions'] + 1
        assert row['native_ticks'] == row['actions'] * 20
        assert row['native_valid_lap'] == (row['native_lap_ms'] is not None)
    paired = read(DATA/'paired.json')
    assert paired['audit_sha256'] == digest(DATA/'transfer.json')
    assert paired['groups'] == [
        dict(recording=r['role']+'-'+r['track_id'], windows=(r['actions']+1)//64)
        for r in report['results'] if r['split']=='test']


@pytest.mark.parametrize('out,progress,distance', [(True,90,0), (False,340,240), (False,1200,1000)])
def test_approach_does_not_count(out, progress, distance):
    first = dict(native_out_lap=True, track_length_m=1000, track_s_m=900)
    last = dict(native_out_lap=out, valid_progress_m=progress, first_failure_tick=None,
                off_track_time_s=0, wall_contact_time_s=0)
    rows = [dict(info=info, state=dict(speed_mps=12)) for info in [first,last]]
    assert measure(rows)['on_road_timed_m'] == distance


def test_clips_cannot_cross_a_reset_or_accept_changed_input(tmp_path):
    records = [dict(split='exposed')]
    for track, frames, value in [('a', 127, 3), ('b', 129, 7)]:
        folder = tmp_path/('student-'+track)/'episode-000'
        folder.mkdir(parents=True)
        recording = folder/'trajectory.npz'
        np.savez(recording, image=np.full((frames,2,2,3),value,np.uint8),
                 proprio=np.zeros((frames,2)), action=np.ones((frames-1,2)))
        records.append(dict(role='student', track_id=track, split='test', exact_replay=True,
                            trajectory_sha256=digest(recording)))
    (obs, prev, commands, truth), groups = clips(records, tmp_path)
    assert [g['windows'] for g in groups] == [1,2]
    assert np.all(prev[:,0]==0) and np.all(commands==1)
    assert list(truth['image'][:,0,0,0,0]) == [3,7,7]
    assert compare(truth, [obs], groups)['mean']['rgb_mae_0_255'] == 0
    recording.write_bytes(b'changed')
    with pytest.raises(ValueError, match='altered'):
        clips(records, tmp_path)


def test_archived_fitting_sources_at_published_revision():
    # A shallow checkout or source archive may lack earlier Git objects.
    rev = 'e7c095682405e516c1e4b8cf844e149defa47b4d'
    if not shutil.which('git') or subprocess.run(
            ['git', 'cat-file', '-e', rev], cwd=ROOT, capture_output=True).returncode:
        pytest.skip('Requires Git history through the v0.4.0 release')
    for script, checksum in read(DATA/'training-check.json')['scripts'].items():
        blob = subprocess.check_output(['git','show',f'{rev}:scripts/distill/{script}'],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == checksum
