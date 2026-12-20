"""Check the public v0.4 results and optionally all downloaded videos. Python 3.11+, offline."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'evidence/distill'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(name):
    return json.loads((DATA/(name+'.json')).read_bytes())


def require(condition, item):
    if not condition:
        raise ValueError(f'Inconsistent public record for {item}')


def verify(folder=None):
    freeze = read('frozen-pair')
    study = read('transfer')
    protocol = read('../../docs/protocols/transfer-v4')
    require(freeze['protocol_sha256'] == digest(ROOT/'docs/protocols/transfer-v4.json')
            and study['freeze_sha256'] == digest(DATA/'frozen-pair.json')
            and study['evaluation_source'] == freeze['evaluation_source'], 'protocol')
    records = {(r['track_id'], r['role']): r for r in study['results']}
    expected = {(t, r) for t in protocol['exposed']+protocol['tests'] for r in protocol['policy_roles']}
    require(set(records) == expected and len(records) == len(study['results']), 'transfer attempts')
    videos = {}
    for (track, role), r in records.items():
        require(r['checkpoint_sha256'] == freeze['learners'][role]['checkpoint_sha256']
                and r['exact_replay'] and not r['native_teacher_enabled'] and r['zero_reward_verified']
                and r['native_video_frames_verified'] == r['policy_rgb_hashes_verified'] == r['actions']+1
                and r['native_ticks'] == 20*r['actions'], (role, track))
        videos[f"{role}-{track.split('_')[0]}.mp4"] = r['native_video_sha256']
    comparison = read('comparison')
    require(comparison['frozen_test_protocol_sha256'] == study['freeze_sha256']
            and [c['track_id'] for c in comparison['chapters']] == protocol['tests'], 'test tracks')
    for chapter in comparison['chapters']:
        require([s['role'] for s in chapter['sources']] == protocol['policy_roles'], 'drivers')
        for source in chapter['sources']:
            row = records[chapter['track_id'], source['role']]
            require(all(source[k] == row[k] for k in ('checkpoint_sha256', 'native_video_sha256',
                    'evaluation_sha256', 'states_sha256')), 'comparison inputs')
    videos['transfer.mp4'] = comparison['output_sha256']
    audit, results, replay = (read('rise-'+k) for k in ('audit','results','policy-replay-audit'))
    lap, = audit['episodes']
    overlay, futures = read('rise-student'), read('futures')
    source, = overlay['sources']
    student = freeze['learners']['student']['checkpoint_sha256']
    require(all(x['checkpoint_sha256'] == student for x in
                (audit, results, replay, source, futures, read('training-check'))), 'RISE identity')
    require(audit['trace_integrity_passed'] and audit['current_fidelity_verified']
            and replay['all_recorded_outputs_exact'] and replay['exact_reproduction_passed']
            and not results['teacher_enabled'] and not results['training_writes']
            and results['audit_sha256'] == digest(DATA/'rise-audit.json')
            and source['input_log_sha256'] == lap['files_sha256']['states.json']
            and lap['native_ticks'] == lap['actions']*20
            and lap['actions']+1 == lap['native_video_frames_verified'] == overlay['frames']
            and lap['native_video_sha256'] == source['input_video_sha256'] == futures['source_sha256']
            and lap['native_valid_lap'] == source['valid_lap'] == audit['lap_claim_ready'], 'RISE drive')
    videos.update({'rise-original.mp4': lap['native_video_sha256'],
                   'rise-student.mp4': overlay['output_sha256'], 'futures.mp4': futures['video_sha256']})
    if lap['native_valid_lap']:
        profile, pair = read('rise-profile'), read('rise-compare')
        teacher, driver = pair['sources']
        require(driver['checkpoint_sha256'] == student and driver['input_video_sha256'] == lap['native_video_sha256']
                and teacher['input_video_sha256'] == read('../pace/race04-audit')['video']['native_video_sha256']
                and profile['source_sha256'] == source['input_log_sha256']
                and sum(profile['sector_ms']) == profile['lap_ms'] == lap['native_lap_ms'], 'timed lap')
        videos['rise-compare.mp4'] = pair['output_sha256']
    manifest = read('videos')['files']
    require(videos == {name: item['sha256'] for name, item in manifest.items()}, 'video manifest')
    if folder:
        for name, sha in videos.items():
            path = folder/name
            require(path.stat().st_size == manifest[name]['bytes'] and digest(path) == sha, name)
    print(f"RISE time in ms: {lap['native_lap_ms']}. Checked {len(records)} transfer runs, "
          f"{len(videos)} video records and {len(videos) if folder else 0} local video files.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?', help='Folder with all release MP4s')
    verify(p.parse_args().folder)
