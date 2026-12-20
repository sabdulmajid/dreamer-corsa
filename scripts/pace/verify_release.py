"""Cross-check RISE v0.3 videos against their source audits. Works offline.

Supply the directory of downloaded MP4s to verify the actual files too.
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / 'evidence/pace'


def read(stem):
    return json.loads((BASE / (stem+'.json')).read_bytes())


def require(ok, filename):
    if not ok:
        raise ValueError(f'Inconsistent evidence for {filename}')


def expected():
    files = {}
    for n in ('01', '02', '03', '04', '35', '55'):
        motion = n.startswith('0')
        stem = ('motion-' if motion else 'dreamer-') + n
        side = read(stem)
        src, = side['sources']
        audit = read(('race'+n if motion else stem)+'-audit')
        if motion:
            lap, video = audit, audit['video']
            log = audit['drive_sha256']
            require(audit['actions'] == audit['exact_replayed_actions'] and
                    audit['inputs'] == ['speed_mps', 'yaw_rate'] and not audit['teacher_enabled']
                    and not audit['autopilot_enabled'] and not audit['project_dirty'], stem)
        else:
            lap, = audit['episodes']
            video = lap
            log = lap['files_sha256']['states.json']
            results = read(stem+'-results')
            replay = read(stem+'-policy-replay-audit')
            training = read('training-check-'+n)
            require(replay['exact_reproduction_passed'] and replay['all_recorded_outputs_exact']
                    and audit['trace_integrity_passed'] and not results['teacher_enabled']
                    and training['native_non_actor_unchanged'] and training['actor_changed']
                    and all(x['checkpoint_sha256'] == src['checkpoint_sha256']
                            for x in (results, replay, training, read(stem+'-feedback'))), stem)
            reel = read('futures-'+n)
            require(reel['source_sha256'] == src['input_video_sha256']
                    and reel['checkpoint_sha256'] == src['checkpoint_sha256']
                    and reel['available'] == reel['requested'] == 6, stem)
            files[f'futures-{n}.mp4'] = reel['video_sha256']
        require(src['input_video_sha256'] == video['native_video_sha256']
                and src['input_log_sha256'] == log
                and src['checkpoint_sha256'] == audit['checkpoint_sha256']
                and side['frames'] == video['native_video_frames_verified'] == lap['actions']+1
                and side['fps'] == 25 and lap['native_ticks'] == 20*lap['actions']
                and src['valid_lap'] == lap['native_valid_lap'] and lap['current_fidelity_verified'], stem)
        if src['valid_lap']:
            ms = lap['native_lap_ms']
            require(src['result'] == f'{ms//60000}:{ms//1000%60:02d}.{ms%1000:03d}', stem)
            if not motion or n == '04':
                profile = read(stem+'-profile')
                require(profile['source_sha256'] == log and sum(profile['sector_ms'])
                        == profile['lap_ms'] == ms, stem)
        files[stem+'.mp4'] = side['output_sha256']
        if n in ('04','55'):
            files['lc26-'+stem+'.mp4'] = src['input_video_sha256']
    for stem, right in [('compare','motion-04'),('compare-dreamer','dreamer-55')]:
        comp = read(stem)
        a,b = comp['sources']
        require(a['input_log_sha256'] == read('baseline-mac')['source_sha256']
                and b['input_video_sha256'] == read(right)['sources'][0]['input_video_sha256']
                and all(0 <= c['start_lap_ms'] < 40 for c in (a,b))
                and comp['frames'] == 28*comp['fps'] == 700, stem)
        files[stem+'.mp4'] = comp['output_sha256']
    return files


def verify(folder=None):
    manifest = read('videos')['files']
    require({n:v['sha256'] for n,v in manifest.items()} == expected(), 'videos.json')
    if folder:
        for name, spec in manifest.items():
            path = folder/name
            with path.open('rb') as stream:
                require(path.stat().st_size == spec['bytes']
                        and hashlib.file_digest(stream, 'sha256').hexdigest() == spec['sha256'], name)
    print('Verified',len(manifest),'video files' if folder else 'video records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?')
    verify(parser.parse_args().folder)
