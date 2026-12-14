"""Copy bounded public evaluation evidence into a portable static viewer."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def file_digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_native_recording(folder, result, evaluation):
    """Require recorded game frames and matching labels before presentation."""
    if evaluation.get('teacher_enabled') is not False:
        raise ValueError('A learned game evaluation must disable the teacher')
    info = result['final_info']
    fidelity = info.get('fidelity', {})
    if (info.get('environment') != 'actual_librecorsa_drive_session_v1'
            or info.get('teacher_enabled') is not False
            or info.get('native_ai_execution_enabled') is not False
            or info.get('ai_autopilot') is not False
            or fidelity.get('original_car_mesh_loaded') is not True
            or fidelity.get('original_track_mesh_loaded') is not True
            or fidelity.get('procedural_fallback_visible') is not False):
        raise ValueError('Original game assets and sole learned control are required')
    required = ['native-canvas.mp4', 'native-canvas-frames.jsonl',
                'native-canvas.json', 'annotated-native-canvas.mp4',
                'annotated-native-canvas.json']
    for name in required:
        if not (folder / name).is_file():
            raise ValueError(f'Missing original-game evidence: {name}. Run annotate_game.py first.')
    annotation = json.loads((folder / 'annotated-native-canvas.json').read_text())
    checks = {
        'source_video_sha256': 'native-canvas.mp4',
        'capture_sidecar_sha256': 'native-canvas-frames.jsonl',
        'states_sha256': 'states.json',
        'video_sha256': 'annotated-native-canvas.mp4',
    }
    if (annotation.get('kind') != 'annotated_original_game_capture'
            or annotation.get('checkpoint_sha256') != evaluation['checkpoint_sha256']
            or annotation.get('frames') != result['steps'] + 1
            or annotation.get('fps') != 25
            or annotation.get('replacement_geometry') is not False
            or annotation.get('physics_reexecuted') is not False
            or annotation.get('frame_interpolation') is not False
            or annotation.get('result') != result):
        raise ValueError('Native recording annotation does not match this evaluation')
    for field, name in checks.items():
        if annotation.get(field) != file_digest(folder / name):
            raise ValueError(f'Native evidence changed after annotation: {name}')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interpretation', required=True,
        help='Plain statement of what this evaluation establishes and its limits')
    args = parser.parse_args()
    source, target = args.evaluation.resolve(), args.output.resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError('Use a separate output directory')
    if target.exists() and any(target.iterdir()):
        raise ValueError('Output directory must be empty; do not overwrite published evidence')
    evaluation = json.loads((source / 'evaluation.json').read_text())
    if evaluation['backend'] not in ('sim', 'game'):
        raise ValueError('Only recorded simulator evaluation belongs in the driving viewer')
    actual_game = evaluation['backend'] == 'game'
    target.mkdir(parents=True, exist_ok=True)
    template = (ROOT / 'packages/viewer/index.html').read_text()
    shutil.copyfile(source / 'evaluation.json', target / 'evaluation.json')
    for name in ('frozen-test-protocol.json', 'heldout-app-source.json', 'selected-rise-evaluation.json'):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    manifest = {key: evaluation[key] for key in
        ['policy', 'checkpoint_sha256', 'training_updates', 'dreamer_sha', 'backend']}
    manifest.update(action_readout=evaluation.get('action_readout', 'sample'),
        behavior_cloning_assisted=evaluation.get('behavior_cloning_assisted', False),
        behavior_cloning_updates=evaluation.get('behavior_cloning_updates', 0),
        demonstration_assisted=evaluation.get('demonstration_assisted', False))
    manifest.update(format_version=2, interpretation=args.interpretation,
        environment_label=('Original LibreCorsa game' if actual_game else 'Historical simplified simulator'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_has_uncommitted_changes=bool(subprocess.check_output(
            ['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
        episodes=[], files={})
    for folder in sorted(source.glob('episode-*')):
        if not folder.is_dir():
            continue
        result = json.loads((folder / 'result.json').read_text())
        info = result['final_info']
        if info.get('mode') != 'agent' or info.get('controller_kind') != 'external_agent':
            raise ValueError('Reference controller found in learned-policy evidence')
        if actual_game:
            verify_native_recording(folder, result, evaluation)
        dest = target / folder.name
        dest.mkdir()
        names = ['result.json','states.json','trajectory.npz','actual.mp4',
                 'prediction.json','predicted-vs-actual.mp4','prediction-report.npz']
        if actual_game:
            names += ['native-canvas.mp4', 'native-canvas-frames.jsonl', 'native-canvas.json',
                      'native-start.png', 'native-start.json', 'native-end.png', 'native-end.json',
                      'native-midlap.png', 'native-midlap.json',
                      'annotated-native-canvas.mp4', 'annotated-native-canvas.json']
        else:
            names += ['spectator.mp4', 'spectator.json']
        for name in names:
            if (folder / name).is_file():
                shutil.copyfile(folder / name, dest / name)
        row = {'id': folder.name, 'result': result,
            'result_path': f'{folder.name}/result.json', 'states': f'{folder.name}/states.json',
            'actual': f'{folder.name}/actual.mp4'}
        if not (dest / 'actual.mp4').is_file():
            raise ValueError('Each published episode needs its continuous policy-camera video')
        if (dest / 'spectator.mp4').is_file():
            row['spectator'] = f'{folder.name}/spectator.mp4'
        if actual_game:
            row.update(native_video=f'{folder.name}/native-canvas.mp4',
                annotated_native_video=f'{folder.name}/annotated-native-canvas.mp4',
                native_capture_index=f'{folder.name}/native-canvas-frames.jsonl')
        if (dest / 'prediction.json').is_file():
            row.update(prediction=json.loads((dest / 'prediction.json').read_text()),
                prediction_metadata=f'{folder.name}/prediction.json',
                prediction_video=f'{folder.name}/predicted-vs-actual.mp4')
        index_file = folder / 'prediction-index.json'
        if index_file.is_file():
            index = json.loads(index_file.read_text())
            shutil.copyfile(index_file, dest / index_file.name)
            row['prediction_windows'] = []
            for window in index['windows']:
                item = dict(window)
                for key in ['metadata_path', 'video_path', 'arrays_path']:
                    relative = window.get(key)
                    if relative is None:
                        continue
                    file = (folder / relative).resolve()
                    if folder.resolve() not in file.parents or not file.is_file():
                        raise ValueError(f'Invalid prediction artifact: {relative}')
                    copied = dest / file.relative_to(folder.resolve())
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, copied)
                    item[key] = copied.relative_to(target).as_posix()
                    if key == 'metadata_path':
                        item['metadata'] = json.loads(file.read_text())
                row['prediction_windows'].append(item)
        manifest['episodes'].append(row)
    if not manifest['episodes']:
        raise ValueError('No complete episode artifacts found')
    # Include the presentation data in the page for file:// playback. The
    # external manifest retains the hashes, including the finished HTML hash.
    marker = '<script id="recording" type="application/json"></script>'
    if template.count(marker) != 1:
        raise ValueError('Missing offline viewer placeholder')
    payload = json.dumps({k: v for k, v in manifest.items() if k != 'files'},
                         ensure_ascii=True, allow_nan=False).replace('<', r'\u003c')
    (target / 'index.html').write_text(template.replace(marker, marker[:-9] + payload + '</script>'))
    for file in sorted(target.rglob('*')):
        if file.is_file():
            manifest['files'][file.relative_to(target).as_posix()] = {
                'bytes': file.stat().st_size, 'sha256': file_digest(file)}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(target), 'episodes': len(manifest['episodes']),
                      'files': len(manifest['files'])}))


if __name__ == '__main__':
    main()
