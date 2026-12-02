"""Copy bounded public evaluation evidence into a portable static viewer."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    if evaluation['backend'] != 'sim':
        raise ValueError('Only actual simulator evaluation belongs in the driving viewer')
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'packages/viewer/index.html', target / 'index.html')
    shutil.copyfile(source / 'evaluation.json', target / 'evaluation.json')
    manifest = {key: evaluation[key] for key in
        ['policy', 'checkpoint_sha256', 'training_updates', 'dreamer_sha', 'backend']}
    manifest.update(action_readout=evaluation.get('action_readout', 'sample'),
        behavior_cloning_assisted=evaluation.get('behavior_cloning_assisted', False),
        behavior_cloning_updates=evaluation.get('behavior_cloning_updates', 0),
        demonstration_assisted=evaluation.get('demonstration_assisted', False))
    manifest.update(format_version=1, interpretation=args.interpretation,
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
        dest = target / folder.name
        dest.mkdir()
        for name in ['result.json','states.json','trajectory.npz','actual.mp4','spectator.mp4','spectator.json',
                     'prediction.json','predicted-vs-actual.mp4','prediction-report.npz']:
            if (folder / name).is_file():
                shutil.copyfile(folder / name, dest / name)
        row = {'id': folder.name, 'result': result,
            'result_path': f'{folder.name}/result.json', 'states': f'{folder.name}/states.json',
            'actual': f'{folder.name}/actual.mp4'}
        if not (dest / 'actual.mp4').is_file():
            raise ValueError('Each published episode needs its continuous policy-camera video')
        if (dest / 'spectator.mp4').is_file():
            row['spectator'] = f'{folder.name}/spectator.mp4'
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
    for file in sorted(target.rglob('*')):
        if file.is_file():
            manifest['files'][file.relative_to(target).as_posix()] = {
                'bytes': file.stat().st_size, 'sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(target), 'episodes': len(manifest['episodes']),
                      'files': len(manifest['files'])}))


if __name__ == '__main__':
    main()
