"""Create a reproducible archive of one complete validated RISE training dataset."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from corsa_env.game import GameEnv, GAME_TRACK
from corsa_learning.demonstrations import dataset_episodes, sha256


def package(dataset, archive, name):
    root = dataset.resolve()
    if not name.isascii() or not name.replace('-', '').isalnum() or name.startswith('-'):
        raise ValueError('Use a simple archive folder name')
    path = root / 'dataset.json'
    manifest = json.loads(path.read_bytes())
    if manifest.get('schema_version') != 2 or set(manifest['tracks']) != {GAME_TRACK}:
        raise ValueError('Use the RISE native TRAIN dataset')
    files = {'dataset.json': sha256(path)}
    records = []
    for episode, _ in dataset_episodes(root, GameEnv().obs_space):
        for field, digest in [('file', 'sha256'), ('states_file', 'states_sha256')]:
            relative = episode[field]
            if Path(relative).is_absolute() or '..' in Path(relative).parts or relative in files:
                raise ValueError('Unsafe or repeated episode member')
            files[relative] = episode[digest]
        records.append({key: episode[key] for key in
            ('steps', 'bc_excluded_action_count', 'valid_reference_lap', 'track_id', 'track_split')})
    archive.parent.mkdir(exist_ok=True, parents=True)
    with archive.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', compresslevel=3,
            fileobj=raw, mtime=0) as gzip_file, tarfile.open(fileobj=gzip_file, mode='w') as tar:
        for relative, digest in sorted(files.items()):
            source = root / relative
            if source.is_symlink() or sha256(source) != digest:
                raise ValueError(f'Invalid dataset member {relative}')
            entry = tarfile.TarInfo(f'{name}/{relative}')
            entry.size = source.stat().st_size
            with source.open('rb') as stream:
                tar.addfile(entry, stream)
    checked = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for entry in tar:
            with tar.extractfile(entry) as member:
                checked[entry.name] = hashlib.file_digest(member, 'sha256').hexdigest()
    if checked != {f'{name}/{k}': v for k, v in files.items()}:
        raise ValueError('The archive differs from the validated data')
    return {'archive': archive.name, 'archive_sha256': sha256(archive), 'bytes': archive.stat().st_size,
        'folder': name, 'source': manifest['policy_source'], 'learned_driver': False,
        'dataset_manifest_sha256': files['dataset.json'], 'episodes': records,
        'checked_members': len(checked)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.dataset, args.output, args.name)))
