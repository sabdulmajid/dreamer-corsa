"""Build an offline review page from the public release videos and verified metrics."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / 'evidence/actual-game-v2'


def read(name):
    return json.loads((RECORDS / (name + '.json')).read_bytes())


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def review(folder):
    files = {}
    entries = []

    def verify(name, expected):
        if not name.endswith('.mp4') or Path(name).name != name:
            raise ValueError('Expected a video filename')
        if name not in files:
            files[name] = hash_file(folder / name)
        if files[name] != expected:
            raise ValueError(f'Video does not match the published record: {name}')
        return name

    def add(stem, label, result, audit, index=0):
        data, checked = read(result), read(audit)
        item, proof = data['attempts'][index], checked['episodes'][index]
        if (data['checkpoint_sha256'] != checked['checkpoint_sha256']
                or not checked['trace_integrity_passed'] or not checked['current_fidelity_verified']
                or proof['episode'] != index or item['episode'] != index
                or proof['native_valid_lap'] != item['valid_lap']
                or proof['actions'] != item['steps']):
            raise ValueError('Evaluation and audit disagree')
        test = item['track_split'] == 'test'
        row = dict(label=label, test=test, track='Spielberg Inner' if test else 'RISE Motordrome Short',
                   checkpoint=data['checkpoint_sha256'], summary=item,
                   original=verify(stem + '.mp4', proof['native_video_sha256']))
        if proof.get('annotation'):
            row['timing'] = verify(stem + '-annotated.mp4', proof['annotation']['sha256'])
        if test:
            report = read('spielberg-diagnostic')
            source = report['attempts'][index]['source_video_sha256']
            filename = 'spielberg-diagnostic.mp4'
        elif item['prediction_error_rgb_0_255']['available_starts']:
            report = read(stem + '-futures')
            source = report['source_sha256']
            filename = stem + '-futures.mp4'
        else:
            report = None
        if report:
            if (source != proof['native_video_sha256']
                    or report['checkpoint_sha256'] != checked['checkpoint_sha256']):
                raise ValueError('Forecast and game capture disagree')
            row['forecast'] = verify(filename, report['video_sha256'])
        entries.append(row)

    add('rise-visual', 'Visual actor · Mac', 'rise', 'rise-visual-audit')
    if (RECORDS / 'replication.json').is_file():
        add('rise-replication', 'Visual actor · GPU', 'replication', 'replication-audit')
    for i in range(3):
        add('spielberg-' + str(i + 1), 'Frozen attempt ' + str(i + 1), 'spielberg', 'spielberg-audit', i)
    add('rise-01-baseline', 'First baseline', 'baseline', 'baseline-audit')
    add('rise-joint', 'Joint training', 'joint', 'joint-audit')
    return entries, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory containing the release MP4 files')
    args = parser.parse_args()
    rows, files = review(args.folder)
    template = (ROOT / 'packages/viewer/release.html').read_text()
    content = json.dumps(rows, allow_nan=False).replace('<', r'\u003c')
    output = args.folder / 'Watch.html'
    output.write_text(template.replace('/* RECORDS */[]', content))
    print(f'Verified {len(files)} videos for {len(rows)} drives. Open {output}')


if __name__ == '__main__':
    main()
