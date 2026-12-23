"""Install the nine published drivers or package the exact local fits for release."""
import argparse
import hashlib
import io
import json
from urllib.request import urlopen
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED

if __package__:
    from .verify import ROOT, EVIDENCE, check, read, verify
else:
    from verify import ROOT, EVIDENCE, check, read, verify

URL = 'https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.9.0/memory-drivers-v1.zip'
ARCHIVE_SHA256 = '07899fbebb3b054ac527f418e16d719dbb5c66c984102a8712d38818ae7449b9'
MAX_ARCHIVE = 24 * 1024 * 1024
MAX_WEIGHT = 3 * 1024 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(stream, limit):
    data = stream.read(limit + 1)
    check(len(data) <= limit, 'File exceeds the size limit')
    return data


def build(folder, path, report):
    """Use fixed metadata and store the original .npz bytes without recompression."""
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for key, expected in sorted(report['weights_sha256'].items()):
            name = f'{key}.npz'
            with (folder / name).open('rb') as stream:
                data = bounded(stream, MAX_WEIGHT)
            check(sha(data) == expected, f'Changed weights for {key}')
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    data = buffer.getvalue()
    check(len(data) <= MAX_ARCHIVE, 'Archive too large')
    with path.open('xb') as stream:
        stream.write(data)
    return sha(data)


def sidecar(key, report):
    arm, seed = key.split('-')
    fields = dict(arm=arm, fit_seed=int(seed), updates=report['updates'],
                  plan_sha256=report['plan_sha256'], weights_sha256=report['weights_sha256'][key])
    return (json.dumps(fields, indent=2) + '\n').encode()


def unpack(data, report):
    """Only consume exactly the expected, individually verified weight files."""
    check(len(data) <= MAX_ARCHIVE and sha(data) == ARCHIVE_SHA256, 'Release SHA-256 mismatch')
    checksums = report['weights_sha256']
    outputs = {}
    with ZipFile(io.BytesIO(data)) as archive:
        names = sorted(f'{k}.npz' for k in checksums)
        check(sorted(archive.namelist()) == names, 'Unexpected archive members')
        for key, expected in checksums.items():
            name = f'{key}.npz'
            entry = archive.getinfo(name)
            check(entry.file_size <= MAX_WEIGHT and entry.compress_type == ZIP_STORED,
                  f'Invalid weight entry for {key}')
            with archive.open(entry) as stream:
                content = bounded(stream, MAX_WEIGHT)
            check(sha(content) == expected, f'Invalid weights for {key}')
            outputs[name] = content
            outputs[f'{key}.json'] = sidecar(key, report)
    return outputs


def install(folder, report, path=None):
    """Check every existing destination before creating files. Never replace a file."""
    check(not folder.is_symlink(), 'Refusing a symlink as the destination')
    expected = {}
    for key, value in report['weights_sha256'].items():
        expected[f'{key}.npz'] = value
        expected[f'{key}.json'] = sha(sidecar(key, report))
    missing = []
    for name, value in expected.items():
        dest = folder / name
        check(not dest.is_symlink(), f'Refusing a symlink at {name}')
        if not dest.exists():
            missing.append(name)
            continue
        check(dest.is_file(), f'Expected a file at {name}')
        with dest.open('rb') as stream:
            check(sha(bounded(stream, MAX_WEIGHT)) == value, f'Refusing to overwrite {name}')
    if not missing:
        return
    with (path.open('rb') if path else urlopen(URL, timeout=60)) as stream:
        files = unpack(bounded(stream, MAX_ARCHIVE), report)
    folder.mkdir(parents=True, exist_ok=True)
    for name in missing:
        with (folder / name).open('xb') as stream:
            stream.write(files[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Local ZIP, instead of downloading it')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/weights/memory9')
    parser.add_argument('--build', type=Path, help='Package a local fit directory into --archive')
    args = parser.parse_args()
    verify()
    report = read(EVIDENCE / 'replay.json')
    if args.build:
        if not args.archive:
            parser.error('--build needs --archive')
        print(build(args.build, args.archive, report))
        return
    install(args.out, report, args.archive)
    verify(weights=args.out)
    print(f'Verified all nine driver archives in {args.out}')


if __name__ == '__main__':
    main()
