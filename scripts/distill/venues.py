"""Stage a clean, private LibreCorsa test app. No actor, reference or browser runs here.

See venues.md. The three hosted assets per venue are separate from the code license.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'vendor/librecorsa'
SPEC = json.loads((HERE / 'venues.json').read_bytes())
ORIGIN = 'https://librecorsa.org/'


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError('Expected a direct response from the official asset host')


def check(data, name):
    if hashlib.sha256(data).hexdigest() != SPEC['files_sha256'][name]:
        raise ValueError(f'Unexpected bytes for {name}')


def asset(name, roots):
    """Read one pinned asset from a user-provided public/ cache or the official URL."""
    size = SPEC['asset_bytes'][name]
    relative = Path(name).relative_to('public')
    for root in roots:
        candidate = root / relative
        if candidate.exists():
            if not candidate.is_file() or candidate.stat().st_size != size:
                raise ValueError(f'Unexpected file type or size for {name}')
            data = candidate.read_bytes()
            break
    else:
        req = Request(ORIGIN + relative.as_posix(), headers={'User-Agent': 'Mozilla/5.0'})
        with build_opener(RejectRedirect()).open(req, timeout=90) as response:
            if response.status != 200:
                raise ValueError(f'Unexpected HTTP status for {name}')
            data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f'Unexpected size for {name}')
    check(data, name)
    return data


def verify(app):
    for name in SPEC['files_sha256']:
        check((app / name).read_bytes(), name)
    for layout, spec in SPEC['tracks'].items():
        metadata = json.loads((app / spec['assets'][0]).read_bytes())['metadata']
        if (metadata['id'], metadata['lengthMeters']) != (layout, spec['length_m']):
            raise ValueError(f'Wrong test geometry for {layout}')


def stage(target, roots):
    if target.exists() or target.is_symlink():
        raise FileExistsError('Choose a new folder outside the pinned submodule')
    if BASE in target.resolve().parents:
        raise ValueError('Do not put generated files inside the pinned submodule')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        temp = Path(temp)
        app = temp / 'app'
        app.mkdir()
        archive = temp / 'source.tar'
        subprocess.run(['git', 'archive', '--format=tar', '-o', str(archive.resolve()),
                        SPEC['source_commit']], cwd=BASE, check=True)
        subprocess.run(['tar', '-xf', str(archive.resolve())], cwd=app, check=True)
        subprocess.run(['patch', '-s', '-p1', '-i', str(HERE / 'venues.patch')], cwd=app, check=True)
        for name in SPEC['asset_bytes']:
            path = app / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as dest:
                dest.write(asset(name, roots))
        verify(app)
        app.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--cache-public-dir', type=Path, action='append', default=[])
    parser.add_argument('--verify', action='store_true', help='Check the existing staged app offline')
    args = parser.parse_args()
    if args.verify:
        verify(args.target)
    else:
        stage(args.target, args.cache_public_dir)
    print('Verified', len(SPEC['files_sha256']), 'pinned files in', args.target)
