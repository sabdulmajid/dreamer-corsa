"""Offline checks for the isolated LC26 course installer. No game evaluation."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from scripts.distill import venues


def test_declared_venues_and_pinned_sources(tmp_path):
    manifest = venues.SPEC
    tracks = manifest['tracks']
    assert {t['venue_id'] for t in tracks.values() if t['role'] == 'test'} == {'sachsenring', 'okayama'}
    assert tracks['spielberg_inner']['role'] == 'exposed'
    catalog = json.loads((venues.BASE / 'public/tracks/index.json').read_bytes())
    for key, spec in tracks.items():
        row, = [t for t in catalog if t['id'] == key]
        assert row['lengthM'] == spec['length_m']
        assert spec['assets'][0] == 'public' + row['dataUrl']
    paths = [p for t in tracks.values() for p in t['assets']]
    assert len(paths) == len(set(paths)) == 9
    assert set(paths) == set(manifest['asset_bytes'])
    assert set(paths) < set(manifest['files_sha256'])
    for name in manifest['files_sha256'].keys() - set(paths):
        data = (venues.BASE / name).read_bytes()
        if name == 'src/lib/research/bridge.ts':
            private = tmp_path / name
            private.parent.mkdir(parents=True)
            private.write_bytes(data)
            subprocess.run(['patch', '-s', '-p1', '-i', str(venues.HERE / 'venues.patch')],
                           cwd=tmp_path, check=True)
            data = private.read_bytes()
            for layout in tracks:
                line, = [s for s in data.decode().splitlines() if s.startswith(f'  {layout}:')]
                assert "split: 'test', native_reference_allowed: false" in line
        venues.check(data, name)


def test_reject_stale_or_wrong_bytes(monkeypatch, tmp_path):
    data = b'example'
    name = 'public/tracks/test/model.glb'
    file = tmp_path / Path(name).relative_to('public')
    file.parent.mkdir(parents=True)
    monkeypatch.setattr(venues, 'SPEC', {
        'asset_bytes': {name:len(data)},
        'files_sha256': {name:hashlib.sha256(data).hexdigest()},
    })
    file.write_bytes(data)
    assert venues.asset(name,[tmp_path]) == data
    for wrong in (data[:3], data[::-1]):
        file.write_bytes(wrong)
        with pytest.raises(ValueError):
            venues.asset(name,[tmp_path])
        assert file.read_bytes() == wrong


def test_no_overwrite_or_in_place_changes(tmp_path):
    with pytest.raises(FileExistsError):
        venues.stage(tmp_path, [])
    with pytest.raises(ValueError):
        venues.stage(venues.BASE / 'do-not-write', [])
    with pytest.raises(ValueError):
        venues.RejectRedirect().redirect_request()
