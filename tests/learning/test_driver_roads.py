"""Generated-road release checks without external downloads or a browser."""
import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest
import requests

from scripts.driver import roads


def test_cli_defaults_and_fixed_layouts():
    args = roads.arguments([])
    assert (args.road, args.driver, args.seed) == ('north', 'edges', 1)
    assert roads.arguments(['--smoke']).road == 'arc-park'
    assert roads.arguments(['--road', 'south', '--driver', 'adjusted']).driver == 'adjusted'
    for switches in (['--smoke', '--road', 'south'], ['--road', 'unknown']):
        with pytest.raises(SystemExit):
            roads.arguments(switches)
    folder = roads.ROOT / 'evidence/transfer'
    for road, (track, split) in roads.ROADS.items():
        path = folder / ('results.json' if split == 'test' else road + '-audit.json')
        assert track in path.read_text()


def test_hash_checked_before_zip_access(tmp_path, monkeypatch):
    path = tmp_path / 'roads.zip'
    path.write_bytes(b'not the road pack')
    monkeypatch.setattr(zipfile, 'ZipFile', Mock(side_effect=AssertionError('unexpected ZIP access')))
    with pytest.raises(ValueError, match='SHA-256'):
        roads.unpack(path, 'north', tmp_path)


def road_fixture(tmp_path, monkeypatch, *, changed=False):
    path = tmp_path / 'fixture.zip'
    track, split = roads.ROADS['north']
    files = {'track_data.json': b'{}', track + '.glb': b'mesh'}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest = dict(track_id=track, split=split, librecorsa_commit=roads.GAME_REV, files=hashes)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(track + '/manifest.json', json.dumps(manifest))
        z.writestr(track + '/other', 'unused')
        for k, v in files.items():
            z.writestr(track + '/' + k, b'changed' if changed else v)
    monkeypatch.setattr(roads, 'ARCHIVE_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_stream_download_and_extract_only_game_files(tmp_path, monkeypatch):
    source = road_fixture(tmp_path, monkeypatch)
    body = source.read_bytes()
    response = Mock()
    response.iter_content.return_value = [body[:35], body[35:]]
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, 'get', get)
    path = tmp_path / 'cache' / roads.ARCHIVE.name
    for _ in range(2):
        roads.fetch(path, url=roads.ARCHIVE_URL, expected=roads.ARCHIVE_SHA256)
    get.assert_called_once()
    assert get.call_args.args == (roads.ARCHIVE_URL,)
    track, meta = roads.unpack(path, 'north', tmp_path)
    assert meta['track_id'] == track.name
    assert {p.name for p in track.iterdir()} == {'manifest.json', 'track_data.json', track.name + '.glb'}
    assert roads.arguments(['--archive', str(path)]).archive == path


def test_inconsistent_mesh_is_rejected(tmp_path, monkeypatch):
    path = road_fixture(tmp_path, monkeypatch, changed=True)
    with pytest.raises(ValueError, match='Changed road geometry'):
        roads.unpack(path, 'north', tmp_path)


def test_early_browser_exit_is_reported():
    with pytest.raises(RuntimeError, match='Chrome'):
        roads.receive(SimpleNamespace(stdout=io.BytesIO()))
