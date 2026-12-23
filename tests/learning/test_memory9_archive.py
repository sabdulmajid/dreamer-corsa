"""Check the exact archive, sidecars, size limits, and no-overwrite contract offline."""
import io
import json
from zipfile import ZipFile

import pytest

from scripts.memory9 import archive


def test_release_installs_exact_bytes_and_never_overwrites(tmp_path, monkeypatch):
    data = b'inference bytes'
    original = tmp_path / 'full-367.npz'
    original.write_bytes(data)
    report = dict(weights_sha256={'full-367': archive.sha(data)}, plan_sha256='a' * 64, updates=9500)
    package = tmp_path / 'weights.zip'
    digest = archive.build(tmp_path, package, report)
    monkeypatch.setattr(archive, 'ARCHIVE_SHA256', digest)
    out = tmp_path / 'install'
    archive.install(out, report, package)
    archive.install(out, report)  # Complete installs do not need the network.
    assert (out / original.name).read_bytes() == data
    assert json.loads((out / 'full-367.json').read_text()) == dict(
        arm='full', fit_seed=367, updates=9500,
        plan_sha256='a' * 64, weights_sha256=archive.sha(data))
    (out / 'full-367.json').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        archive.install(out, report, package)
    assert (out / 'full-367.json').read_bytes() == b'changed'


def test_release_rejects_extra_members_and_corruption_without_writing(tmp_path, monkeypatch):
    report = dict(weights_sha256={'road-367': archive.sha(b'expected')}, updates=9500,
                  plan_sha256='b' * 64)
    package = tmp_path / 'weights.zip'
    out = tmp_path / 'install'
    for extra in (False, True):
        with ZipFile(package, 'w') as archive_file:
            archive_file.writestr('road-367.npz', b'changed')
            if extra:
                archive_file.writestr('../extra', b'no')
        digest = archive.sha(package.read_bytes())
        monkeypatch.setattr(archive, 'ARCHIVE_SHA256', digest)
        with pytest.raises(ValueError, match='Unexpected archive' if extra else 'Invalid weights'):
            archive.install(out, report, package)
        assert not out.exists() and not (tmp_path / 'extra').exists()
    with pytest.raises(ValueError, match='exceeds'):
        archive.bounded(io.BytesIO(b'xx'), 1)
