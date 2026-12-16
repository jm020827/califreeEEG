"""Small synthetic archives exercise the migration path without credentials."""

import importlib.util
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("restore_v11", ROOT / "scripts/restore_v11.py")
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)


def test_pinned_inference_package_matches_export():
    doc = ROOT / "docs/kr/embodiment_20261215/v11_bundle.json"
    release = json.loads(doc.read_text())
    assert v11.ARCHIVES[release["name"]] == (v11.BUNDLE, release["sha256"])
    assert len(bytes.fromhex(v11.REVISION)) == 20


def test_restore_twice_and_protect_local_edits(tmp_path):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("bundle/one", b"one")
        z.writestr("bundle/two", b"two")
    digest = v11.digest(archive)
    with pytest.raises(ValueError, match="SHA-256"):
        v11.restore(archive, "bundle", "0" * 64)
    assert not (tmp_path / "bundle").exists()
    assert v11.restore(archive, "bundle", digest) == 2
    assert v11.restore(archive, "bundle", digest) == 2
    (tmp_path / "bundle/one").unlink()
    (tmp_path / "bundle/two").write_bytes(b"other")
    with pytest.raises(FileExistsError):
        v11.restore(archive, "bundle", digest)
    assert not (tmp_path / "bundle/one").exists()
    assert (tmp_path / "bundle/two").read_bytes() == b"other"


@pytest.mark.parametrize("name", ["bundle/../unsafe", "/absolute", "other/file"])
def test_reject_outside_zip_paths(tmp_path, name):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"data")
    with pytest.raises(ValueError, match="Unexpected archive member"):
        v11.restore(archive, "bundle", v11.digest(archive))


def test_restore_tar_and_reject_links(tmp_path):
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        item = tarfile.TarInfo("state/weights")
        item.size = 2
        tar.addfile(item, io.BytesIO(b"ok"))
    assert v11.restore(archive, "state", v11.digest(archive)) == 1
    assert v11.restore(archive, "state", v11.digest(archive)) == 1
    assert (tmp_path / "state/weights").read_bytes() == b"ok"
    with tarfile.open(archive, "w:gz") as tar:
        link = tarfile.TarInfo("state/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../other"
        tar.addfile(link)
    with pytest.raises(ValueError, match="Unexpected member"):
        v11.restore(archive, "state", v11.digest(archive))


def test_inference_only_never_downloads_research_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CFEG_V11_HOME", str(tmp_path))
    monkeypatch.setattr(v11.sys, "argv", ["restore_v11.py", "--inference-only"])
    monkeypatch.setattr(v11.os, "umask", lambda mode: None)
    requested = []
    verified = []
    monkeypatch.setattr(v11, "download", lambda home, names: requested.extend(names))
    monkeypatch.setattr(v11, "restore", lambda path, *_: verified.append(path.name))
    v11.main()
    assert requested == verified == [v11.BUNDLE + ".zip"]
