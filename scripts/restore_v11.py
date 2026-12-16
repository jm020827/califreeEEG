#!/usr/bin/env python3
"""Restore the pinned V11 inference package and optional research state from HF."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO_ID = "jm020827/califreeEEG-v11-state"
REVISION = "b6c162f896bad89034762311d9bc6cebf2ff3acc"
ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "califreeEEG_v11_20261215"
RESEARCH = "califreeEEG_v11_research_20261215.tar.gz"
ARCHIVES = {
    BUNDLE + ".zip": (BUNDLE, "881efceeb744c49ea8583ca2d0f11034592419928fd50e24a52f866f6dabb012"),
    RESEARCH: (
        "experiments/20261215/embodiment_v7",
        "26fbe4979ee2cce0a4c6b35fb6921744d38ba2a53cc68c90bbb6f53e951fa74c",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(home: Path, names: list[str]) -> None:
    from huggingface_hub import get_token, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    token = get_token()
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Hugging Face read token (not saved): ").strip()
    if not token:
        raise SystemExit(f"Sign in with 'hf auth login' or set HF_TOKEN to read {REPO_ID}.")
    for name in names:
        print(f"Downloading {name} from {REPO_ID}", flush=True)
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                revision=REVISION,
                filename=name,
                local_dir=home,
                endpoint="https://huggingface.co",
                token=token,
            )
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (401, 403, 404):
                raise SystemExit(f"Check read access to {REPO_ID} (HTTP {status}).") from None
            raise


def restore(archive: Path, prefix: str, checksum: str) -> int:
    """Check the archive and all existing files before installing missing regular files."""
    if archive.is_symlink() or digest(archive) != checksum:
        raise ValueError(f"SHA-256 mismatch or symlink at {archive}")
    home = archive.parent
    missing = []
    count = 0
    with tempfile.TemporaryDirectory(dir=home) as temp:

        def stage(name, stream):
            nonlocal count
            rel = Path(name)
            if ".." in rel.parts or not rel.is_relative_to(prefix):
                raise ValueError(f"Unexpected archive member {name}")
            dest = home / rel
            if dest.resolve() != dest:
                raise ValueError(f"Refusing symlink at {dest}")
            if dest.exists():
                if (
                    not dest.is_file()
                    or digest(dest) != hashlib.file_digest(stream, "sha256").hexdigest()
                ):
                    raise FileExistsError(f"Local file differs at {dest}. Set a new CFEG_V11_HOME.")
            else:
                staged = Path(temp) / rel
                staged.parent.mkdir(parents=True, exist_ok=True)
                with staged.open("xb") as output:
                    shutil.copyfileobj(stream, output, length=1024 * 1024)
                missing.append((staged, dest))
            count += 1

        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    if member.is_dir():
                        continue
                    if stat.S_ISLNK(member.external_attr >> 16):
                        raise ValueError(f"Unexpected link {member.filename}")
                    with z.open(member) as stream:
                        stage(member.filename, stream)
        else:
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar:
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise ValueError(f"Unexpected member {member.name}")
                    with tar.extractfile(member) as stream:
                        stage(member.name, stream)
        for staged, dest in missing:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(staged, dest)
    print(f"Verified {archive.name} ({count} files, {len(missing)} added)", flush=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-only", action="store_true", help="Only fetch the 2.7 MB ZIP")
    parser.add_argument("--offline", action="store_true", help="Require local HF archives")
    args = parser.parse_args()
    os.umask(0o077)
    home = Path(os.getenv("CFEG_V11_HOME", ROOT / "artifacts")).resolve()
    home.mkdir(parents=True, exist_ok=True)
    selected = [BUNDLE + ".zip"] if args.inference_only else list(ARCHIVES)
    missing = [name for name in selected if not (home / name).exists()]
    if missing and args.offline:
        parser.error(f"Missing offline archive(s) in {home}: {', '.join(missing)}")
    if missing:
        download(home, missing)
    for name in selected:
        restore(home / name, *ARCHIVES[name])
    print(f"V11 files in {home}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
