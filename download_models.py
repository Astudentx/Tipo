#!/usr/bin/env python3
"""Download and verify the pretrained Tipo V0.0.0 inference resources."""

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


ZENODO_DOI = "10.5281/zenodo.21926671"
ZENODO_RECORD = "21926671"
BASE_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files"
CHUNK_SIZE = 8 * 1024 * 1024

FILES = {
    "TiPo_fold_5_best_model.pt": {
        "size": 1_163_745_611,
        "md5": "e4e9c1a10abaa0424d3ae66f1f54fd0c",
    },
    "TiPo_fold_5_best_model.pt_scaler.pkl": {
        "size": 263_463,
        "md5": "650f1326031cdc59867a0ec7c40d75be",
    },
}


def md5sum(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path, metadata):
    return (
        path.is_file()
        and path.stat().st_size == metadata["size"]
        and md5sum(path) == metadata["md5"]
    )


def format_size(size):
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def download_file(name, metadata, output_dir, force=False):
    destination = output_dir / name
    temporary = output_dir / f".{name}.part"

    if not force and is_valid(destination, metadata):
        print(f"[skip] {name} already exists and passed MD5 verification")
        return

    url = f"{BASE_URL}/{name}/content"
    request = urllib.request.Request(url, headers={"User-Agent": "Tipo-downloader/V0.0.0"})
    downloaded = 0

    print(f"[download] {name} ({format_size(metadata['size'])})")
    try:
        with urllib.request.urlopen(request) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                percent = min(downloaded / metadata["size"] * 100, 100)
                print(
                    f"\r  {format_size(downloaded)} / "
                    f"{format_size(metadata['size'])} ({percent:5.1f}%)",
                    end="",
                    flush=True,
                )
        print()

        actual_size = temporary.stat().st_size
        if actual_size != metadata["size"]:
            raise RuntimeError(
                f"size mismatch for {name}: expected {metadata['size']}, got {actual_size}"
            )
        actual_md5 = md5sum(temporary)
        if actual_md5 != metadata["md5"]:
            raise RuntimeError(
                f"MD5 mismatch for {name}: expected {metadata['md5']}, got {actual_md5}"
            )

        os.replace(temporary, destination)
        print(f"[ok] {destination}")
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def main(argv=None):
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=f"Download Tipo V0.0.0 resources from Zenodo ({ZENODO_DOI})"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "result",
        help="destination directory (default: <project>/result)",
    )
    parser.add_argument("--force", action="store_true", help="download existing files again")
    parser.add_argument("--list", action="store_true", help="list resources without downloading")
    args = parser.parse_args(argv)

    if args.list:
        print(f"Zenodo DOI: https://doi.org/{ZENODO_DOI}")
        for name, metadata in FILES.items():
            print(f"{name}\t{metadata['size']} bytes\tmd5:{metadata['md5']}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name, metadata in FILES.items():
            download_file(name, metadata, args.output_dir, args.force)
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print("All Tipo inference resources are ready.")


if __name__ == "__main__":
    main()
