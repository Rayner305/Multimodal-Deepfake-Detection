"""Copy only the official LAV-DF test videos and compact metadata from the release tar."""

import argparse
import os
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from avsync.data import import_lavdf, read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/lav-df")
    args = parser.parse_args()
    root = args.output.resolve()
    (root / "test").mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(args.archive, "r:") as archive:
        for member in archive:
            name = member.name.removeprefix("LAV-DF/")
            if not member.isfile() or not (name == "metadata.min.json" or re.fullmatch(r"test/[0-9]+\.mp4", name)):
                continue
            if name in seen or member.size <= 0:
                raise ValueError(f"Duplicate or empty archive member: {name}")
            seen.add(name)
            target = root / name
            temporary = target.with_suffix(".partial")
            with archive.extractfile(member) as source, temporary.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            os.replace(temporary, target)
    metadata = root / "metadata.min.json"
    if metadata.name not in seen:
        raise ValueError("Missing metadata.min.json in archive")
    records = [r for r in read_json(metadata) if r["split"] == "test"]
    expected = {r["file"] for r in records}
    if len(expected) != len(records) or expected != seen - {metadata.name}:
        raise ValueError("Archive test media and official metadata disagree")
    manifest = root / "manifest.json"
    import_lavdf(metadata, root, root / "features", manifest)
    write_json(root / "inventory.json", {
        "archive": str(args.archive.resolve()), "archive_bytes": args.archive.stat().st_size,
        "metadata_sha256": sha256(metadata), "manifest_sha256": sha256(manifest),
        "test_clips": len(records), "authentic": sum(not r["fake_periods"] for r in records),
        "annotated_intervals": sum(len(r["fake_periods"]) for r in records),
    })


if __name__ == "__main__":
    main()
