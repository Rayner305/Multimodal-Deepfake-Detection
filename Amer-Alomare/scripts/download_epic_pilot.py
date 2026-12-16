"""Fetch six original-speaker recordings via ZIP ranges with a bounded budget."""

import argparse
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avsync.data import sha256, write_json

BASE = "https://zenodo.org/records/13856205/files/"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/epic-pilot")
    parser.add_argument("--budget-mb", type=float, default=64)
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    metadata_path = destination / "metadata.json"
    if not metadata_path.exists():
        with RemoteZip(BASE + "04_metadata_v2.0.zip?download=1", timeout=60) as archive:
            metadata_path.write_bytes(archive.read("04_metadata_v2.0/EPIC_v2.0_metadata.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    by_filename = {item["media_file_name"]: item for item in metadata["sourceText"]}
    budget = int(args.budget_mb * 1024 * 1024)
    downloads = []
    seen_speakers = set()
    transferred = 0
    screening = []
    with RemoteZip(BASE + "06_recordings_v2.0.zip?download=1", timeout=90) as archive:
        files = [item for item in archive.infolist()
                 if item.filename.startswith("06_recordings_v2.0/source/") and item.filename.endswith(".mp4")]
        for language in ("en", "it", "es"):
            candidates = sorted([f for f in files if f.filename.endswith(f"-org-{language}.mp4")], key=lambda f: f.file_size)
            selected = 0
            for item in candidates:
                filename = PurePosixPath(item.filename).name
                row = by_filename.get(filename)
                if row is None or row["actor_id"] in seen_speakers:
                    continue
                hours, minutes, seconds = (float(v) for v in row["source_duration"].split(":"))
                duration = hours * 3600 + minutes * 60 + seconds
                if duration < 60:
                    continue
                if transferred + item.file_size > budget:
                    raise ValueError("Pilot download budget exhausted")
                path = destination / filename
                if not path.exists() or path.stat().st_size != item.file_size:
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(archive.read(item))
                    temporary.replace(path)
                transferred += item.file_size
                extractor_python = Path(__file__).resolve().parents[1] / ".venv-extract/Scripts/python.exe"
                result = subprocess.run([
                    str(extractor_python), str(Path(__file__).with_name("screen_clip.py")), str(path), str(duration),
                ], check=True, capture_output=True, text=True)
                screen = json.loads(result.stdout)
                screening.append({"file": filename, **screen})
                if screen["coverage"] < 0.9:
                    print(f"Skipped {filename}: pilot face coverage {screen['coverage']:.0%}", flush=True)
                    continue
                downloads.append({"id": path.stem, "language": language, "speaker": row["actor_id"],
                                  "split": "train" if selected == 0 else "dev", "media_path": str(path),
                                  "bytes": path.stat().st_size, "sha256": sha256(path),
                                  "source_duration": duration,
                                  "pilot_start_seconds": screen["source_start_seconds"],
                                  "archive_member": item.filename})
                seen_speakers.add(row["actor_id"])
                selected += 1
                print(f"Downloaded {filename} ({path.stat().st_size} bytes)", flush=True)
                if selected == 2:
                    break
            if selected != 2:
                raise ValueError(f"Could not find two different speakers for {language}")
    write_json(destination / "downloads.json", {
        "source": "EPIC v2.0", "record": "https://zenodo.org/records/13856205",
        "metadata_sha256": sha256(metadata_path), "recordings": downloads,
        "screening": screening,
        "purpose": "small engineering pilot; requires visible-speaker and speech review before research training",
    })
    print(f"Saved {len(downloads)} recordings, {sum(d['bytes'] for d in downloads) / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()

