"""Shared manifest and feature validation for every pipeline stage."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

TRAIN_SOURCES = {"ViSpeR", "EPIC", "HDTF"}
LANGUAGES = {"ViSpeR": {"ar", "fr", "es"}, "EPIC": {"en", "it", "es"}, "HDTF": {"en"}}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """Replace one complete result atomically on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # On Windows a reader can briefly prevent replacement of the progress file.
    # Keep the last complete version visible and retry only the atomic rename.
    for attempt in range(11):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if (path.name != "progress.json" or getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == 10):
                raise
            time.sleep(min(0.05 * 2**attempt, 1.0))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    manifest = read_json(path)
    if manifest.get("schema_version") != 1 or manifest.get("kind") not in {"real", "synthetic_smoke_test"}:
        raise ValueError("Manifest needs schema_version=1 and kind=real or synthetic_smoke_test")
    records = manifest.get("records", [])
    if not records:
        raise ValueError("Manifest contains no records")
    identifiers = set()
    groups = {}
    media_splits = {}
    for record in records:
        for key in ("id", "source", "language", "group_id", "split", "feature_path", "duration", "fps", "segments"):
            if key not in record:
                raise ValueError(f"Manifest record is missing {key}")
        if not record["id"] or record["id"] in identifiers:
            raise ValueError(f"Empty or duplicate clip id: {record['id']}")
        identifiers.add(record["id"])
        if record["split"] not in {"train", "dev", "test"}:
            raise ValueError(f"Invalid split for {record['id']}")
        duration = record["duration"]
        if not math.isfinite(duration) or duration <= 0 or record["fps"] != 25:
            raise ValueError(f"{record['id']}: duration must be positive and feature fps must be 25")
        if not record["group_id"]:
            raise ValueError("group_id must identify the speaker or original source recording")
        if record["source"] in TRAIN_SOURCES:
            if record["language"] not in LANGUAGES[record["source"]] or record["segments"]:
                raise ValueError(f"{record['id']}: training sources must be authentic and use selected languages")
        if record["source"] == "LAV-DF" and record["split"] != "test":
            raise ValueError("The leader's plan reserves LAV-DF for test only")
        for start, end in record["segments"]:
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 0.04):
                raise ValueError(f"Invalid annotation in {record['id']}")
        if record["source"] in TRAIN_SOURCES:
            # group_id can be shared across datasets when the same speaker is known.
            previous = groups.setdefault(record["group_id"], record["split"])
            if previous != record["split"]:
                raise ValueError(f"Source/speaker group appears in multiple splits: {record['group_id']}")
        for key in ("feature_path", "media_path", "roi_path", "audio_path"):
            if record.get(key):
                record[key] = str((path.parent / record[key]).resolve())
        if record.get("media_path"):
            previous = media_splits.setdefault(record["media_path"], record["split"])
            if previous != record["split"]:
                raise ValueError("The same media file occurs in multiple splits")
    return manifest


def load_features(record):
    with np.load(record["feature_path"], allow_pickle=False) as archive:
        visual = np.array(archive["visual"], dtype=np.float32)
        audio = np.array(archive["audio"], dtype=np.float32)
    if visual.shape != audio.shape or visual.ndim != 2 or visual.shape[1] != 1024:
        raise ValueError(f"{record['id']}: expected matching [frames, 1024] audio and visual features")
    if len(visual) == 0 or abs(len(visual) / 25 - record["duration"]) > 0.081:
        raise ValueError(f"{record['id']}: feature duration differs from manifest duration")
    for name, features in (("visual", visual), ("audio", audio)):
        if not np.isfinite(features).all():
            raise ValueError(f"{record['id']}: nonfinite {name} features")
        norm = np.linalg.norm(features, axis=-1, keepdims=True)
        if (norm <= 1e-12).any():
            raise ValueError(f"{record['id']}: empty {name} embedding")
        features /= norm
    return visual, audio


def import_lavdf(metadata, media_root, features_root, output):
    """Retain every official test record, including real videos and missing files."""
    records = []
    for item in read_json(metadata):
        if item["split"] != "test":
            continue
        relative = Path(item["file"])
        records.append({
            "id": item["file"], "source": "LAV-DF", "language": "en", "split": "test",
            "group_id": item.get("original") or item["file"],
            "media_path": str((Path(media_root) / relative).resolve()),
            "feature_path": str((Path(features_root) / relative.with_suffix(".npz")).resolve()),
            "fps": 25, "duration": item["duration"], "segments": item["fake_periods"],
        })
    write_json(output, {"schema_version": 1, "kind": "real", "official_metadata_sha256": sha256(metadata), "records": records})
    load_manifest(output)
    print(f"Imported {len(records)} official test records into {output}")

