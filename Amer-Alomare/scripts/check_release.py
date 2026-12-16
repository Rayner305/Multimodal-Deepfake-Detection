"""Offline integrity, CPU inference and optional LAV-DF metric checks."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.model import load_model, predict
from avsync.evaluation import calculate_metrics

FULL = ROOT / "results/lavdf-full"


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, help="Official metadata.min.json to recompute temporal metrics")
    args = parser.parse_args()
    head, policy = load_model()
    config = read(FULL / "configuration.json")
    historical = config["policies"]["finetuned"]
    check({**policy, "checkpoint_sha256": historical["checkpoint_sha256"]} == historical, "Threshold mismatch")
    visual, audio = np.random.default_rng(42).normal(size=(2, 50, 1024))
    result = predict(head, policy, visual, audio, 2)
    check(len(result["frame_scores"]) == 50 and math.isfinite(result["clip_score"]), "Inference failed")
    print("Checkpoint, thresholds and CPU inference passed.")
    for folder in (FULL, ROOT / "results/lavdf-local-check"):
        summary = read(folder / "comparison.json")
        for name in ("original", "finetuned"):
            path = folder / (name + "-report.json")
            check(hashlib.sha256(path.read_bytes()).hexdigest() == summary[name + "_report_sha256"], str(path))
    with (FULL / "clip-scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(FULL / "proposals.jsonl.gz", "rt") as f:
        predictions = {key: (original, tuned) for key, original, tuned in map(json.loads, f)}
    summary = read(FULL / "comparison.json")
    check(len(rows) == len(predictions) == summary["clips"] == len({r["id"] for r in rows}), "Clip count mismatch")
    check(Counter(r["status"] for r in rows) == summary["coverage"], "Coverage mismatch")
    for row in rows:
        pair = predictions[row["id"]]
        scores = [row[name + "_score"] for name in ("original", "finetuned")]
        if row["status"] == "assessed":
            check(all(math.isfinite(float(x)) for x in scores), row["id"])
        else:
            check(not any(scores) and not any(pair), row["id"])
    print("Report hashes and all", len(rows), "prediction records passed.")
    if args.metadata:
        data = args.metadata.read_bytes()
        check(hashlib.sha256(data).hexdigest() == config["metadata_sha256"], "Expected official metadata.min.json")
        records = [{"id": r["file"], "segments": r["fake_periods"], "duration": r["duration"]}
                   for r in json.loads(data) if r["split"] == "test"]
        check({r["id"] for r in records} == predictions.keys(), "Test membership mismatch")
        for i, name in enumerate(("original", "finetuned")):
            metrics = calculate_metrics(records, {k: {"segments": p[i]} for k, p in predictions.items()})
            report = read(FULL / (name + "-report.json"))
            for metric in ("AP", "AR"):
                for key, value in metrics[metric].items():
                    check(math.isclose(value, report[metric][key], abs_tol=1e-12), name + metric + key)
            print(name, "temporal AP and AR reproduced.")


if __name__ == "__main__":
    main()
