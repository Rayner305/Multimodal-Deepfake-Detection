"""Temporal metrics using the LAV-DF benchmark's strict IoU comparison.

AP integration and annotation-first matching follow ControlNet/LAV-DF
metrics.py, commit f385299f52c988d064f70ce6969adf755c7719f2.
The implementation also handles empty and fewer-than-100 proposal lists.
Upstream license: CC BY-NC 4.0, see third_party/LAV-DF/LICENSE.
"""

import numpy as np

from .data import load_manifest, read_json, sha256, write_json

IOU_THRESHOLDS = (0.50, 0.75, 0.95)


def temporal_iou(proposals, labels):
    proposals = np.asarray(proposals, dtype=float).reshape(-1, 2)
    labels = np.asarray(labels, dtype=float).reshape(-1, 2)
    intersection = np.maximum(
        0, np.minimum(proposals[:, None, 1], labels[None, :, 1])
        - np.maximum(proposals[:, None, 0], labels[None, :, 0]),
    )
    union = (proposals[:, 1] - proposals[:, 0])[:, None] + (labels[:, 1] - labels[:, 0])[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def calculate_metrics(records, results):
    total_labels = sum(len(r["segments"]) for r in records)
    if not total_labels:
        raise ValueError("Temporal AP is undefined without annotated fake intervals")
    values = {threshold: [] for threshold in IOU_THRESHOLDS}
    recalls = {k: np.zeros(10) for k in (10, 20, 50, 100)}
    for record in records:
        segments = sorted(results[record["id"]]["segments"], key=lambda s: s["score"], reverse=True)
        for segment in segments:
            if not all(np.isfinite(segment[key]) for key in ("start", "end", "score")):
                raise ValueError("Nonfinite proposal")
            if not 0 <= segment["start"] < segment["end"] <= record["duration"] + 1e-6:
                raise ValueError(f"Invalid proposal bounds for {record['id']}")
        overlap = temporal_iou([[s["start"], s["end"]] for s in segments], record["segments"])
        for threshold in IOU_THRESHOLDS:
            matched = set()
            for label_index in range(overlap.shape[1]):
                for proposal_index in np.flatnonzero(overlap[:, label_index] > threshold):
                    if proposal_index not in matched:
                        matched.add(int(proposal_index))
                        break
            values[threshold].extend((s["score"], int(i in matched)) for i, s in enumerate(segments))
        for k in recalls:
            if len(segments) and overlap.shape[1]:
                best_overlap = overlap[:k].max(axis=0)
                recalls[k] += (best_overlap[None, :] > np.linspace(0.5, 0.95, 10)[:, None]).sum(axis=1)
    ap = {}
    for threshold, pairs in values.items():
        # Stable sorting makes tied scores reproducible in manifest order.
        pairs.sort(key=lambda pair: pair[0], reverse=True)
        true_positives = np.cumsum([pair[1] for pair in pairs])
        precision = true_positives / np.arange(1, len(pairs) + 1)
        recall = true_positives / total_labels
        if len(pairs):
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            ap[f"{threshold:.2f}"] = float((np.diff(np.r_[0.0, recall]) * envelope).sum())
        else:
            ap[f"{threshold:.2f}"] = 0.0
    return {"AP": ap, "AR": {str(k): float((v / total_labels).mean()) for k, v in recalls.items()},
            "clips": len(records), "annotated_segments": total_labels}


def evaluate(manifest_path, predictions_path, output):
    manifest = load_manifest(manifest_path)
    predictions = read_json(predictions_path)
    if predictions["manifest_sha256"] != sha256(manifest_path) or predictions["kind"] != manifest["kind"]:
        raise ValueError("Predictions were generated for a different manifest")
    if predictions["split"] != "test":
        raise ValueError("External evaluation requires the test split")
    records = [r for r in manifest["records"] if r["split"] == "test"]
    if any(r["source"] != "LAV-DF" for r in records):
        raise ValueError("External evaluation expects LAV-DF test records")
    if set(predictions["results"]) != {r["id"] for r in records}:
        raise ValueError("Missing or extra test predictions. Evaluation must include real clips too.")
    if any(result["status"] != "assessed" for result in predictions["results"].values()):
        raise ValueError("Some test clips could not be assessed. Report and fix coverage before full evaluation.")
    report = calculate_metrics(records, predictions["results"])
    report.update({
        "schema_version": 1, "kind": manifest["kind"], "manifest_sha256": sha256(manifest_path),
        "checkpoint_sha256": predictions["checkpoint_sha256"],
        "feature_sha256": predictions["feature_sha256"], "policy": predictions["policy"],
        "protocol": "LAV-DF annotation-first AP, strict IoU > threshold, seconds",
        "official_test_complete": "official_metadata_sha256" in manifest,
        "score_units": "fraction", "predictions_sha256": sha256(predictions_path),
    })
    write_json(output, report)
    return report


def compare(original_path, finetuned_path, output):
    original, finetuned = read_json(original_path), read_json(finetuned_path)
    for key in ("manifest_sha256", "feature_sha256", "kind", "protocol", "clips"):
        if original[key] != finetuned[key]:
            raise ValueError(f"Comparison mismatch in {key}")
    for key in ("method", "quantiles", "smooth_frames", "max_proposals", "dev_clip_ids"):
        if original["policy"][key] != finetuned["policy"][key]:
            raise ValueError(f"Different proposal-generation settings: {key}")
    report = {
        "kind": original["kind"], "clips": original["clips"],
        "AP_change_percentage_points": {
            key: 100 * (finetuned["AP"][key] - original["AP"][key]) for key in original["AP"]
        },
        "original_AP_percent": {key: 100 * value for key, value in original["AP"].items()},
        "finetuned_AP_percent": {key: 100 * value for key, value in finetuned["AP"].items()},
        "original_report_sha256": sha256(original_path), "finetuned_report_sha256": sha256(finetuned_path),
    }
    write_json(output, report)
    return report

