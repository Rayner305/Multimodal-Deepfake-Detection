"""Generate timing-preserving frame scores and temporal proposals."""

import numpy as np
import torch

from .data import TRAIN_SOURCES, load_features, load_manifest, sha256, write_json
from .model import load_head


def score_frames(model, record, device, batch_size=256):
    visual, audio = load_features(record)
    scores = []
    model.eval()
    with torch.inference_mode():
        for begin in range(0, len(visual), batch_size):
            v = torch.from_numpy(visual[begin:begin + batch_size]).to(device)
            a = torch.from_numpy(audio[begin:begin + batch_size]).to(device)
            # The published head returns an alignment logit. Negation matches
            # the authors' eval.py logsumexp(-output) anomaly convention.
            scores.extend((-model(v, a).squeeze(-1)).cpu().tolist())
    return np.asarray(scores, dtype=np.float64)


def aggregate_clip_score(scores):
    maximum = float(scores.max())
    return maximum + float(np.log(np.exp(scores - maximum).sum()))


def smooth_scores(scores, width):
    if width < 1 or width % 2 != 1:
        raise ValueError("Smoothing width must be a positive odd number of frames")
    pad = width // 2
    return np.convolve(np.pad(scores, pad, mode="edge"), np.ones(width) / width, mode="valid")


def intervals(scores, threshold, duration, fps=25, min_frames=1):
    active = scores >= threshold
    changes = np.diff(np.r_[False, active, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return [
        {"start": float(start / fps), "end": float(min(end / fps, duration)),
         "score": float(scores[start:end].mean())}
        for start, end in zip(starts, ends)
        if end - start >= min_frames and start / fps < duration
    ]


def propose(scores, policy, duration):
    scores = smooth_scores(scores, policy["smooth_frames"])
    proposals = []
    for threshold in policy["thresholds"]:
        proposals.extend(intervals(scores, threshold, duration))
    proposals.sort(key=lambda p: p["score"], reverse=True)
    result = []
    for proposal in proposals:
        if any(proposal["start"] == other["start"] and proposal["end"] == other["end"] for other in result):
            continue
        result.append(proposal)
        if len(result) == policy["max_proposals"]:
            break
    return result


def calibrate(manifest_path, checkpoint, output, device, smooth_frames=3):
    manifest = load_manifest(manifest_path)
    records = [r for r in manifest["records"] if r["split"] == "dev" and r["source"] in TRAIN_SOURCES]
    if not records:
        raise ValueError("Calibration needs authentic development clips from the training sources")
    model = load_head(checkpoint, device)
    scores = np.concatenate([smooth_scores(score_frames(model, r, device), smooth_frames) for r in records])
    quantiles = [0.90, 0.95, 0.975, 0.99]
    policy = {
        "schema_version": 1, "kind": manifest["kind"], "method": "development_real_score_quantiles",
        "thresholds": np.quantile(scores, quantiles).tolist(), "quantiles": quantiles,
        "smooth_frames": smooth_frames, "max_proposals": 100,
        "manifest_sha256": sha256(manifest_path), "checkpoint_sha256": sha256(checkpoint),
        "dev_clip_ids": [r["id"] for r in records],
    }
    write_json(output, policy)
    return policy


def predict(manifest_path, checkpoint, policy, output, device, split="test"):
    manifest = load_manifest(manifest_path)
    if sha256(checkpoint) != policy["checkpoint_sha256"] or manifest["kind"] != policy["kind"]:
        raise ValueError("The proposal policy must be calibrated for this checkpoint and data kind")
    records = [r for r in manifest["records"] if r["split"] == split]
    if not records:
        raise ValueError(f"No {split} clips")
    model = load_head(checkpoint, device)
    results = {}
    feature_fingerprints = {}
    for record in records:
        scores = score_frames(model, record, device)
        feature_fingerprints[record["id"]] = sha256(record["feature_path"])
        clip_score = aggregate_clip_score(scores)
        results[record["id"]] = {
            "status": "assessed", "clip_score": clip_score,
            "score_type": "uncalibrated_misalignment_logit",
            "fps": 25, "frame_scores": scores.tolist(), "segments": propose(scores, policy, record["duration"]),
        }
        print(f"Scored {record['id']}", flush=True)
    result = {
        "schema_version": 1, "kind": manifest["kind"], "manifest_sha256": sha256(manifest_path),
        "checkpoint_sha256": sha256(checkpoint), "policy": policy,
        "feature_sha256": feature_fingerprints, "split": split, "results": results,
    }
    write_json(output, result)
    return result

