"""Run the paired AVH-Align evaluation on the staged LAV-DF test split."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from extract_features import ROOT, audio_features, load_backbone
from prepare_media import InsufficientFaceCoverage, prepare
from avsync.data import read_json, sha256, write_json
from avsync.evaluation import calculate_metrics, compare
from avsync.inference import aggregate_clip_score, propose
from avsync.model import DEFAULT_CHECKPOINT, load_head


DATA = ROOT / "data/lav-df"
BACKBONE = ROOT / "data/assets/self_large_vox_433h.pt"
WORKER = threading.local()


def prepare_clip(record, scratch, transforms, utils):
    if not hasattr(WORKER, "landmarks"):
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        facemark = cv2.face.createFacemarkLBF()
        facemark.loadModel(str(ROOT / "data/assets/lbfmodel.yaml"))
        WORKER.landmarks = cascade, facemark
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        try:
            media = prepare(record, Path(directory), "opencv-lbf", WORKER.landmarks, None)
        except InsufficientFaceCoverage as error:
            return {"status": "insufficient_face_coverage", "video_frames": error.total,
                    "face_coverage": error.valid / error.total}, None, None
        frames = transforms(utils.load_video(media["roi_path"])).astype(np.float32)
        audio = audio_features(media["audio_path"])
        length = min(len(frames), audio.shape[-1])
        # The release records separate audio and video lengths. Compare decoded
        # audio to its own sample count, allowing AAC packet and filter rounding.
        expected_audio_seconds = record["audio_samples"] / 16000
        if length < 1 or abs(audio.shape[-1] / 25 - expected_audio_seconds) > 2 * 1024 / 16000 + 1 / 25:
            raise ValueError(f"{record['id']}: decoded audio differs from its release metadata")
        details = {"status": "assessed", "video_frames": len(frames), "audio_feature_frames": audio.shape[-1],
                   "scored_frames": length, "face_coverage": media["preprocessing"]["face_coverage"],
                   "source_sha256": media["preprocessing"]["source_sha256"]}
        return details, torch.from_numpy(frames[:length])[None, None], audio[:, :, :length]


@torch.inference_mode()
def score_pair(prepared, duration, backbone, heads, policies):
    details, frames, audio = prepared
    if frames is None:
        return {**details, **{name: {"segments": []} for name in heads}}
    visual, _ = backbone.extract_finetune({"video": frames.cuda(), "audio": None}, None, False)
    acoustic, _ = backbone.extract_finetune({"video": None, "audio": audio.cuda()}, None, False)
    if visual.shape != acoustic.shape or tuple(visual.shape) != (1, details["scored_frames"], 1024):
        raise ValueError("Unexpected backbone feature shape")
    visual, acoustic = F.normalize(visual[0]), F.normalize(acoustic[0])
    for embedding in (visual, acoustic):
        if not torch.allclose(embedding.norm(dim=1), torch.ones_like(embedding[:, 0]), atol=1e-5):
            raise ValueError("Invalid normalized embeddings")
    digest = hashlib.sha256(visual.cpu().numpy().tobytes())
    digest.update(acoustic.cpu().numpy().tobytes())
    details["feature_sha256"] = digest.hexdigest()
    for name, head in heads.items():
        scores = (-head(visual, acoustic)).flatten().double().cpu().numpy()
        if not np.isfinite(scores).all() or len(scores) != details["scored_frames"]:
            raise ValueError("Invalid head output")
        segments = propose(scores, policies[name], duration)
        if any(not 0 <= p["start"] < p["end"] <= duration for p in segments):
            raise ValueError("Proposal outside annotated timeline")
        details[name] = {"clip_score": aggregate_clip_score(scores), "frame_scores": scores.tolist(),
                         "segments": segments}
    return details


def load_run(args):
    inventory = read_json(DATA / "inventory.json")
    for field, filename in (("manifest_sha256", "manifest.json"), ("metadata_sha256", "metadata.min.json")):
        if sha256(DATA / filename) != inventory[field]:
            raise ValueError(f"Staged {filename} changed")
    manifest = read_json(DATA / "manifest.json")
    records = manifest["records"]
    meta = {r["file"]: r for r in read_json(DATA / "metadata.min.json") if r["split"] == "test"}
    if len(meta) != len(records) or set(meta) != {r["id"] for r in records}:
        raise ValueError("Manifest coverage differs from the official split")
    for r in records:
        m = meta[r["id"]]
        r["video_frames"] = m["video_frames"]
        r["audio_samples"] = m["audio_frames"]
        r["category"] = f"audio={m['modify_audio']},video={m['modify_video']}"
    if args.small_batch:
        groups = defaultdict(list)
        for r in sorted(records, key=lambda r: r["id"]):
            groups[r["category"]].append(r)
        records = [r for group in groups.values() for r in group[:2]]
    checkpoints = {"original": DEFAULT_CHECKPOINT, "finetuned": args.training_run / "best.pt"}
    policies = {"original": read_json(ROOT / "runs/epic-pilot/original-policy.json"),
                "finetuned": read_json(args.training_run / "policy.json")}
    for name, path in checkpoints.items():
        if sha256(path) != policies[name]["checkpoint_sha256"] or policies[name]["kind"] != "real":
            raise ValueError(f"Policy does not belong to {name} checkpoint")
    for key in ("method", "manifest_sha256", "dev_clip_ids", "quantiles", "max_proposals", "smooth_frames"):
        if policies["original"][key] != policies["finetuned"][key]:
            raise ValueError(f"Development calibration differs in {key}")
    backbone_hash = sha256(BACKBONE)
    if backbone_hash != "2689a9e9e8d601b30f9181342017dc0215669990732d8920ac7065c88f81d954":
        raise ValueError("Unexpected AV-HuBERT release checkpoint")
    config = {"scope": "small_batch" if args.small_batch else "official_test",
              "manifest_sha256": inventory["manifest_sha256"], "metadata_sha256": inventory["metadata_sha256"],
              "backbone_sha256": backbone_hash, "policies": policies, "clips": len(records),
              "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
              "implementation_sha256": {p.name: sha256(p) for p in
                  (Path(__file__), ROOT / "scripts/prepare_media.py", ROOT / "scripts/extract_features.py",
                   ROOT / "avsync/inference.py", ROOT / "avsync/evaluation.py")}}
    return records, checkpoints, policies, config


def result_path(output, record):
    return output / "clips" / (Path(record["id"]).stem + ".json")


def finish(records, args, config):
    counts = Counter()
    covered = Counter()
    features = {}
    results = {name: {} for name in config["policies"]}
    for r in records:
        row = read_json(result_path(args.output, r))
        if row["id"] != r["id"]:
            raise ValueError("Stored clip ID mismatch")
        counts[row["status"]] += 1
        if row["status"] == "assessed":
            covered[r["category"]] += 1
        features[r["id"]] = row.get("feature_sha256", row["status"])
        for name in results:
            results[name][r["id"]] = {"segments": row[name]["segments"]}
    if args.small_batch and set(covered) != {r["category"] for r in records}:
        raise ValueError("Small batch could not score an example from every category")
    for name, predictions in results.items():
        policy = config["policies"][name]
        report = calculate_metrics(records, predictions)
        report.update({"kind": "real", "protocol": "LAV-DF annotation-first AP; all clips including face abstentions",
                       "official_test_complete": not args.small_batch, "manifest_sha256": config["manifest_sha256"],
                       "feature_sha256": features, "policy": policy, "checkpoint_sha256": policy["checkpoint_sha256"],
                       "coverage": counts, "assessed_by_category": covered})
        write_json(args.output / f"{name}-report.json", report)
    result = compare(args.output / "original-report.json", args.output / "finetuned-report.json", args.output / "comparison.json")
    result.update({"scope": config["scope"], "coverage": counts, "assessed_by_category": covered})
    write_json(args.output / "comparison.json", result)


def run(args):
    status = args.output / "progress.json"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    records, checkpoints, policies, config = load_run(args)
    provenance = args.output / "configuration.json"
    if provenance.exists() and read_json(provenance) != config:
        raise ValueError("Existing run has different inputs or code; choose a fresh output folder")
    write_json(provenance, config)
    remaining = [r for r in records if not result_path(args.output, r).exists()]
    done = len(records) - len(remaining)
    progress = {"phase": "loading_gpu", "pid": os.getpid(), "total": len(records), "processed": done}
    write_json(status, progress)
    # Fairseq predates the weights-only default. Scope legacy loading to the verified backbone.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        backbone, transforms, utils = load_backbone(BACKBONE)
    finally:
        os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    backbone.cuda()
    heads = {name: load_head(path, "cuda").eval() for name, path in checkpoints.items()}
    scratch = args.output / "scratch"
    scratch.mkdir(exist_ok=True)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Bound memory use while CPU workers prepare the next clips.
        from collections import deque
        pending = deque()
        it = iter(remaining)
        def submit():
            r = next(it, None)
            if r is not None:
                pending.append((r, pool.submit(prepare_clip, r, scratch, transforms, utils)))
        for _ in range(args.workers + 1):
            submit()
        while pending:
            record, future = pending.popleft()
            try:
                row = score_pair(future.result(), record["duration"], backbone, heads, policies)
            except Exception as error:
                raise RuntimeError(f"Failed on {record['id']}: {error}") from error
            write_json(result_path(args.output, record), {"id": record["id"], **row})
            submit()
            done += 1
            speed = (done - (len(records) - len(remaining))) / (time.monotonic() - started)
            progress.update(phase="scoring", processed=done, last_clip=record["id"], last_status=row["status"],
                            clips_per_minute=round(speed * 60, 2))
            write_json(status, progress)
            if done <= 10 or done % 100 == 0:
                print(f"{done}/{len(records)} {record['id']} {row['status']}", flush=True)
    write_json(status, {**progress, "phase": "calculating_metrics"})
    finish(records, args, config)
    write_json(status, {**progress, "phase": "complete"})


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--small-batch", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "worker.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(args)
        except BaseException as error:
            progress_path = args.output / "progress.json"
            previous = read_json(progress_path) if progress_path.exists() else {}
            write_json(progress_path, {**previous, "phase": "stopped", "error": str(error)})
            raise
