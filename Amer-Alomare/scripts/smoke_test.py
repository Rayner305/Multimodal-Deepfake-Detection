"""Exercise the real released head with explicitly synthetic feature fixtures.

This verifies plumbing and checkpoint compatibility. Its metrics are not
evidence of detection performance on videos.
"""

import argparse
import ast
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avsync.data import load_manifest, read_json, write_json
from avsync.evaluation import calculate_metrics, compare, evaluate
from avsync.inference import calibrate, intervals, predict
from avsync.model import DEFAULT_CHECKPOINT, ROOT, load_head
from avsync.training import frame_batches, train


def expect_failure(function):
    try:
        function()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("Expected invalid input to be rejected")


def verify_metrics():
    records = [{"id": "fake", "duration": 4, "segments": [[1, 2]]},
               {"id": "real", "duration": 4, "segments": []}]
    results = {
        "fake": {"segments": [{"start": 1, "end": 2, "score": 0.8}]},
        "real": {"segments": [{"start": 0, "end": 1, "score": 0.9}]},
    }
    metrics = calculate_metrics(records, results)
    assert metrics["AP"]["0.50"] == 0.5  # The higher-scoring real false positive counts.
    assert metrics["AR"]["100"] == 1.0  # Fewer than 100 proposals still works.
    empty = calculate_metrics(records, {r["id"]: {"segments": []} for r in records})
    assert empty["AP"]["0.50"] == 0
    boundary = calculate_metrics(records[:1], {"fake": {"segments": [{"start": 1, "end": 3, "score": 1}]}})
    assert boundary["AP"]["0.50"] == 0  # The official benchmark uses >, not >=.
    assert intervals(np.array([1., 1., 0., 1.]), 0.5, 0.16) == [
        {"start": 0.0, "end": 0.08, "score": 1.0}, {"start": 0.12, "end": 0.16, "score": 1.0},
    ]
    # Load just the official AP class to cross-check independently of its
    # Lightning/video-loader dependencies. All extracted code is pinned upstream.
    parsed = ast.parse((ROOT / "third_party/LAV-DF/metrics.py").read_text())
    ap_class = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "AP")
    namespace = {}
    exec("from __future__ import annotations\n" + ast.unparse(ap_class), {
        "torch": torch, "tqdm": lambda values: values,
        "iou_1d": lambda p, q: torch.clamp(
            torch.minimum(p[:, None, 1], q[None, :, 1]) - torch.maximum(p[:, None, 0], q[None, :, 0]), min=0
        ) / ((p[:, 1] - p[:, 0])[:, None] + (q[:, 1] - q[:, 0])[None, :] - torch.clamp(
            torch.minimum(p[:, None, 1], q[None, :, 1]) - torch.maximum(p[:, None, 0], q[None, :, 0]), min=0)),
    }, namespace)
    official = namespace["AP"]([0.5, 0.75, 0.95])
    # AP refers to its own class name as a global.
    official.__call__.__globals__["AP"] = namespace["AP"]
    reference = official(
        [SimpleNamespace(file=r["id"], fake_periods=r["segments"]) for r in records],
        {identifier: [[p["score"], p["start"] * 25, p["end"] * 25] for p in value["segments"]]
         for identifier, value in results.items()},
    )
    assert all(abs(float(reference[t]) - metrics["AP"][f"{t:.2f}"]) < 1e-6 for t in reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify_metrics()
    generator = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="avsync-smoke-") as directory:
        folder = Path(directory)
        records = []
        for index, split in enumerate(("train", "train", "dev", "dev", "test", "test")):
            visual = generator.normal(size=(40, 1024)).astype(np.float32)
            audio = visual + generator.normal(0, 0.05, visual.shape).astype(np.float32)
            segments = []
            if index == 4:
                audio[12:20] = audio[4:12].copy()
                segments = [[0.48, 0.8]]
            feature_path = folder / f"{index}.npz"
            np.savez(feature_path, visual=visual, audio=audio)
            records.append({"id": str(index), "source": "HDTF" if split != "test" else "LAV-DF",
                            "language": "en", "group_id": f"speaker-{index}", "split": split,
                            "duration": 1.6, "fps": 25, "segments": segments,
                            "feature_path": str(feature_path)})
        path = folder / "manifest.json"
        write_json(path, {"schema_version": 1, "kind": "synthetic_smoke_test", "records": records})
        config = {"tau": 3, "batch_size": 13, "learning_rate": 1e-5, "epochs": 2,
                  "patience": 2, "seed": 42, "max_frames_per_clip": 40}
        model = load_head(DEFAULT_CHECKPOINT, args.device)
        visual, audio, valid = next(frame_batches(records[0], 3, 1, None))
        assert audio.shape == (1, 7, 1024) and valid.tolist() == [[False, False, False, True, True, True, True]]
        assert model(visual.to(args.device), visual.to(args.device)).shape == (1, 1)
        trained = train(path, DEFAULT_CHECKPOINT, folder / "train", config, args.device)
        original_weights = load_head(DEFAULT_CHECKPOINT, "cpu").state_dict()
        updated = load_head(trained, "cpu").state_dict()
        assert any(not torch.equal(original_weights[key], updated[key]) for key in updated)
        for name, checkpoint in (("original", DEFAULT_CHECKPOINT), ("finetuned", trained)):
            policy = calibrate(path, checkpoint, folder / f"{name}-policy.json", args.device)
            predict(path, checkpoint, policy, folder / f"{name}-predictions.json", args.device)
            evaluate(path, folder / f"{name}-predictions.json", folder / f"{name}-report.json")
        result = compare(folder / "original-report.json", folder / "finetuned-report.json", folder / "comparison.json")
        assert result["kind"] == "synthetic_smoke_test"
        bad = read_json(path)
        bad["records"][2]["group_id"] = bad["records"][0]["group_id"]
        write_json(folder / "bad.json", bad)
        expect_failure(lambda: load_manifest(folder / "bad.json"))
        bad_prediction = read_json(folder / "original-predictions.json")
        del bad_prediction["results"]["5"]
        write_json(folder / "bad-predictions.json", bad_prediction)
        expect_failure(lambda: evaluate(path, folder / "bad-predictions.json", folder / "bad-report.json"))
    print(f"PASS: released checkpoint, two training epochs, calibration, inference, temporal metrics, comparison and invalid-input checks ({args.device}).")
    print("Synthetic fixtures only. No real-world accuracy result was produced.")


if __name__ == "__main__":
    main()

