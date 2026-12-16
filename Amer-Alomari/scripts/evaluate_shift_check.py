"""Compare original and fine-tuned heads on the same controlled timing errors."""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from avsync.data import read_json, sha256, write_json
from avsync.evaluation import temporal_iou
from avsync.inference import aggregate_clip_score, propose, score_frames, smooth_scores
from avsync.model import DEFAULT_CHECKPOINT, load_head


def assess(cases, checkpoint, policy, device):
    if policy["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Calibration policy does not match checkpoint")
    model = load_head(checkpoint, device)
    rows = []
    for case in cases:
        if sha256(case["feature_path"]) != case["feature_sha256"]:
            raise ValueError("A diagnostic feature file changed after preparation")
        scores = score_frames(model, case, device)
        smoothed = smooth_scores(scores, policy["smooth_frames"])
        mask = np.zeros(len(scores), dtype=bool)
        for start, end in case["segments"]:
            mask[int(round(start * 25)):int(round(end * 25))] = True
        active = smoothed >= policy["thresholds"][0]
        proposals = propose(scores, policy, case["duration"])
        row = {
            "id": case["id"], "reference_id": case["reference_id"], "language": case["language"],
            "mode": case["mode"], "shift_ms": case["shift_ms"],
            "mean_score": float(scores.mean()),
            "clip_score": aggregate_clip_score(scores),
            "flagged_frame_fraction": float(active.mean()),
            "inside_flagged_fraction": float(active[mask].mean()) if mask.any() else None,
            "outside_flagged_fraction": float(active[~mask].mean()) if (~mask).any() else None,
            "inside_mean_score": float(scores[mask].mean()) if mask.any() else None,
            "outside_mean_score": float(scores[~mask].mean()) if (~mask).any() else None,
            "proposals": proposals, "frame_scores": scores.tolist(),
        }
        if case["mode"] == "local":
            overlaps = temporal_iou([[p["start"], p["end"]] for p in proposals], case["segments"])
            row["best_proposal_iou"] = float(overlaps.max()) if overlaps.size else 0.0
        rows.append(row)
    baselines = {r["reference_id"]: r for r in rows if r["mode"] == "global" and r["shift_ms"] == 0}
    for row in rows:
        baseline = baselines[row["reference_id"]]
        row["mean_score_change_from_aligned"] = row["mean_score"] - baseline["mean_score"]
        row["clip_score_change_from_aligned"] = row["clip_score"] - baseline["clip_score"]
        if row["mode"] == "local":
            base_scores = np.asarray(baseline["frame_scores"])
            row["inside_score_change_from_aligned"] = row["inside_mean_score"] - float(base_scores[50:100].mean())
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="data/shift-check/cases.json")
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--original-policy", required=True)
    parser.add_argument("--finetuned-policy", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    diagnostic = read_json(args.cases)
    if diagnostic["kind"] != "controlled_waveform_shift_diagnostic":
        raise ValueError("Expected controlled waveform cases")
    policies = {"original": read_json(args.original_policy), "finetuned": read_json(args.finetuned_policy)}
    for key in ("method", "quantiles", "smooth_frames", "max_proposals", "dev_clip_ids"):
        if policies["original"][key] != policies["finetuned"][key]:
            raise ValueError(f"Different proposal procedures for the two heads: {key}")
    for policy in policies.values():
        if policy["manifest_sha256"] != diagnostic["source_manifest_sha256"]:
            raise ValueError("Diagnostic and policies use different source manifests")
    report = {"kind": diagnostic["kind"], "scope": diagnostic["scope"], "cases_sha256": sha256(args.cases),
              "model_results": {}, "summary": {}, "local_edit_note": diagnostic["local_edit_note"]}
    for name, checkpoint in (("original", DEFAULT_CHECKPOINT), ("finetuned", args.finetuned)):
        rows = assess(diagnostic["cases"], checkpoint, policies[name], args.device)
        report["model_results"][name] = {"checkpoint_sha256": sha256(checkpoint), "rows": rows}
        globals_shifted = [r for r in rows if r["mode"] == "global" and r["shift_ms"]]
        localized = [r for r in rows if r["mode"] == "local"]
        report["summary"][name] = {
            "global_shift_pairs": len(globals_shifted),
            "global_pairs_with_increased_mean_score": sum(r["mean_score_change_from_aligned"] > 0 for r in globals_shifted),
            "global_pairs_with_increased_clip_score": sum(r["clip_score_change_from_aligned"] > 0 for r in globals_shifted),
            "median_global_mean_score_increase": float(np.median([r["mean_score_change_from_aligned"] for r in globals_shifted])),
            "local_shift_pairs": len(localized),
            "local_pairs_with_increased_inside_score": sum(r["inside_score_change_from_aligned"] > 0 for r in localized),
            "mean_local_inside_flagged_fraction": float(np.mean([r["inside_flagged_fraction"] for r in localized])),
            "mean_local_outside_flagged_fraction": float(np.mean([r["outside_flagged_fraction"] for r in localized])),
            "local_cases_with_proposal_iou_over": {
                f"{threshold:.2f}": sum(r["best_proposal_iou"] > threshold for r in localized)
                for threshold in (0.50, 0.75, 0.95)
            },
        }
        print(name, report["summary"][name], flush=True)
    write_json(args.output, report)
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["model", "clip", "language", "mode", "shift_ms", "mean_score", "mean_change_from_aligned", "clip_score", "clip_score_change", "flagged_fraction"])
    for name, result in report["model_results"].items():
        for row in result["rows"]:
            writer.writerow([name, row["reference_id"], row["language"], row["mode"], row["shift_ms"],
                             row["mean_score"], row["mean_score_change_from_aligned"], row["clip_score"],
                             row["clip_score_change_from_aligned"], row["flagged_frame_fraction"]])
    Path(args.output).with_suffix(".csv").write_text(table.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()

