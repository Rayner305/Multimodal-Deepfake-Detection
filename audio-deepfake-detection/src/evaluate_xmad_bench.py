"""
Reproducible evaluation pipeline for XLS-R-1B models on XMAD-Bench English (N = 1,000).
Computes ROC-AUC, EER, Average Precision, F1, Confusion Matrix, Latency, and RTF.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from transformers import AutoModelForAudioClassification
from detect import load_audio_16k_mono, extract_windows, SAMPLE_RATE


def compute_eer(y_true: np.ndarray, y_score: np.ndarray):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    eer_thresh = float(interp1d(fpr, thresholds)(eer))
    return float(eer * 100.0), eer_thresh


@torch.no_grad()
def evaluate_dataset(model, metadata_df: pd.DataFrame, audio_root: Path, device: torch.device, threshold: float):
    rows = []
    for _, row in metadata_df.iterrows():
        clip_path = audio_root / row["filepath"]
        t0 = time.perf_counter()
        wav = load_audio_16k_mono(str(clip_path))
        windows = extract_windows(wav)
        prep_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        probs = []
        for w in windows:
            w_norm = (w - np.mean(w)) / (np.std(w) + 1e-7)
            inputs = torch.tensor(w_norm, dtype=torch.float32, device=device).unsqueeze(0)
            logits = model(inputs).logits
            probs.append(torch.softmax(logits, dim=-1)[0, 1].item())
        inf_ms = (time.perf_counter() - t1) * 1000.0

        fake_score = float(np.mean(probs))
        pred_label = int(fake_score >= threshold)
        dur_sec = len(wav) / SAMPLE_RATE

        rows.append({
            "clip_id": row["clip_id"],
            "dataset": row.get("dataset", "XMAD-Bench-English"),
            "true_label": int(row["label"]),
            "fake_score": round(fake_score, 6),
            "pred_label": pred_label,
            "threshold": round(threshold, 6),
            "prep_time_ms": round(prep_ms, 3),
            "inference_time_ms": round(inf_ms, 3),
            "total_time_ms": round(prep_ms + inf_ms, 3),
            "duration_sec": round(dur_sec, 3),
        })

    pred_df = pd.DataFrame(rows)
    y_true = pred_df["true_label"].to_numpy()
    y_score = pred_df["fake_score"].to_numpy()
    y_pred = pred_df["pred_label"].to_numpy()

    eer_pct, _ = compute_eer(y_true, y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0, 1])

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "eer_percent": round(eer_pct, 2),
        "average_precision": round(float(average_precision_score(y_true, y_score)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "real_precision": round(float(prec[0]), 4),
        "real_recall": round(float(rec[0]), 4),
        "real_f1": round(float(f1[0]), 4),
        "fake_precision": round(float(prec[1]), 4),
        "fake_recall": round(float(rec[1]), 4),
        "fake_f1": round(float(f1[1]), 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "fpr": round(float(fp / (fp + tn)), 4),
        "fnr": round(float(fn / (fn + tp)), 4),
        "real_time_factor_rtf": round(float((pred_df["total_time_ms"].sum() / 1000.0) / pred_df["duration_sec"].sum()), 5),
    }
    return pred_df, metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate XLS-R-1B on XMAD-Bench.")
    parser.add_argument("--metadata-csv", type=str, required=True, help="CSV with clip_id, filepath, label.")
    parser.add_argument("--audio-dir", type=str, required=True, help="Root directory containing audio clips.")
    parser.add_argument("--model-id", type=str, default="thegoatcc/xls-r-1b-antideepfake-finetuned")
    parser.add_argument("--threshold", type=float, default=0.4336143732070923)
    parser.add_argument("--output-dir", type=str, default="results/reproduced")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForAudioClassification.from_pretrained(args.model_id).to(device)
    model.eval()

    meta_df = pd.read_csv(args.metadata_csv)
    pred_df, metrics = evaluate_dataset(model, meta_df, Path(args.audio_dir), device, args.threshold)

    pred_df.to_csv(out / "predictions.csv", index=False)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
