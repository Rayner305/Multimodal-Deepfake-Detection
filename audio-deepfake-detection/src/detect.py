"""
Single-clip and directory inference script for Audio Deepfake Detection (XLS-R-1B).
Loads the fine-tuned checkpoint from Hugging Face Hub by default.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import AutoModelForAudioClassification

DEFAULT_MODEL_ID = "thegoatcc/xls-r-1b-antideepfake-finetuned"
DEFAULT_THRESHOLD = 0.4336143732070923
SAMPLE_RATE = 16000
WINDOW_SEC = 4.0
STRIDE_SEC = 2.0


def load_audio_16k_mono(audio_path: str) -> np.ndarray:
    wav, sr = sf.read(audio_path, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wav


def extract_windows(wav: np.ndarray, sr: int = SAMPLE_RATE, window_sec: float = WINDOW_SEC, stride_sec: float = STRIDE_SEC):
    win_len = int(window_sec * sr)
    stride_len = int(stride_sec * sr)
    if len(wav) <= win_len:
        if len(wav) < win_len:
            wav = np.pad(wav, (0, win_len - len(wav)), mode="constant")
        return [wav]
    windows = []
    for start in range(0, len(wav) - win_len + 1, stride_len):
        windows.append(wav[start : start + win_len])
    if (len(wav) - win_len) % stride_len != 0:
        windows.append(wav[-win_len:])
    return windows


@torch.no_grad()
def predict_clip(model, wav: np.ndarray, device: torch.device, threshold: float = DEFAULT_THRESHOLD) -> dict:
    windows = extract_windows(wav)
    probs = []
    for w in windows:
        w_norm = (w - np.mean(w)) / (np.std(w) + 1e-7)
        inputs = torch.tensor(w_norm, dtype=torch.float32, device=device).unsqueeze(0)
        logits = model(inputs).logits
        fake_prob = torch.softmax(logits, dim=-1)[0, 1].item()
        probs.append(fake_prob)

    mean_fake_score = float(np.mean(probs))
    pred_label = 1 if mean_fake_score >= threshold else 0
    return {
        "prediction": "FAKE" if pred_label == 1 else "REAL",
        "pred_label": pred_label,
        "fake_score": round(mean_fake_score, 6),
        "threshold": round(threshold, 6),
        "num_windows": len(windows),
        "duration_sec": round(len(wav) / SAMPLE_RATE, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Detect deepfake audio using fine-tuned XLS-R-1B.")
    parser.add_argument("audio_path", type=str, help="Path to a .wav/.flac/.mp3 file or folder of audio files.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="Hugging Face model repo or local path.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Decision threshold for FAKE.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForAudioClassification.from_pretrained(args.model_id).to(device)
    model.eval()

    target = Path(args.audio_path)
    files = [target] if target.is_file() else sorted(
        p for p in target.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}
    )

    results = []
    for fp in files:
        wav = load_audio_16k_mono(str(fp))
        res = predict_clip(model, wav, device=device, threshold=args.threshold)
        res["file"] = str(fp)
        results.append(res)
        print(f"{fp.name}: {res['prediction']} (fake_score={res['fake_score']:.4f}, threshold={res['threshold']:.4f})")

    if len(results) > 1:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
