"""Frozen AV-HuBERT Large feature extraction in its Python 3.10 environment."""

import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from python_speech_features import logfbank
from scipy.io import wavfile
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from avsync.data import load_features, load_manifest, sha256, write_json


def load_backbone(checkpoint):
    # Match the aliases restored by the authors' extraction script for fairseq.
    np.float = np.float64
    np.int = np.int_
    sys.path.insert(0, str(ROOT / "third_party/av_hubert/fairseq"))
    sys.path.insert(0, str(ROOT / "third_party/av_hubert"))
    # The legacy repository selects package imports based on sys.argv length.
    # Import its package consistently from both the CLI and Python callers.
    original_argv = sys.argv
    try:
        sys.argv = [*original_argv, "--avhubert-package-mode"]
        importlib.import_module("avhubert")
    finally:
        sys.argv = original_argv
    from fairseq import checkpoint_utils
    avhubert_utils = importlib.import_module("avhubert.utils")
    models, _, task = checkpoint_utils.load_model_ensemble_and_task([str(checkpoint)])
    model = models[0]
    if hasattr(model, "decoder"):
        model = model.encoder.w2v_model
    model.cpu().eval().requires_grad_(False)
    transforms = avhubert_utils.Compose([
        avhubert_utils.Normalize(0.0, 255.0),
        avhubert_utils.CenterCrop((task.cfg.image_crop_size, task.cfg.image_crop_size)),
        avhubert_utils.Normalize(task.cfg.image_mean, task.cfg.image_std),
    ])
    return model, transforms, avhubert_utils


def audio_features(path):
    sample_rate, waveform = wavfile.read(path)
    if sample_rate != 16000 or waveform.ndim != 1 or waveform.dtype != np.int16:
        raise ValueError("Expected prepared mono PCM16 audio at 16 kHz")
    waveform = waveform.astype(np.float32) / 32768.0
    features = logfbank(waveform, samplerate=sample_rate).astype(np.float32)
    padding = (-len(features)) % 4
    features = np.pad(features, ((0, padding), (0, 0))).reshape(-1, 104)
    tensor = torch.from_numpy(features)
    return F.layer_norm(tensor, tensor.shape[1:])[None].transpose(1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", default="data/assets/self_large_vox_433h.pt")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    manifest = load_manifest(args.manifest)
    model, transforms, avhubert_utils = load_backbone(args.checkpoint)
    checkpoint_hash = sha256(args.checkpoint)
    for record in manifest["records"]:
        destination = Path(record["feature_path"])
        provenance = {"backbone_sha256": checkpoint_hash, "roi_sha256": sha256(record["roi_path"]),
                      "audio_sha256": sha256(record["audio_path"]), "preprocessing": record["preprocessing"]}
        sidecar = destination.with_suffix(".json")
        if destination.exists() and sidecar.exists():
            from avsync.data import read_json
            if read_json(sidecar) == provenance:
                load_features(record)
                print(f"Cache valid: {record['id']}", flush=True)
                continue
        frames = torch.from_numpy(transforms(avhubert_utils.load_video(record["roi_path"]))).float()[None, None]
        audio = audio_features(record["audio_path"])
        if abs(frames.shape[2] - audio.shape[-1]) > 2:
            raise ValueError(f"{record['id']}: audio and video feature timelines differ")
        length = min(frames.shape[2], audio.shape[-1])
        frames, audio = frames[:, :, :length], audio[:, :, :length]
        with torch.inference_mode():
            audio_embedding, _ = model.extract_finetune({"video": None, "audio": audio}, None, None)
            visual_embedding, _ = model.extract_finetune({"video": frames, "audio": None}, None, None)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, visual=visual_embedding.squeeze(0).numpy(), audio=audio_embedding.squeeze(0).numpy())
        os.replace(temporary, destination)
        load_features(record)
        write_json(sidecar, provenance)
        print(f"Extracted {record['id']}: {length} frames", flush=True)


if __name__ == "__main__":
    main()

