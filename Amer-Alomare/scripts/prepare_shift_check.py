"""Create controlled waveform timing errors using shared, valid source support.

Positive shifts delay the audio relative to the mouth. Both streams use the
same interior reference window for every condition. No padded or wrapped
samples enter the experiment.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from avsync.data import load_manifest, sha256, write_json
from scripts.extract_features import audio_features, load_backbone

SHIFTS_MS = (-600, -400, -200, 0, 200, 400, 600)


def shifted_waveform(waveform, start, length, shift_samples):
    begin = start - shift_samples
    if begin < 0 or begin + length > len(waveform):
        raise ValueError("Shift would require samples outside the source audio")
    return waveform[begin:begin + length].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/epic-pilot/manifest.json")
    parser.add_argument("--output", default="data/shift-check")
    parser.add_argument("--backbone", default="data/assets/self_large_vox_433h.pt")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    records = [r for r in manifest["records"] if r["split"] == "dev"]
    if not records:
        raise ValueError("The diagnostic requires development clips")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "cases.json").exists():
        raise FileExistsError("This diagnostic already exists. Use a new output directory for another run.")
    torch.set_num_threads(args.threads)
    model, transforms, utils = load_backbone(args.backbone)
    cases = []
    for record in records:
        sample_rate, waveform = wavfile.read(record["audio_path"])
        if sample_rate != 16000 or waveform.dtype != np.int16 or waveform.ndim != 1:
            raise ValueError("Expected prepared mono PCM16 audio at 16 kHz")
        frames = utils.load_video(record["roi_path"])
        source_frames = min(len(frames), len(waveform) // 640)
        margin_frames = 15  # 600 ms of valid source context on either side.
        frame_count = source_frames - 2 * margin_frames
        if frame_count < 100:
            raise ValueError("Need at least four seconds of interior video after removing margins")
        reference = frames[margin_frames:margin_frames + frame_count]
        video_tensor = torch.from_numpy(transforms(reference)).float()[None, None]
        with torch.inference_mode():
            embedding, _ = model.extract_finetune({"video": video_tensor, "audio": None}, None, None)
        visual = embedding.squeeze(0).numpy()
        start_sample = margin_frames * 640
        sample_count = frame_count * 640
        baseline = shifted_waveform(waveform, start_sample, sample_count, 0)
        conditions = [("global", shift) for shift in SHIFTS_MS]
        conditions += [("local", -400), ("local", 400)]
        for mode, shift_ms in conditions:
            condition = f"{record['id']}-{mode}-{shift_ms:+d}ms"
            shift_samples = shift_ms * 16
            shifted = shifted_waveform(waveform, start_sample, sample_count, shift_samples)
            labels = []
            if mode == "local":
                # A two-second interior interval gets a known timing error.
                left, right = 2 * sample_rate, 4 * sample_rate
                localized = baseline.copy()
                localized[left:right] = shifted[left:right]
                shifted = localized
                labels = [[2.0, 4.0]]
            elif shift_ms:
                labels = [[0.0, frame_count / 25]]
            audio_path = output / f"{condition}.wav"
            wavfile.write(audio_path, sample_rate, shifted)
            audio_tensor = audio_features(audio_path)
            if audio_tensor.shape[-1] != len(visual):
                raise ValueError(f"Unequal reference and audio timelines in {condition}")
            with torch.inference_mode():
                audio_embedding, _ = model.extract_finetune({"video": None, "audio": audio_tensor}, None, None)
            feature_path = output / f"{condition}.npz"
            temporary = feature_path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, visual=visual, audio=audio_embedding.squeeze(0).numpy())
            temporary.replace(feature_path)
            cases.append({
                "id": condition, "reference_id": record["id"], "language": record["language"],
                "shift_ms": shift_ms, "mode": mode, "duration": frame_count / 25, "fps": 25,
                "segments": labels, "feature_path": str(feature_path), "audio_path": str(audio_path),
                "source_audio_sha256": sha256(record["audio_path"]),
                "source_roi_sha256": sha256(record["roi_path"]), "feature_sha256": sha256(feature_path),
                "reference_source_start_seconds": margin_frames / 25,
            })
            print(f"Extracted {condition}", flush=True)
    write_json(output / "cases.json", {
        "schema_version": 1, "kind": "controlled_waveform_shift_diagnostic",
        "source_split": "dev", "source_manifest_sha256": sha256(args.manifest),
        "backbone_sha256": sha256(args.backbone), "cases": cases,
        "shift_convention": "positive milliseconds delays audio relative to the visible mouth",
        "local_edit_note": "Local shifts use waveform splices at the two known boundaries.",
        "scope": "Timing sensitivity on reused development speakers; external detection accuracy remains unmeasured.",
    })


if __name__ == "__main__":
    main()

