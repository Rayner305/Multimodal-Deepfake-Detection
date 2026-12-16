"""Normalize both streams together and create timestamp-preserving mouth crops."""

import argparse
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from avsync.data import load_manifest, read_json, sha256, write_json


class InsufficientFaceCoverage(ValueError):
    def __init__(self, identifier, valid, total):
        self.valid = valid
        self.total = total
        super().__init__(f"{identifier}: insufficient face coverage ({valid}/{total})")


def run_ffmpeg(arguments):
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *arguments], check=True)


def prepare(record, destination, detector, landmark_model, max_seconds):
    identifier = record["id"]
    stem = str(record.get("source", "clip")).lower() + "-" + hashlib.sha256(identifier.encode()).hexdigest()[:16]
    canonical = destination / f"{stem}.mp4"
    roi_path = destination / f"{stem}_roi.mp4"
    audio_path = destination / f"{stem}.wav"
    duration_args = ["-t", str(max_seconds)] if max_seconds is not None else []
    offset = record.get("source_start_seconds", 0.0)
    run_ffmpeg([
        "-ss", str(offset), "-i", record["media_path"], *duration_args,
        "-filter_complex", "[0:v:0]fps=25[v];[0:a:0]aresample=16000:async=1:first_pts=0[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", str(canonical),
    ])
    # Landmark smoothing and mouth alignment reuse AV-HuBERT's original code.
    alignment_file = ROOT / "third_party/av_hubert/avhubert/preparation/align_mouth.py"
    spec = importlib.util.spec_from_file_location("avhubert_mouth_alignment", alignment_file)
    alignment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alignment)
    capture = cv2.VideoCapture(str(canonical))
    landmarks = []
    multiple_faces = 0
    while True:
        available, frame = capture.read()
        if not available:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if detector == "dlib":
            faces = landmark_model[0](gray, 1)
            points = None
            if len(faces) == 1:
                shape = landmark_model[1](gray, faces[0])
                points = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])
        else:
            faces = landmark_model[0].detectMultiScale(gray, 1.1, 5, minSize=(20, 20))
            points = None
            if len(faces):
                # For reviewed talking-head clips, use the largest visible face.
                face = max(faces, key=lambda box: box[2] * box[3])
                success, fitted = landmark_model[1].fit(frame, np.asarray([face]))
                if success:
                    points = fitted[0][0]
        multiple_faces += len(faces) > 1
        landmarks.append(points)
    capture.release()
    valid = sum(points is not None for points in landmarks)
    if not landmarks:
        raise ValueError(f"{identifier}: no decoded video frames")
    expected_frames = record.get("video_frames")
    if expected_frames is not None and abs(len(landmarks) - expected_frames) > 1:
        raise ValueError(f"{identifier}: decoded {len(landmarks)} frames, expected {expected_frames}")
    if valid / len(landmarks) < 0.8:
        raise InsufficientFaceCoverage(identifier, valid, len(landmarks))
    rois = alignment.crop_patch(
        str(canonical), alignment.landmarks_interpolate(landmarks),
        np.load(ROOT / "data/assets/20words_mean_face.npy"), [33, 36, 39, 42, 45], (256, 256),
        window_margin=12, start_idx=48, stop_idx=68, crop_height=96, crop_width=96,
    )
    if rois is None or len(rois) != len(landmarks):
        raise ValueError(f"{identifier}: incomplete mouth crop")
    writer = cv2.VideoWriter(str(roi_path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 96))
    if not writer.isOpened():
        raise RuntimeError("Could not open mouth-crop video encoder")
    for frame in rois:
        writer.write(frame)
    writer.release()
    run_ffmpeg(["-i", str(canonical), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path)])
    if record["source"] == "LAV-DF" and expected_frames is None and abs(len(rois) / 25 - record["duration"]) > 0.081:
        raise ValueError("Preprocessing changed the LAV-DF timeline")
    return {**record, "duration": len(rois) / 25, "roi_path": str(roi_path), "audio_path": str(audio_path),
            "canonical_path": str(canonical),
            "preprocessing": {"fps": 25, "landmark_detector": detector, "source_sha256": sha256(record["media_path"]),
                              "face_coverage": valid / len(landmarks), "mouth_crop": "avhubert_96x96",
                              "multiple_face_fraction": multiple_faces / len(landmarks),
                              "original_timing_retained": True}}


def main():
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest")
    inputs.add_argument("--epic-catalog")
    parser.add_argument("--output", required=True)
    parser.add_argument("--destination", default="data/prepared")
    parser.add_argument("--features-root", default="data/features")
    parser.add_argument("--landmarks", choices=["dlib", "opencv-lbf"], default="dlib")
    parser.add_argument("--dlib-predictor", default="data/assets/shape_predictor_68_face_landmarks.dat")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    if args.epic_catalog:
        records = []
        for item in read_json(args.epic_catalog)["recordings"]:
            records.append({"id": item["id"], "source": "EPIC", "language": item["language"],
                            "group_id": "EPIC/" + item["speaker"], "split": item["split"],
                            "media_path": item["media_path"], "duration": 1, "fps": 25, "segments": [],
                            "source_start_seconds": item.get("pilot_start_seconds", 0.0),
                            "feature_path": str((Path(args.features_root) / (item["id"] + ".npz")).resolve())})
        manifest = {"schema_version": 1, "kind": "real", "records": records,
                    "purpose": "EPIC engineering pilot, speech and visible-speaker review required"}
    else:
        manifest = load_manifest(args.manifest)
    if args.max_seconds is not None and any(r["split"] == "test" for r in manifest["records"]):
        raise ValueError("Test recordings must retain their entire annotated timeline")
    if args.landmarks == "dlib":
        import dlib
        landmark_model = (dlib.get_frontal_face_detector(), dlib.shape_predictor(args.dlib_predictor))
    else:
        landmark_model = (cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
                          cv2.face.createFacemarkLBF())
        landmark_model[1].loadModel(str(ROOT / "data/assets/lbfmodel.yaml"))
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for record in manifest["records"]:
        records.append(prepare(record, destination, args.landmarks, landmark_model, args.max_seconds))
        print(f"Prepared {record['id']}", flush=True)
    write_json(args.output, {**manifest, "records": records})
    load_manifest(args.output)


if __name__ == "__main__":
    main()

