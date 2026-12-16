import argparse
import json
import shutil

import torch

from .data import import_lavdf, load_features, load_manifest, read_json
from .evaluation import compare, evaluate
from .inference import calibrate, predict
from .model import DEFAULT_CHECKPOINT, ROOT
from .training import train


def main():
    parser = argparse.ArgumentParser(description="AVH-Align head training and external LAV-DF evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    validate = commands.add_parser("validate")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--features", action="store_true")
    importer = commands.add_parser("import-lavdf")
    for option in ("metadata", "media-root", "features-root", "output"):
        importer.add_argument(f"--{option}", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", default="configs/train.json")
    training.add_argument("--output", required=True)
    training.add_argument("--manifest", required=True)
    training.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    calibration = commands.add_parser("calibrate")
    prediction = commands.add_parser("predict")
    for command in (calibration, prediction):
        command.add_argument("--manifest", required=True)
        command.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
        command.add_argument("--output", required=True)
    calibration.add_argument("--smooth-frames", type=int, default=3)
    prediction.add_argument("--policy", required=True)
    prediction.add_argument("--split", choices=["test", "dev"], default="test")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--predictions", required=True)
    evaluation.add_argument("--output", required=True)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--original", required=True)
    comparison.add_argument("--finetuned", required=True)
    comparison.add_argument("--output", required=True)
    for command in (training, calibration, prediction):
        command.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.command == "doctor":
        binaries = list((ROOT / ".venv-extract/Lib/site-packages/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"))
        ffmpeg = str(binaries[0]) if binaries else shutil.which("ffmpeg")
        result = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                  "ffmpeg": ffmpeg, "checkpoint_exists": DEFAULT_CHECKPOINT.exists()}
        if torch.cuda.is_available():
            probe = torch.ones((16, 16), device="cuda")
            result.update({"gpu": torch.cuda.get_device_name(0), "cuda_matmul": float((probe @ probe).mean())})
        print(json.dumps(result, indent=2))
    elif args.command == "validate":
        manifest = load_manifest(args.manifest)
        if args.features:
            for record in manifest["records"]:
                load_features(record)
        print(f"Validated {len(manifest['records'])} records ({manifest['kind']})")
    elif args.command == "import-lavdf":
        import_lavdf(args.metadata, args.media_root, args.features_root, args.output)
    elif args.command == "train":
        train(args.manifest, args.checkpoint, args.output, read_json(args.config), args.device)
    elif args.command == "calibrate":
        calibrate(args.manifest, args.checkpoint, args.output, args.device, args.smooth_frames)
    elif args.command == "predict":
        predict(args.manifest, args.checkpoint, read_json(args.policy), args.output, args.device, args.split)
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.manifest, args.predictions, args.output), indent=2))
    elif args.command == "compare":
        print(json.dumps(compare(args.original, args.finetuned, args.output), indent=2))


if __name__ == "__main__":
    main()

