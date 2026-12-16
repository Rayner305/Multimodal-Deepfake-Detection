"""Use the authors' original FusionModel and checkpoint parameter names."""

import argparse
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/AVH-Align"
DEFAULT_CHECKPOINT = UPSTREAM / "checkpoints/AVH-Align_AV1M.pt"


def load_head(checkpoint, device):
    spec = importlib.util.spec_from_file_location("avhalign_official_model", (UPSTREAM if (UPSTREAM / "model.py").exists() else ROOT / "model") / "model.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError("Run scripts/setup.ps1 to download the official AVH-Align repository")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.FusionModel().to(device)
    # The authors' checkpoint contains argparse.Namespace training arguments.
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model

