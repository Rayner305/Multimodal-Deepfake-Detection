"""AVH-Align head for paired AV-HuBERT Large features. Requires PyTorch 2.7 and NumPy.

FusionModel source: https://github.com/bit-ml/AVH-Align/blob/main/model.py
Run python model.py to check the weights. For inference, use
    model, policy = load_model()
    result = predict(model, policy, visual, audio, duration_seconds)
Both arrays must have shape [T, 1024], paired on a 25 fps timeline.
The clip score is an uncalibrated mismatch score, not a probability.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn

class FusionModel(nn.Module):
    def __init__(self, visual_dim=1024, audio_dim=1024, hidden_dim=1024):
        super(FusionModel, self).__init__()
        
        self.visual_proj = nn.Linear(visual_dim, hidden_dim // 2)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim // 2)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, visual_features, audio_features):
        # Project visual and audio features separately and concatenate
        visual_proj = self.visual_proj(visual_features)
        audio_proj = self.audio_proj(audio_features)
        fused_features = torch.cat((visual_proj, audio_proj), dim=-1)
        
        output = self.mlp(fused_features)
            
        return output


def aggregate_clip_score(scores):
    maximum = float(scores.max())
    return maximum + float(np.log(np.exp(scores - maximum).sum()))


def smooth_scores(scores, width):
    if width < 1 or width % 2 != 1:
        raise ValueError("Smoothing width must be a positive odd number of frames")
    pad = width // 2
    return np.convolve(np.pad(scores, pad, mode="edge"), np.ones(width) / width, mode="valid")


def intervals(scores, threshold, duration, fps=25, min_frames=1):
    active = scores >= threshold
    changes = np.diff(np.r_[False, active, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return [
        {"start": float(start / fps), "end": float(min(end / fps, duration)),
         "score": float(scores[start:end].mean())}
        for start, end in zip(starts, ends)
        if end - start >= min_frames and start / fps < duration
    ]


def propose(scores, policy, duration):
    scores = smooth_scores(scores, policy["smooth_frames"])
    proposals = []
    for threshold in policy["thresholds"]:
        proposals.extend(intervals(scores, threshold, duration))
    proposals.sort(key=lambda p: p["score"], reverse=True)
    result = []
    for proposal in proposals:
        if any(proposal["start"] == other["start"] and proposal["end"] == other["end"] for other in result):
            continue
        result.append(proposal)
        if len(result) == policy["max_proposals"]:
            break
    return result



def load_model(device="cpu"):
    folder = Path(__file__).resolve().parent
    path = folder / "best.pt"
    policy = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != policy["checkpoint_sha256"]:
        raise ValueError("Checkpoint and thresholds do not match")
    model = FusionModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).eval(), policy


@torch.inference_mode()
def predict(model, policy, visual, audio, duration_seconds):
    device = next(model.parameters()).device
    v, a = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (visual, audio)]
    if v.ndim != 2 or v.shape != a.shape or v.shape[1] != 1024 or not len(v):
        raise ValueError("Expected paired, non-empty [T, 1024] features")
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Provide a positive duration in seconds")
    for x in (v, a):
        if not torch.isfinite(x).all() or (x.norm(dim=1) <= 1e-12).any():
            raise ValueError("Feature rows must be finite and nonzero")
    v, a = [torch.nn.functional.normalize(x, dim=1) for x in (v, a)]
    scores = (-model(v, a)).flatten().double().cpu().numpy()
    return {"clip_score": aggregate_clip_score(scores), "frame_scores": scores.tolist(),
            "segments": propose(scores, policy, float(duration_seconds))}


if __name__ == "__main__":
    model, policy = load_model()
    print("AVH-Align checkpoint and timing thresholds loaded successfully.")
