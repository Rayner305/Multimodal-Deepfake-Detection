"""Fine-tune the alignment head using fixed, independently extracted features."""

import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import TRAIN_SOURCES, load_features, load_manifest, sha256, write_json
from .model import load_head


def frame_batches(record, tau, batch_size, generator, max_frames=None):
    visual, audio = load_features(record)
    indices = np.arange(len(visual))
    if generator is not None:
        generator.shuffle(indices)
    if max_frames is not None:
        indices = indices[:max_frames]
    offsets = np.arange(-tau, tau + 1)
    for begin in range(0, len(indices), batch_size):
        centers = indices[begin:begin + batch_size]
        neighbors = centers[:, None] + offsets
        valid = (neighbors >= 0) & (neighbors < len(audio))
        windows = audio[np.clip(neighbors, 0, len(audio) - 1)]
        windows[~valid] = 0
        yield torch.from_numpy(visual[centers]), torch.from_numpy(windows), torch.from_numpy(valid)


def epoch_loss(model, records, config, device, generator=None, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    order = np.arange(len(records))
    if generator is not None:
        generator.shuffle(order)
    with torch.set_grad_enabled(optimizer is not None):
        for index in order:
            for visual, audio, valid in frame_batches(
                records[index], config["tau"], config["batch_size"], generator,
                config.get("max_frames_per_clip"),
            ):
                visual, audio, valid = visual.to(device), audio.to(device), valid.to(device)
                visual = visual[:, None, :].expand(-1, audio.shape[1], -1)
                logits = model(visual, audio).squeeze(-1).masked_fill(~valid, -torch.inf)
                targets = torch.full((len(visual),), config["tau"], device=device, dtype=torch.long)
                loss = F.cross_entropy(logits, targets)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                total += loss.item() * len(visual)
                count += len(visual)
    if count == 0:
        raise ValueError("No training frames")
    return total / count


def train(manifest_path, initial, output, config, device):
    manifest = load_manifest(manifest_path)
    train_records = [r for r in manifest["records"] if r["split"] == "train"]
    dev_records = [r for r in manifest["records"] if r["split"] == "dev"]
    if not train_records or not dev_records:
        raise ValueError("Training requires both train and dev clips")
    for record in train_records + dev_records:
        if record["source"] not in TRAIN_SOURCES or record["segments"]:
            raise ValueError("Head training and development use authentic ViSpeR, EPIC or HDTF clips")
        load_features(record)  # Fail before updating weights if any cache is missing or invalid.
    if config["tau"] < 1 or config["batch_size"] < 1 or config["epochs"] < 1 or config["learning_rate"] <= 0:
        raise ValueError("Invalid training configuration")
    torch.manual_seed(config["seed"])
    generator = np.random.default_rng(config["seed"])
    model = load_head(initial, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    stale = 0
    provenance = {
        "kind": manifest["kind"], "manifest_sha256": sha256(manifest_path),
        "initial_checkpoint_sha256": sha256(initial), "config": config,
        "backbone_frozen": True, "feature_mode": "cached", "torch_version": str(torch.__version__),
        "initial_checkpoint": str(Path(initial).resolve()),
    }
    provenance["baseline_dev_loss"] = epoch_loss(model, dev_records, config, device)
    print(f"Original head development loss: {provenance['baseline_dev_loss']:.6f}", flush=True)
    write_json(output / "provenance.json", provenance)
    for epoch in range(1, config["epochs"] + 1):
        train_loss = epoch_loss(model, train_records, config, device, generator, optimizer)
        dev_loss = epoch_loss(model, dev_records, config, device)
        scheduler.step(dev_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss})
        write_json(output / "history.json", history)
        print(f"Epoch {epoch}: train={train_loss:.6f}, dev={dev_loss:.6f}", flush=True)
        if dev_loss < best:
            best, stale = dev_loss, 0
            temporary = output / ".best.pt.tmp"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "dev_loss": best,
                        "provenance": provenance}, temporary)
            os.replace(temporary, output / "best.pt")
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    return output / "best.pt"

