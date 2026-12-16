"""Download the published backbone and the selected preprocessing assets."""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avsync.data import sha256, write_json

ASSETS = {
    "backbone": ("self_large_vox_433h.pt", "https://dl.fbaipublicfiles.com/avhubert/model/lrs3_vox/vsr/self_large_vox_433h.pt"),
    "mean-face": ("20words_mean_face.npy", "https://raw.githubusercontent.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks/master/preprocessing/20words_mean_face.npy"),
    "opencv-lbf": ("lbfmodel.yaml", "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml"),
    "dlib": ("shape_predictor_68_face_landmarks.dat.bz2", "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", nargs="+", choices=ASSETS, default=["backbone", "mean-face", "opencv-lbf"])
    args = parser.parse_args()
    destination = Path("data/assets")
    destination.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for key in args.assets:
        filename, url = ASSETS[key]
        target = destination / filename
        if not target.exists():
            temporary = target.with_suffix(target.suffix + f".{os.getpid()}.download")
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
                expected = response.headers.get("Content-Length")
                size = 0
                print(f"Downloading {filename} ({expected} bytes)", flush=True)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    size += len(chunk)
                if expected is not None and size != int(expected):
                    raise ValueError(f"Incomplete download for {filename}")
            temporary.replace(target)
        provenance[key] = {"url": url, "bytes": target.stat().st_size, "sha256": sha256(target)}
        if key == "dlib":
            import bz2
            expanded = target.with_suffix("")
            if not expanded.exists():
                expanded.write_bytes(bz2.decompress(target.read_bytes()))
    write_json(destination / "asset-provenance.json", provenance)


if __name__ == "__main__":
    main()

