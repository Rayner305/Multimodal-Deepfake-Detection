# Reproducing the experiment

Run from the AVH-Align folder in PowerShell. Setup and download scripts use the Internet and several GB of disk space. The offline checks in the README skip all downloads.

## Setup for Windows

From the project directory in PowerShell:

```powershell
./scripts/setup.ps1
./scripts/setup_extraction.ps1
.venv/Scripts/python.exe scripts/download_assets.py
.venv/Scripts/python.exe -m avsync doctor
.venv/Scripts/python.exe scripts/smoke_test.py --device cuda
```

The head environment uses Python 3.11 and PyTorch 2.7.1 with CUDA 12.8, tested
on an RTX 5060 Ti. The separate extraction environment uses a project-local
Python 3.10.11 and CPU PyTorch 2.2.2 for the legacy fairseq source. The pilot extracts features on CPU. The external evaluation uses CUDA. Head training uses CUDA.
The published backbone checkpoint download is about 5.7 GB. `third_party/`,
virtual environments, datasets and generated runs are excluded from Git.

## Small EPIC pilot

```powershell
.venv/Scripts/python.exe scripts/download_epic_pilot.py
.venv-extract/Scripts/python.exe scripts/prepare_media.py --epic-catalog data/epic-pilot/downloads.json --output data/epic-pilot/manifest.json --destination data/epic-pilot/prepared --features-root data/epic-pilot/features --landmarks opencv-lbf --max-seconds 8
.venv-extract/Scripts/python.exe scripts/extract_features.py --manifest data/epic-pilot/manifest.json
.venv/Scripts/python.exe -m avsync validate --manifest data/epic-pilot/manifest.json --features
.venv/Scripts/python.exe -m avsync train --manifest data/epic-pilot/manifest.json --output runs/epic-pilot --config configs/train.json --device cuda
```

The downloader uses ZIP range requests to fetch six original-speaker recordings
from EPIC v2.0, two per language (English, Italian, Spanish). Speaker IDs from
EPIC metadata keep the training and development speakers separate. The downloader
screens candidate windows from speeches lasting at least 60 seconds and selects
an eight-second excerpt with at least 90% sampled face-detection coverage.
Rejected candidates are recorded in the download catalog. This is a small pipeline
trial. Review the visible speaker and speech in these clips before using them
for research conclusions.

The portable pilot follows the largest detected face, uses OpenCV LBF landmarks
and the original AV-HuBERT mouth
alignment function. The published AVH-Align preprocessing uses dlib landmarks.
`prepare_media.py --landmarks dlib` supports that route when dlib and its
predictor are installed. Use one chosen preprocessing procedure for both models
and disclose the detector in experiments. Failed face detection raises an error
and preserves coverage information through the failure, rather than substituting
whole frames.

## Training manifests

Start from `configs/manifest.example.json`. Paths are relative to the manifest,
or absolute. Use a stable speaker ID as `group_id`, shared across datasets when
the speaker is known. If a speaker ID is unavailable, use the original source
recording and document the weaker separation. Put all derived clips in the
same split. Training and development accept authentic ViSpeR (ar/fr/es), EPIC
(en/it/es) and HDTF (en) records. The code checks duplicate IDs, group separation,
feature shape, finite values and timeline duration.

Feature files use the authors' `.npz` keys `visual` and `audio`, both float32
arrays of shape `[T, 1024]`, at 25 frames per second. Both streams are normalized
together before mouth cropping. Cached features keep AV-HuBERT frozen. Training
contrasts each aligned frame with audio features at offsets from -15 to +15
frames. Out-of-range offsets are masked. There is no circular wrapping or
waveform padding passed off as a shifted speech example. The default configuration
samples up to 256 frames per clip each epoch, uses Adam at 1e-5, and selects the
checkpoint by development loss. Logs and hashes are saved beside `best.pt`.


## Calibrate a new pilot and test timing sensitivity

~~~powershell
.venv/Scripts/python.exe -m avsync calibrate --manifest data/epic-pilot/manifest.json --output runs/epic-pilot/original-policy.json --device cuda
.venv/Scripts/python.exe -m avsync calibrate --manifest data/epic-pilot/manifest.json --checkpoint runs/epic-pilot/best.pt --output runs/epic-pilot/policy.json --device cuda
.venv/Scripts/python.exe -m avsync predict --manifest data/epic-pilot/manifest.json --checkpoint runs/epic-pilot/best.pt --policy runs/epic-pilot/policy.json --split dev --output runs/epic-pilot/predictions.json --device cuda
~~~

## Controlled audio-shift check

Run this diagnostic after training. It uses the three existing development
speakers, including the development data used for checkpoint selection and
threshold calibration. It checks timing sensitivity. The separate LAV-DF results are in results/lavdf-full.

```powershell
.venv-extract/Scripts/python.exe scripts/prepare_shift_check.py --manifest data/epic-pilot/manifest.json --output data/shift-check
.venv/Scripts/python.exe scripts/evaluate_shift_check.py --cases data/shift-check/cases.json --finetuned runs/epic-pilot/best.pt --original-policy runs/epic-pilot/original-policy.json --finetuned-policy runs/epic-pilot/policy.json --output runs/epic-pilot/shift-check.json --device cuda
```

Preparation creates 27 cases, with an aligned reference and global audio shifts
of -600, -400, -200, +200, +400 and +600 ms for each clip. All conditions use
the same interior video window. Audio is cropped from valid source context.
Positive shifts delay the audio relative to the mouth. Additional local cases
shift audio by -400 or +400 ms in the interval from 2 to 4 seconds. These local
cases introduce waveform splices at the boundaries. The frozen backbone
re-extracts audio features from the actual edited waveforms.

Preparation runs once for a given output directory. Subsequent evaluations can
reuse its completed `cases.json`. Choose another directory to prepare a new
diagnostic. Replace the checkpoint and policy paths when checking another run.

## GPU evaluation of the bundled pilot

Complete setup above including extraction dependencies. The EPIC training steps
are optional when using the bundled model. The following environment recipe
uses Python 3.10 and CUDA PyTorch for both feature extraction and scoring.
This is a portable recreation of the local environment. It installs packages.
Obtain the LAV-DF archive separately under its access terms. Replace the archive
path below. Run the small batch first and review its comparison before the full run.

~~~powershell
third_party/python310/tools/python.exe -m venv .venv-lavdf
$gpu = ".venv-lavdf/Scripts/python.exe"
& $gpu -m pip install pip==24.0
& $gpu -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $gpu -m pip install -r requirements-extract.txt
& $gpu scripts/stage_lavdf.py --archive "path/to/LAV-DF.tar"
New-Item -ItemType Directory -Force runs/epic-pilot
Copy-Item results/epic/original-policy.json runs/epic-pilot/original-policy.json
& $gpu scripts/run_lavdf_gpu.py --training-run model --output runs/lavdf-small --small-batch --workers 4
~~~

For the full test or a restart of that same run, use the same environment and command.

~~~powershell
& $gpu scripts/resume_lavdf_offline.py --workers 4
~~~

The resume wrapper points to the bundled model. Keep its runs/lavdf-full
directory separate from other experiments. The scoring CLI can load the
packaged FusionModel when the source checkout is absent. The original
checkpoint and video pipeline still need upstream assets.

## Official sources and attribution

- [AVH-Align](https://github.com/bit-ml/AVH-Align), pinned at
  `55401ded7d94a6ad59106c401696d89ce8d16faf`. Its original `FusionModel` is imported
  directly. Code license is CC BY-NC-SA 4.0.
- [AV-HuBERT](https://github.com/facebookresearch/av_hubert), pinned at
  `258fb50e155134eec2c4b49c2ae8de267075fd18`, with its pinned fairseq submodule.
  See each repository's license for research-use conditions.
- [LAV-DF](https://github.com/ControlNet/LAV-DF), pinned at
  `f385299f52c988d064f70ce6969adf755c7719f2`. Temporal metrics are adapted from
  its evaluator, with support for empty and short proposal lists. License is
  CC BY-NC 4.0. [Dataset access](https://huggingface.co/datasets/ControlNet/LAV-DF).
- [EPIC v2.0](https://zenodo.org/records/13856205), metadata and original-speaker
  recordings. License is CC BY-NC 4.0.
- [ViSpeR](https://huggingface.co/datasets/tiiuae/visper) provides source lists.
- [HDTF](https://huggingface.co/datasets/global-optima-research/HDTF/tree/main).
- [OpenCV LBF landmark model](https://github.com/kurnianggoro/GSOC2017/tree/master/data),
  used for the portable pilot.

