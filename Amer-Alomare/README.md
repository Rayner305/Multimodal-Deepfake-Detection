# AVH-Align | Audio–visual consistency

This component checks whether speech matches the visible mouth movements in a video. It produces a mismatch score and candidate time intervals for review. A high score can also reflect dubbing or an ordinary timing delay. The scores are uncalibrated.

**Pilot finding.** Fine-tuning improved temporal average precision at 0.50 IoU by 1.049 percentage points. Precise localisation remained weak, and clip-level ranking declined on videos with enough visible face frames. The evidence supports a working experimental pipeline. It does not establish reliable deepfake detection.

[One-page report](docs/AVH-Align_Results.docx) · [Full comparison](results/lavdf-full/comparison.json) · [Per-video scores](results/lavdf-full/clip-scores.csv) · [Setup and sources](docs/REPRODUCE.md)

## Results on the official LAV-DF test split

| Metric | Released AVH-Align | Fine-tuned head |
| --- | ---: | ---: |
| Temporal AP at IoU > 0.50 | 1.74244% | 2.79141% |
| Temporal AP at IoU > 0.75 | 0.24252% | 0.48716% |
| Temporal AP at IoU > 0.95 | 0.001123% | 0.002209% |
| Clip ROC-AUC, assessed videos only | 0.8766 | 0.8571 |

Temporal AP measures how well the ranked intervals overlap annotated edits. Both models used identical features across the same test split of **26,100 videos with 21,860 edited intervals**. The pipeline scored 18,305 videos. The 7,795 videos below 80% face coverage contributed empty proposal lists to temporal evaluation. Blank CSV scores denote those cases.

Clip ROC-AUC asks whether a video containing at least one edit ranks above an authentic one. It ignores the timing of the edit and excludes videos without scores. It is a supplementary measure and cannot describe performance across all videos.

## Training and evaluation

- **EPIC v2.0** supplied three authentic training excerpts and three separate development speakers, with English, Italian and Spanish in each split. The frozen AV-HuBERT Large encoder supplied paired features. Only the AVH-Align fusion head was trained, using shifted audio features as negatives.
- **Checkpoint selection** used development loss. The released head scored 3.2244 and epoch 2 reached 2.6505. The same three development clips set each head's thresholds, so the pilot provides limited calibration evidence.
- **Localisation** used a three-frame moving average, four development quantiles (90%, 95%, 97.5%, 99%) and up to 100 unique intervals per video. LAV-DF supplied the external test only.

## Offline check

From this folder with Python, PyTorch 2.7.1 and NumPy installed, run the following command. It checks the checkpoint, runs a synthetic CPU inference and validates the saved report hashes and prediction coverage.

~~~shell
python scripts/check_release.py
~~~

To independently recompute both models' temporal AP and average recall from saved proposals, supply the official LAV-DF metadata. No video decoding or GPU is required.

~~~shell
python scripts/check_release.py --metadata data/lav-df/metadata.min.json
~~~

## Use the trained model

The portable [model](model/) accepts aligned visual and audio embeddings, each shaped `[T, 1024]` at 25 frames per second. Pass the source duration in seconds.

~~~python
import numpy as np
from model.model import load_model, predict

head, policy = load_model(device="cpu")
with np.load("features.npz") as features:
    visual, audio = features["visual"], features["audio"]
    result = predict(head, policy, visual, audio, duration_seconds=len(visual) / 25)
print(result["clip_score"], result["segments"])
~~~

For raw video, follow the [reproduction guide](docs/REPRODUCE.md). The datasets, frozen backbone, released baseline checkpoint, preprocessing assets and third-party repositories are separate downloads. Review the upstream terms before reuse or redistribution.

## Files and provenance

| Location | Contents |
| --- | --- |
| [avsync](avsync/), [scripts](scripts/), [configs](configs/) | Data validation, preprocessing, feature extraction, training, calibration, inference, evaluation and tests |
| [model](model/) | Portable best.pt, matching policy.json and standalone loader |
| [EPIC](results/epic/) | Clip identifiers, training history, provenance, original and adapted development outputs, and a 27-case timing diagnostic recorded before external evaluation |
| [Small batch](results/lavdf-local-check/) | Initial eight-video pipeline check |
| [Full evaluation](results/lavdf-full/) | Both reports, configuration, comparison, clip scores and compressed proposals |

Each line of `proposals.jsonl.gz` contains an array of video ID, original intervals and fine-tuned intervals. Times are in seconds. The reports store AP as fractions and the comparison converts them to percentages.

The portable checkpoint removes machine-specific training paths. Its file hash and matching policy hash reference differ from the historical reports. The learned tensors and threshold values are unchanged. Use the policy inside `model/` with the portable checkpoint. Historical policies remain in the results for traceability.

## Credits

The fusion head derives from [AVH-Align](https://github.com/bit-ml/AVH-Align) (CC BY-NC-SA 4.0). The temporal evaluator adapts [LAV-DF](https://github.com/ControlNet/LAV-DF) for short and empty predictions ([license](docs/LAV-DF-LICENSE), [dataset terms](docs/LAV-DF-TERMS_AND_CONDITIONS.md)). See [pinned sources and attribution](docs/REPRODUCE.md#official-sources-and-attribution) for AV-HuBERT, EPIC and related dependencies.
