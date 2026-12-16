# Audio Deepfake Detection (XLS-R-1B)

English audio deepfake detection using a fine-tuned **Wav2Vec2 XLS-R-1B** (`Wav2Vec2ForSequenceClassification`) model evaluated on the **XMAD-Bench English** test set ($N = 1,000$ balanced clips: 500 Real, 500 Fake).

## Model Checkpoint
Due to GitHub's 100 MB per-file repository limit (the FP16 `model.safetensors` weights are ~2.03 GB), the trained model weights are hosted on Hugging Face Hub and loaded automatically by the inference and evaluation scripts:
- **Fine-Tuned Model:** [`thegoatcc/xls-r-1b-antideepfake-finetuned`](https://huggingface.co/thegoatcc/xls-r-1b-antideepfake-finetuned)
- **Base Architecture:** `SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake-NDA` (fine-tuned classification head + transformer blocks `44–47` in FP16)
- **Label Mapping:** `0 = REAL`, `1 = FAKE`

## Benchmark Results (XMAD-Bench English, N = 1,000)

| Model | ROC-AUC (95% CI) | EER (%) | AP | Fake F1 | Fake Recall | FPR | Mean Latency (ms) | RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Our Fine-Tuned XLS-R-1B** ($T = 0.4336$) | **0.9991** [0.9983, 0.9997] | **1.70%** | **0.9991** | **0.9443** | **1.0000** | **11.80%** | 74.21 | 0.0141 |
| **Pre-Trained Baseline NDA** ($T = 0.9985$) | 0.7596 [0.7297, 0.7876] | 29.50% | 0.7499 | 0.7214 | 0.8440 | 49.60% | 76.46 | 0.0145 |

## Repository Structure

```text
audio-deepfake-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── detect.py                      # Single-file or batch CLI inference script
│   └── evaluate_xmad_bench.py         # Full XMAD-Bench evaluation & metrics script
├── model_config/
│   ├── config.json                    # Wav2Vec2ForSequenceClassification architecture config
│   ├── frozen_threshold.json          # Development-set frozen threshold metadata
│   ├── model_record.json              # Checkpoint training & dev validation summary
│   └── MODEL_CARD.md                  # Hugging Face Hub model card
└── results/
    ├── experiment_config.json         # Evaluation setup & hyperparameters
    ├── final_comparison_table.csv     # Summary comparison table
    ├── figure_6_1_xmad_comparison_corrected.png
    ├── all_models_roc_comparison.png
    ├── our_finetuned_xlsr_1b/         # Metrics, 1,000 clip predictions & plots
    └── baseline_pretrained_xlsr_1b/   # Baseline metrics, predictions & plots
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Inference on an Audio File
```bash
python src/detect.py path/to/audio.wav
```

Optional flags:
- `--model-id`: Hugging Face repo ID or local checkpoint directory (default: `thegoatcc/xls-r-1b-antideepfake-finetuned`)
- `--threshold`: Decision threshold for `FAKE` classification (default: `0.433614`)

### 3. Reproduce Benchmark Evaluation
```bash
python src/evaluate_xmad_bench.py --data-dir /path/to/xmad_bench --output-dir results/reproduced
```
