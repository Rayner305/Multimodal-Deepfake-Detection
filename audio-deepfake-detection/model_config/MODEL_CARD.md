---
library_name: transformers
pipeline_tag: audio-classification
base_model: SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake-NDA
tags:
  - audio-deepfake-detection
  - anti-spoofing
  - wav2vec2
  - xls-r-1b
---

# XLS-R-1B AntiDeepfake-NDA (Fine-Tuned)

Fine-tuned checkpoint of `SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake-NDA` for English audio deepfake detection.

## Training & Inference Setup
- **Architecture:** XLS-R-1B (`Wav2Vec2ForSequenceClassification`), fine-tuned classification head + encoder blocks `44–47` in FP16
- **Audio Format:** 16 kHz mono WAV, scored across 4-second windows with a 2-second stride (mean-pooled fake probability)
- **Labels:** `0 = REAL`, `1 = FAKE`

## Validation Metrics
- **Best Dev-Checkpoint ROC-AUC:** `0.9309`
- **Best Dev-Checkpoint EER:** `16.25%`
- **Frozen Decision Threshold:** `0.9239`

## Quick Inference Example
```python
import torch
import soundfile as sf
from transformers import AutoModelForAudioClassification

model = AutoModelForAudioClassification.from_pretrained("thegoatcc/xls-r-1b-antideepfake-finetuned")
model.eval()

wav, _ = sf.read("sample_16khz_mono.wav", dtype="float32")
wav = (wav - wav.mean()) / (wav.std() + 1e-7)
inputs = torch.tensor(wav[:64000], dtype=torch.float32).unsqueeze(0)

with torch.no_grad():
    fake_prob = torch.softmax(model(inputs).logits, dim=-1)[0, 1].item()
print(f"Fake probability: {fake_prob:.4f}")
```
