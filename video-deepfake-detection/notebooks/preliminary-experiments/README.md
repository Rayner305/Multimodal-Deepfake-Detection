# Video deepfake detection notebooks

The files below were checked against their saved outputs and the experiment audit. This is an inventory of the available exports, not a new training run. Weak or negative results are retained if the experiment actually completed.

| Notebook | Verified scope |
| --- | --- |
| [02](02_Face_Deepfake_Optical_Flow%20%282%29.ipynb) | Full run; 700 FF++ c23 and 518 Celeb-DF v2 videos. Keep this export instead of the earlier smoke export `(1)`. |
| [04](04_Face_Deepfake_Spatial_Frequency%20%281%29.ipynb) | Full DCT ablation (700 internal / 518 external). |
| [06](06_Face_Deepfake_Final_Comparison%20%281%29.ipynb) | Full saved-prediction comparison across 01, 05 and 07 (700 / 518). The strongest tested architecture by external AUROC was 05; the same-session GPU speed comparison remains incomplete. |
| [08](08_Face_Deepfake_R3D18_Feature_Combinations%20%281%29.ipynb) | Full feature-combination ablations. Compare paired cohorts separately from operational scoring with fallbacks. |
| [09](09_Face_Deepfake_R3D18_Score_Only_Calibration%20%281%29.ipynb) | Full calibration study; AUROC was unchanged. Calibration is not a ranking gain. |
| [10](10_Face_Deepfake_R3D18_SRM_Filters%20%281%29.ipynb) | Full SRM ablation. External AUROC decreased by 0.84 percentage points versus the paired score-only control. |
| [11](11_Face_Deepfake_R3D18_Spatial_FFT%20%281%29.ipynb) | Full FFT ablation. The separate direct FFT-versus-SRM comparison was blocked and has no verified result. |
| [12A](12A_Face_Deepfake_R3D18_32_vs_64_Pilot%20%281%29.ipynb) | Pilot only: 100 external videos, AUROC 0.6936 vs. 0.7028. The interval for the difference includes zero. |
| [13](13_FTCN_Official_Checkpoint_Smoke_Test%20%283%29.ipynb) | Official-checkpoint pilot only: 49 of 50 external videos scored, AUROC 0.8467 on those 49. Not comparable to the 518-video results and not the locally trained FTCN experiment (07). |

## Full-test architecture results

Video-level AUROC from [Notebook 06](06_Face_Deepfake_Final_Comparison%20%281%29.ipynb) on the same 700 FF++ c23 internal videos and 518 Celeb-DF v2 external videos.

| Experiment | FF++ c23 internal | Celeb-DF v2 external |
| --- | ---: | ---: |
| 01: Xception + Temporal Transformer | 0.7374 | 0.6413 |
| 05: R3D-18 + Temporal Transformer | 0.7974 | 0.7090 |
| 07: Locally trained FTCN + Temporal Transformer | 0.5255 | 0.5033 |

## Original full-run exports still missing

- **01:** The available `(1)` export scored only 20 internal and 8 external videos. The full-run export recorded in the audit is `01_Face_Deepfake_Baseline (2).ipynb`.
- **03:** The available Temporal Lighting `(1)` export shows the same smoke cohort. The full-run metrics exist separately: paired AUROC 0.7462 on 699 internal videos and 0.6066 on 502 external videos. The original full-run notebook was not recovered.
- **05 and 07:** The full results are in Notebook 06, but the original training exports were not recovered. The audit identifies `05_Face_Deepfake_3DCNN_Temporal_Transformer (2).ipynb` and `07_Face_Deepfake_FTCN_Temporal_Transformer (1).ipynb` as the relevant copies.
- **12:** The full-scale 32-vs-64 comparison did not produce matched results because the 64-frame arm could not score the videos. Use 12A for the pilot only.
