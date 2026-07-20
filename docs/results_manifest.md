# Results Manifest

This manifest documents the included output folders and their role in the manuscript.

| Folder | Dataset | Model/protocol | Main files | Manuscript use |
|---|---|---|---|---|
| `TEFA_UNet_weighted_case_level` | BraTS 2018 | Full TEFA-UNet, weighted BCE-Dice, subject-level split | `args.txt`, `log.csv`, `case_metrics.csv`, `case_summary.csv` | Main TEFA-UNet case-level result |
| `nnUNet_2d_50epochs_valbest` | BraTS 2018 | 2D nnU-Net, 50 epochs | `training_log_*.txt`, `splits_final.json`, `nnunet_case_metrics_wttcet_valbest.csv`, `nnunet_case_summary_wttcet_valbest.csv` | Direct 2D nnU-Net comparison |
| `TEFA_UNet_1p33M_BraTS2018_case_level` | BraTS 2018 | Compact TEFA-UNet, approximately 1.33M parameters | `args.txt`, `log.csv`, `case_metrics.csv`, `case_summary.csv` | Parameter-matched comparison |
| `TransUNet_1p33M_BraTS2018_case_level` | BraTS 2018 | Compact TransUNet, approximately 1.33M parameters | `args.txt`, `log.csv`, `case_metrics.csv`, `case_summary.csv`, `model.pth` | Parameter-matched comparison |
| `TEFA_UNet_1p33M_BraTS2021_case_level` | BraTS 2021 | Compact TEFA-UNet, approximately 1.33M parameters | `args.txt`, `log.csv`, `case_metrics.csv`, `case_summary.csv` | Cross-dataset parameter-matched comparison |
| `TransUNet_1p33M_BraTS2021_case_level` | BraTS 2021 | Compact TransUNet, approximately 1.33M parameters | `args.txt`, `log.csv`, `case_metrics.csv`, `case_summary.csv` | Cross-dataset parameter-matched comparison |
| `nnUNet_BraTS2021_2d_50epochs_valbest` | BraTS 2021 | 2D nnU-Net, 50 epochs | `dataset.json`, `nnUNetPlans.json`, `splits_final.json`, `training_log_*.txt`, `nnunet_case_metrics_wttcet_valbest.csv`, `nnunet_case_summary_wttcet_valbest.csv` | BraTS 2021 nnU-Net reference |

## Metric Columns

`case_metrics.csv` and `nnunet_case_metrics_wttcet_valbest.csv` contain one row per validation subject:

```text
case,WT_Dice,TC_Dice,ET_Dice,WT_HD95,TC_HD95,ET_HD95
```

`case_summary.csv` and `nnunet_case_summary_wttcet_valbest.csv` contain summary statistics:

```text
region,metric,mean,sd,ci_low,ci_high,n
```

HD95 values are reported in pixels. Non-finite HD95 values caused by one-empty segmentation pairs are excluded from the summary count `n`.
