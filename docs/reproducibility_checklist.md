# Reproducibility Checklist

This file maps the reviewer's reproducibility requirements to repository files.

| Reviewer requirement | Repository coverage |
|---|---|
| Detailed installation instructions | `README.md`, section "Installation" |
| Environment setup procedures | `README.md`, `requirements.txt`, nnU-Net environment variables |
| Dependency specifications | `requirements.txt` |
| Dataset preparation instructions | `README.md`, section "Dataset Preparation" |
| Data preprocessing scripts | `TEFA_UNet_experiment_code/preprocess_brats.py`, `scripts/01_preprocess_brats2018.bat` |
| Training commands | `README.md`, `scripts/02_train_tefa_brats2018.bat`, `TEFA_UNet_experiment_code/run_config/` |
| Evaluation commands | `README.md`, `scripts/03_evaluate_tefa_case_level.bat`, `TEFA_UNet_experiment_code/test1.py` |
| Inference examples | `README.md`, section "Inference Example" |
| Expected outputs | `README.md`, section "Existing Outputs and Expected Values"; `experiment_data_results/` |
| Instructions for reproducing every table and figure | `README.md`, section "Reproducing Manuscript Tables and Figures" |

## Included Result Files

The repository includes the following result folders:

- `experiment_data_results/TEFA_UNet_weighted_case_level`
- `experiment_data_results/nnUNet_2d_50epochs_valbest`
- `experiment_data_results/TEFA_UNet_1p33M_BraTS2018_case_level`
- `experiment_data_results/TransUNet_1p33M_BraTS2018_case_level`
- `experiment_data_results/TEFA_UNet_1p33M_BraTS2021_case_level`
- `experiment_data_results/TransUNet_1p33M_BraTS2021_case_level`
- `experiment_data_results/nnUNet_BraTS2021_2d_50epochs_valbest`

Each model result folder contains one or more of:

- `args.txt` or nnU-Net configuration files
- training logs
- `case_metrics.csv` or `nnunet_case_metrics_wttcet_valbest.csv`
- `case_summary.csv` or `nnunet_case_summary_wttcet_valbest.csv`

Run this command to regenerate the summary table from included CSV files:

```bat
scripts\04_summarize_existing_results.bat
```
