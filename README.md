# TEFA-UNet Reproducibility Package

This repository contains the code and result files used for the TEFA-UNet manuscript:

**TEFA-UNet: A Texture-aware and Efficient Fusion-Attention U-shaped Network**

The model named `TEFA-UNet` in the manuscript is implemented as `NestedUnet` in the code. The naming is historical; `--arch NestedUnet` runs the TEFA-UNet architecture with the LGA encoder blocks and MSR decoder refinement blocks.

## Repository Layout

```text
code-safe-main/
  README.md
  requirements.txt
  docs/
    reproducibility_checklist.md
  scripts/
    01_preprocess_brats2018.bat
    02_train_tefa_brats2018.bat
    03_evaluate_tefa_case_level.bat
    04_summarize_existing_results.bat
    05_prepare_nnunet_dataset.bat
  TEFA_UNet_experiment_code/
    train.py
    test1.py
    preprocess_brats.py
    prepare_nnunet_brats.py
    create_nnunet_split.py
    evaluate_nnunet_wttcet.py
    summarize_results.py
    tefaunet.py
    lga_block.py
    msr_block.py
    losses.py
    metrics.py
    dataset.py
    run_config/
  experiment_data_results/
    TEFA_UNet_weighted_case_level/
    nnUNet_2d_50epochs_valbest/
    TEFA_UNet_1p33M_BraTS2018_case_level/
    TransUNet_1p33M_BraTS2018_case_level/
    TEFA_UNet_1p33M_BraTS2021_case_level/
    TransUNet_1p33M_BraTS2021_case_level/
    nnUNet_BraTS2021_2d_50epochs_valbest/
```

## Installation

The experiments were run with Python, PyTorch, CUDA, and the packages listed in `requirements.txt`. A CUDA GPU is required for training and case-level inference.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For nnU-Net experiments, install nnU-Net v2 separately in the same environment:

```bat
pip install nnunetv2
```

Set the nnU-Net folders before running nnU-Net commands:

```bat
set NNUNET_RAW=C:\path\to\nnUNet_raw
set NNUNET_PREPROCESSED=C:\path\to\nnUNet_preprocessed
set NNUNET_RESULTS=C:\path\to\nnUNet_results
```

## Dataset Preparation

The code expects BraTS case folders containing the four modalities and a segmentation file, for example:

```text
BraTS_case/
  *_flair.nii.gz
  *_t1.nii.gz
  *_t1ce.nii.gz
  *_t2.nii.gz
  *_seg.nii.gz
```

BraTS labels are converted to the overlapping evaluation regions:

```text
WT = labels 1, 2, 4
TC = labels 1, 4
ET = label 4
```

To preprocess BraTS 2018 into 2D NumPy slices:

```bat
set BRATS2018_ROOT=C:\path\to\BraTS2018TrainingData
scripts\01_preprocess_brats2018.bat
```

This creates:

```text
data/processed/2D/trainImage/*.npy
data/processed/2D/trainMask/*.npy
```

The training and validation split is performed at subject level with `--split-level case --val-ratio 0.2 --seed 41`, giving 228 training cases and 57 internal validation cases for BraTS 2018.

## Training TEFA-UNet

Run the main BraTS 2018 TEFA-UNet experiment:

```bat
scripts\02_train_tefa_brats2018.bat
```

Equivalent explicit command:

```bat
cd TEFA_UNet_experiment_code
python train.py --name brats18_case_weighted_NestedUnet_woDS --arch NestedUnet --deepsupervision False --dataset BraTS2018 --loss WeightedBCEDiceLoss --epochs 50 --early-stop 15 --batch-size 32 --optimizer AdamW --lr 0.0001 --weight-decay 0.0001 --split-level case --val-ratio 0.2 --seed 41 --num-workers 8 --val-workers 4 --data-root "..\data\processed\2D"
```

Outputs are written to:

```text
TEFA_UNet_experiment_code/models/brats18_case_weighted_NestedUnet_woDS/
  args.txt
  args.pkl
  log.csv
  model.pth
```

## Case-Level Evaluation

After training, compute subject-level WT/TC/ET Dice and HD95:

```bat
scripts\03_evaluate_tefa_case_level.bat
```

Equivalent explicit command:

```bat
cd TEFA_UNet_experiment_code
python test1.py --name brats18_case_weighted_NestedUnet_woDS --mode CaseCalculate --postprocess nested_union --data-root "..\data\processed\2D"
```

This produces:

```text
TEFA_UNet_experiment_code/models/brats18_case_weighted_NestedUnet_woDS/
  case_metrics_nested_union.csv
  case_summary_nested_union.csv
```

`CaseCalculate` reassembles 2D slice predictions into subject-level volumes before computing Dice and HD95. Empty prediction/ground-truth pairs have HD95 0; single-empty pairs are recorded as `NaN` and excluded from HD95 summary statistics.

## Inference Example

To generate segmentation PNG overlays for a trained model:

```bat
cd TEFA_UNet_experiment_code
python test1.py --name brats18_case_weighted_NestedUnet_woDS --mode GetPicture --data-root "..\data\processed\2D"
```

Prediction overlays are written to:

```text
TEFA_UNet_experiment_code/output3/brats18_case_weighted_NestedUnet_woDS/
```

## nnU-Net Baseline

Prepare a BraTS dataset for nnU-Net v2:

```bat
set BRATS2021_ROOT=C:\path\to\BraTS2021TrainingData
set NNUNET_RAW=C:\path\to\nnUNet_raw
set NNUNET_PREPROCESSED=C:\path\to\nnUNet_preprocessed
set NNUNET_RESULTS=C:\path\to\nnUNet_results
scripts\05_prepare_nnunet_dataset.bat
```

Run nnU-Net 2D training and prediction using nnU-Net v2 commands. The manuscript uses a 2D configuration, fold 0, seed 41, and a 50-epoch trainer. The provided result folders include the resulting logs, plans, dataset files, case-level metrics, and case-level summaries.

Evaluate nnU-Net predictions in WT/TC/ET regions:

```bat
cd TEFA_UNet_experiment_code
python evaluate_nnunet_wttcet.py --pred-dir "%NNUNET_RESULTS%\Dataset502_BraTS2021Internal\nnUNetTrainer_50epochs__nnUNetPlans__2d\fold_0\validation" --label-dir "%NNUNET_RAW%\Dataset502_BraTS2021Internal\labelsTr" --output-dir "..\experiment_data_results\nnUNet_BraTS2021_2d_50epochs_valbest" --suffix _valbest
```

## Existing Outputs and Expected Values

The repository includes result CSV files used for the manuscript. To regenerate a manuscript-ready summary from these files:

```bat
scripts\04_summarize_existing_results.bat
```

Expected output file:

```text
experiment_data_results/manuscript_metric_summary.csv
```

Key expected values:

| Experiment | WT Dice | TC Dice | ET Dice | WT HD95 | TC HD95 | ET HD95 |
|---|---:|---:|---:|---:|---:|---:|
| TEFA-UNet full, BraTS2018 | 0.8967 | 0.8087 | 0.6974 | 4.9538 | 6.8666 | 5.9717 |
| 2D nnU-Net, BraTS2018 | 0.8909 | 0.7869 | 0.6984 | 4.7289 | 7.1205 | 4.8872 |
| TEFA-UNet compact, BraTS2018 | 0.8802 | 0.7914 | 0.6611 | 7.8906 | 8.9137 | 7.9943 |
| TransUNet compact, BraTS2018 | 0.8889 | 0.7948 | 0.6505 | 6.4255 | 7.1841 | 5.9333 |
| TEFA-UNet compact, BraTS2021 | 0.9149 | 0.8852 | 0.8311 | 3.3494 | 3.2685 | 2.5960 |
| TransUNet compact, BraTS2021 | 0.9196 | 0.8871 | 0.8366 | 3.4348 | 3.2170 | 2.6324 |
| 2D nnU-Net, BraTS2021 | 0.9268 | 0.8934 | 0.8464 | 4.4143 | 3.8110 | 2.8289 |

## Reproducing Manuscript Tables and Figures

| Manuscript item | How to reproduce |
|---|---|
| Table 1, software/hardware environment | Record Python, PyTorch, CUDA, GPU, CPU, RAM, and OS from the run environment. |
| Table 2, TEFA-UNet vs. 2D nnU-Net on BraTS 2018 | Use `experiment_data_results/TEFA_UNet_weighted_case_level/case_summary.csv` and `experiment_data_results/nnUNet_2d_50epochs_valbest/nnunet_case_summary_wttcet_valbest.csv`. |
| Tables 3 and 5, paired statistical tests | Use the corresponding `case_metrics.csv` files and run paired statistics outside this repository or with a notebook/script using SciPy. |
| Table 4, parameter-matched comparison | Use `TEFA_UNet_1p33M_*`, `TransUNet_1p33M_*`, and `nnUNet_*` result folders under `experiment_data_results/`. |
| Table 6, case-level validation analysis | Use `experiment_data_results/TEFA_UNet_weighted_case_level/case_summary.csv`. |
| Table 7, computational complexity | Use the architecture in `tefaunet.py`; parameters are printed by `train.py` at model creation. FLOPs, memory, and latency should be measured on the hardware reported in the manuscript. |
| Tables 8 and 9, ablations | Use the ablation result CSVs if included with the supplementary material; follow the same `train.py`/`test1.py` workflow with the ablated architectures. |
| Table 10, 2D CNN baseline comparison | Use the 2D baseline result files from the supplementary material and the same WT/TC/ET Dice/HD95 metric definitions. |
| Figures 5-7, qualitative segmentation overlays | Run `test1.py --mode GetPicture` and assemble representative cases from `output3/<model_name>/`. |
| Figure 8, Grad-CAM | Generate Grad-CAM maps from the trained checkpoint for the selected qualitative case. |

## Notes on Reproducibility

- The fixed random seed is `41`.
- The main internal validation split is subject-level, not slice-level.
- WT, TC, and ET are overlapping BraTS regions, not mutually exclusive classes.
- `--postprocess nested_union` enforces `ET <= TC <= WT` for sigmoid multi-head predictions before case-level metric calculation.
- The public BraTS validation/test labels are not distributed; therefore, the reported values are internal validation metrics, not official BraTS challenge rankings.
