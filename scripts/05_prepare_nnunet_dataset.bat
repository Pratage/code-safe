@echo off
setlocal
cd /d "%~dp0..\TEFA_UNet_experiment_code"

if "%BRATS2021_ROOT%"=="" (
  echo Please set BRATS2021_ROOT to the folder containing BraTS 2021 case folders.
  exit /b 1
)
if "%NNUNET_RAW%"=="" (
  echo Please set NNUNET_RAW to the nnU-Net raw data folder.
  exit /b 1
)

python prepare_nnunet_brats.py --input-root "%BRATS2021_ROOT%" --output-root "%NNUNET_RAW%" --dataset-id 502 --dataset-name BraTS2021Internal
python create_nnunet_split.py --labels-dir "%NNUNET_RAW%\Dataset502_BraTS2021Internal\labelsTr" --output "%NNUNET_PREPROCESSED%\Dataset502_BraTS2021Internal\splits_final.json" --val-ratio 0.2 --seed 41
