@echo off
setlocal
cd /d "%~dp0..\TEFA_UNet_experiment_code"

if "%BRATS2018_ROOT%"=="" (
  echo Please set BRATS2018_ROOT to the folder containing BraTS 2018 case folders.
  exit /b 1
)

python preprocess_brats.py --input-root "%BRATS2018_ROOT%" --output-root "..\data\processed\2D" --size 160
