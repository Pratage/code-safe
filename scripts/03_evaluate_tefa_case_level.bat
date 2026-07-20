@echo off
setlocal
cd /d "%~dp0..\TEFA_UNet_experiment_code"

python test1.py ^
  --name brats18_case_weighted_NestedUnet_woDS ^
  --mode CaseCalculate ^
  --postprocess nested_union ^
  --data-root "..\data\processed\2D"
