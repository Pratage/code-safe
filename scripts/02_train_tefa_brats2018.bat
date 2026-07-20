@echo off
setlocal
cd /d "%~dp0..\TEFA_UNet_experiment_code"

python train.py ^
  --name brats18_case_weighted_NestedUnet_woDS ^
  --arch NestedUnet ^
  --deepsupervision False ^
  --dataset BraTS2018 ^
  --loss WeightedBCEDiceLoss ^
  --epochs 50 ^
  --early-stop 15 ^
  --batch-size 32 ^
  --optimizer AdamW ^
  --lr 0.0001 ^
  --weight-decay 0.0001 ^
  --split-level case ^
  --val-ratio 0.2 ^
  --seed 41 ^
  --num-workers 8 ^
  --val-workers 4 ^
  --data-root "..\data\processed\2D"
