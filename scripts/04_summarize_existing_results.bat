@echo off
setlocal
cd /d "%~dp0..\TEFA_UNet_experiment_code"

python summarize_results.py --results-root "..\experiment_data_results" --output "..\experiment_data_results\manuscript_metric_summary.csv"
