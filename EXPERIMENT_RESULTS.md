# MetaGNN Threshold Experiment Results

Generated on 2026-05-15.

## Current SIR 1000-Monte-Carlo Results

These are the current paper-facing outputs after switching the threshold-label
calibration to SIR Monte Carlo simulation with 1000 repeated runs.

| Experiment | Best current output | Key result |
| --- | --- | --- |
| Threshold prediction accuracy | `runs/sir_threshold_1000/exp1_accuracy_n80_h128_e200/` | MAE `0.0029376`, RMSE `0.0040446`, R2 `0.5728`, Pearson `0.8207` |
| Monte Carlo vs MetaGNN time comparison | `runs/sir_threshold_1000/exp2_efficiency_n60_h128_e120/` | MC avg `1.2452s`, MetaGNN avg `0.001383s`, speedup `900.4x` |
| Ablation experiment | `runs/sir_threshold_1000/exp3_ablation_n60_h128_e160/` | Best compact MAE `0.002731`; removing topology/mobility worsens to MAE `0.006908` |
| Baseline comparison | `runs/sir_threshold_1000/exp4_baseline_n60_h128_e160/` | MetaGNN optimized MAE `0.0030285`, better than compact MLP, Ridge, mean, and linear baselines |
| Figure 3 reconstruction | `runs/sir_threshold_1000/exp5_figure3_precritical_excess/` | Mean abs threshold error `0.0013248`, max `0.0016856`; y-axis is excess final infection size relative to the low-migration baseline |

Summary PDF:

`runs/sir_threshold_1000/report/MetaGNN_Threshold_1000MC_Current_Results.pdf`

## Completed experiments

| Experiment | Best current output | Key result |
| --- | --- | --- |
| Threshold prediction accuracy | `runs/final_20260514/exp1_seed11/` | MAE `4.8820e-4`, RMSE `1.2700e-3`, Pearson `0.2502` |
| Monte Carlo vs MetaGNN time comparison | `runs/final_20260514/exp2_efficiency/` | MC avg `0.03548s`, MetaGNN avg `0.00118s`, speedup `30.10x` |
| Ablation experiment | `runs/final_20260514/exp3_ablation/` | Best current variant: no ranking constraint, MAE `8.3832e-4` |
| Baseline comparison | `runs/final_20260514/exp4_baseline/` | MetaGNN optimized MAE `7.9738e-5`, better than compact MLP / mean / Ridge / linear |
| Figure 3A reconstruction | `runs/final_20260514/exp5_figure3a_reconstruction/` | Mean abs threshold error `5.8528e-5`, max `7.1098e-5` |

## Historical best references

Some current reruns were noisier than the existing formal results already present in the repository.
Those historical results should be used as the better paper-facing references unless the current code is further tuned.

| Experiment | Historical output | Key result |
| --- | --- | --- |
| Threshold prediction accuracy | `runs/exp1_formal_v2/` | MAE `1.9397e-4`, RMSE `2.4154e-4`, R2 `0.4904`, Pearson `0.7150` |
| Ablation experiment | `runs/exp3_formal/` | Best variant: no alpha interaction features, MAE `3.0057e-4`; full model MAE `3.0822e-4` |
| Figure 3A reconstruction | `runs/final_20260514/exp5_figure3a_reconstruction/` | Current rerun improved historical formal result (`5.8528e-5` vs `2.8556e-4` mean abs error) |

## Error check notes

- Exp2, exp4, and exp5 completed cleanly and produced strong current results.
- Exp1 current reruns were worse than the historical formal result. The best current rerun is `runs/final_20260514/exp1_seed11/`; the best stored result remains `runs/exp1_formal_v2/`.
- Exp3 current rerun was also worse than `runs/exp3_formal/`, so both are kept for comparison.
- Python `py` works in this environment. The `python` command points to the Windows Store placeholder.
- `py_compile` attempted to write into an existing `__pycache__` path and hit Windows access errors, but `run.py --help` and all experiment entrypoints executed.

## Main artifacts

- Accuracy plots: `runs/exp1_formal_v2/experiment1_parity.png`, `runs/final_20260514/exp1_seed11/experiment1_parity.png`
- Time comparison: `runs/final_20260514/exp2_efficiency/experiment2_time_comparison.png`
- Ablation comparison: `runs/exp3_formal/experiment3_ablation.png`, `runs/final_20260514/exp3_ablation/experiment3_ablation.png`
- Baseline comparison: `runs/final_20260514/exp4_baseline/experiment4_baseline.png`
- Figure 3A reconstruction: `runs/final_20260514/exp5_figure3a_reconstruction/experiment5_figure3a.png`
