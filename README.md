# MetaGNN Threshold

MetaGNN Threshold predicts epidemic phase-transition thresholds on metapopulation
networks with graph neural representations and Monte Carlo calibrated labels.

This version focuses on the SIR setting. The epidemic dynamics module keeps the
SIR process unchanged, while threshold labels are estimated from repeated
metapopulation simulations and then learned by MetaGNN.

## Current 1000-Monte-Carlo Results

The latest deliverables are under `runs/sir_threshold_1000/`.

| Experiment | Output | Key result |
| --- | --- | --- |
| Threshold prediction accuracy | `exp1_accuracy_n80_h128_e200/` | MAE `0.002938`, RMSE `0.004045`, Pearson `0.8207` |
| Monte Carlo vs MetaGNN time | `exp2_efficiency_n60_h128_e120/` | MC avg `1.2452s`, MetaGNN avg `0.001383s`, speedup `900.4x` |
| Ablation | `exp3_ablation_n60_h128_e160/` | Best compact MAE `0.002731`; no topology/mobility MAE `0.006908` |
| Baseline comparison | `exp4_baseline_n60_h128_e160/` | MetaGNN optimized MAE `0.003029`, better than tested baselines |
| Figure 3 reconstruction | `exp5_figure3_precritical_excess/` | Mean threshold absolute error `0.001325` |

Generated summary PDF:

`runs/sir_threshold_1000/report/MetaGNN_Threshold_1000MC_Current_Results.pdf`

## Core Algorithm

1. Generate or load metapopulation networks with node-level epidemic parameters
   and mobility structure.
2. For each graph, run repeated SIR Monte Carlo simulations over candidate
   migration rates.
3. Estimate the phase-transition point from the susceptibility peak of final
   recovered density.
4. Train MetaGNN to map graph topology, mobility, and epidemic parameters to
   the threshold.
5. Validate by prediction error, runtime speedup, ablation, baseline comparison,
   and Figure 3 phase-curve reconstruction.

For Figure 3, the plotted y value is the excess final infection size relative to
the low-migration baseline, so the curve stays nearly flat before the transition
and rises after the inferred threshold.

## Main Files

- `dynamics.py`: SIR/SIS simulation routines.
- `model.py`: MetaGNN model definitions.
- `plotting.py`: threshold estimation, feature construction, and figure logic.
- `experiments.py`: five experiment entrypoints.
- `run.py`: command-line experiment runner.
- `scripts/generate_current_report.py`: PDF report generator.

## Example

```powershell
py run.py --help
```

