# Lorenz '96 experiment

Replot: `python scripts/reproduce_figures.py --dataset lorenz96` after extracting the results archive.

Evaluate: `python scripts/run_paper_evaluation.py --dataset lorenz96 --obs-fn identity --N 20` after extracting the L96 archive too. The default selects the fine-tuned checkpoint for that N; add `--variant base` for the untuned comparison. Twelve epoch-1000 base checkpoints and 84 fine-tuned checkpoints cover the three observations, four model/loss combinations, and seven ensemble sizes.

This is the 40-dimensional, dt=0.15, five-substep experiment with 64 test trajectories of 1500 steps. The notebook uses direct truth-based metrics and does not require BPF. Obsolete six-dimensional BPF files are excluded.
