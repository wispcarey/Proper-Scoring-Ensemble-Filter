# Doubling-angle experiment

Replot: `python scripts/reproduce_figures.py --dataset doubling1d` after extracting the results archive.

Evaluate a released model: `python scripts/run_paper_evaluation.py --dataset doubling1d --model EtE-LRes --loss es --N 30 --allow-legacy-pf-cache` after extracting the doubling archive too. Four base checkpoints cover EtE-LRes/CorrTerms and ES/NL2 at epoch 500. Learned N values are 10, 30, 100, 300; benchmark comparisons extend to larger ensembles.

The observation is cos(2πx), sigma_y=0.2, with 64 test trajectories of 200 steps. Current metrics use unit-circle chordal geometry. The BPF reference is historical; see [provenance](../../docs/artifacts.md#reference-provenance).
