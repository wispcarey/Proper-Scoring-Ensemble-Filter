# Lorenz '63 experiment

Replot: `python scripts/reproduce_figures.py --dataset lorenz63` after extracting the results archive.

Evaluate: `python scripts/run_paper_evaluation.py --dataset lorenz63 --obs-fn square --N 20 --allow-legacy-pf-cache` after extracting the L63 archive too. Twelve epoch-1000 checkpoints cover identity/square/arctan × EtE-LRes/CorrTerms × ES/NL2, evaluated at N=5,10,15,20,40,60,100.

The experiment uses dt=0.15 with five integration substeps and 64 test trajectories of 500 steps. The three million-particle BPF references are historical; see [provenance](../../docs/artifacts.md#reference-provenance).
