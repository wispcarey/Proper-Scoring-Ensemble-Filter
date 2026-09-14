# Reproduction configurations

The release target is the metric figures in `test_notebooks/doubling1d_results.ipynb`, `L63_metric_curves.ipynb`, and `L96_metric_curves.ipynb`.

- `artifacts.json`: immutable historical artifact paths, sizes, SHA256 hashes, roles, and available result metadata.
- `checkpoints.json`: all 112 released checkpoint selections and explicit evaluation arguments, consumed by `scripts/run_paper_evaluation.py`.
- `source_profiles.json`: extracted historical training configurations and separately identified fine-tuning provenance. Architecture inherited from a matching base run is labeled; unavailable launch details are not invented.

Download and extraction instructions: [docs/artifacts.md](../docs/artifacts.md). Classical/SMF settings: [docs/benchmarks.md](../docs/benchmarks.md). Checkpoints, trajectories, and result records live under ignored `save/` and `data/`; those directories are supplied through the artifact archives.
