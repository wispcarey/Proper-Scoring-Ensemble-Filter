# Public scripts

Run commands from the repository root. Python scripts reuse the launching interpreter; shell templates accept `PYTHON_BIN` (default `python`). Training/evaluation shell templates default to CUDA.

## Method example

Run `python examples/minimal_filter.py` after installation for a CPU example of both learned architectures, an ES training step, EnKF, and SMF. It needs no downloads. See [using PSEF](../docs/using_psef.md) for your own dynamics and observations.

## Paper reproduction

- `paper_artifacts.py list|verify|pack`: inspect, validate, or package the manifest-listed release artifacts.
- `reproduce_figures.py [--dataset ...] [--source archive|local]`: execute the three metric notebooks using downloaded result records (default) or deliberately replaced local records. Writes figures and executed notebooks under ignored `save/figures/`.
- `run_paper_evaluation.py`: choose a released checkpoint by dataset, model, loss, observation function, ensemble size, and base/tuned variant. Exact configurations live in `experiments/checkpoints.json`; `--dry-run` prints a command; rerun outputs receive `_rerun` by default.
- `run_paper_benchmarks.py`: recompute the canonical classical/SMF records used by the notebooks. Accepts dataset, observation, method, and N selectors plus `--dry-run`; execution replaces the selected archived result record.

L63/doubling PF comparisons require either newly generated version-2 references or the explicit historical-reference option `--allow-legacy-pf-cache`. See [artifact provenance](../docs/artifacts.md#reference-provenance).

## General templates

- `setup_venv.sh`: create `.venv`, install the requirements and local package, and print the activation command.
- `run_tests.sh`, `import_check.sh`: test suite and public package import check.
- `cli_help.sh`: `ENTRYPOINT=train|evaluate|benchmark|grid_search|pf_generate|pf_process`.
- `train_example.sh`, `evaluate_example.sh`, `benchmark_example.sh`, `grid_search_example.sh`: general command templates with `DRY_RUN=true` support.
- `gen_pf_results_example.sh`: generate per-seed particle-filter reference caches.
- `process_pf_results_example.sh`: analyze caches and write averaged summaries.
- `print_default_snr_table.py`: generate `save/default_snr/default_snr.csv` for adaptive noise.
- `print_default_model_summary.py`: print model summaries.
- `visualize_grid_search_l63_l96.py`: visualize grid-search CSVs.

Generic templates use the dataset's default sigma_y (L63 2.0, L96/linear 1.0, doubling 0.2), force no localization for L63/doubling, and use ES exponent 1. Their PF_N default is 1000 for examples; the archived paper reference uses **1000000**. Training templates default to 100 epochs and optimize one loss on the analysis ensembles, with regular TBPTT. Use the dedicated paper scripts for the released experiment settings.
