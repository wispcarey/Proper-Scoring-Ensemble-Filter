# Classical benchmarks and SMF

The public package includes the paper's EnKF, ESRF, LETKF, iterative EnKF
(`iEnKS-PertObs` and `iEnKS-Sqrt`), bootstrap PF, and stochastic-map filtering
(`StochasticMap`, or SMF). These implementations use the same
observation operators and evaluation metrics as the learned filters.

The three paper notebooks read saved result records; opening them does not
retrain or rerun filters. Download and extract the artifact bundle described
in the main README before using the archived results.

The generic grid-search runner covers doubling angle, Lorenz '63, and Lorenz
'96. Linear-Gaussian training, evaluation, and the exact-filter sampling-error
diagnostic remain available; the separate linear W2 tuning workflow is not
included in this release.

## Recompute the paper baselines

Run from the repository root after installing the package and extracting
the data and tuning tables. Inspect a selection before running it:

```bash
python scripts/run_paper_benchmarks.py \
  --dataset lorenz63 --obs identity --method StochasticMap --N 20 --dry-run
```

Remove `--dry-run` to run the filter. With no selectors the script dispatches
the baseline matrix used by all three notebooks. `--dataset`, `--obs`,
`--method`, and `--N` each accept several values. The defaults are:

| System | Methods plotted | Observation functions | Ensemble sizes |
| --- | --- | --- | --- |
| L63 | EnKF, ESRF, iEnKS-PertObs, SMF | identity, arctan, square | 5, 10, 15, 20, 40, 60, 100 |
| L96 | EnKF, LETKF, iEnKS-Sqrt, SMF | identity, arctan, square | 5, 10, 15, 20, 40, 60, 100 |
| Doubling angle | EnKF, ESRF, iEnKS-PertObs, SMF | cos2pi | 100, 300, 1000, 3000; iEnKS stops at 1000 |

L63 and doubling-angle reruns use the million-particle PF references. Some
distributed historical references lack the current PF weight-version
metadata. To explicitly reproduce against those archived references, add
`--allow-legacy-pf-cache` to this wrapper. Without that flag, regenerate the
references with the updated PF code before running. New PF weights and
historical weights must not be described as the same reference computation.

The Lorenz scripts load the exact matching row in
`save/torch_grid_search/<dataset>.csv` and fail if it is missing. L63's
classical Kalman baselines use PF-SED tuning; L96 uses the relative energy
score. SMF uses the stored Optuna relative-energy-score tuning, including
its selected ridge penalty. The matching adaptive-noise table is
`save/default_snr/default_snr.csv`. Doubling-angle baselines use inflation
1 and no localization, with SMF order 2, ridge 0, and width scale 2.

The script writes the folders and filenames read by the notebooks, including
the SMF `_obs_<function>_optuna_best` suffix for Lorenz systems. It computes
metric records without requesting distribution snapshots or PF figures.
Running it again replaces the selected result records. To plot these newly
computed records, run `python scripts/reproduce_figures.py --source local`.
The default plotting mode verifies the unchanged downloaded archive.

## Direct use and new tuning runs

For an untuned L63 SMF run without PF verification:

```bash
python evaluate_benchmark.py --dataset lorenz63 --v StochasticMap \
  --device cpu --N 20 --seed 42 --benchmark_use_default_parameters \
  --num_loader_workers 0 --normal_output
```

SMF uses the paper's order-2 map, a nonnegative `--stochastic_map_regularization`,
positive `--stochastic_map_width_scale`, and
`--stochastic_map_newton_iterations`. An unregularized map requires more
ensemble members than its active basis count; use the tuned ridge, reduce
the localization radius, or increase the ensemble size when this constraint fails.
L96 uses hard-cutoff localization of map dependencies. L63 and doubling angle
use no localization; doubling states are mapped back into their periodic
domain after analysis.

To search inflation and localization with fixed SMF map settings:

```bash
python grid_search_benchmark.py --dataset lorenz63 --v StochasticMap \
  --N 20 --device cpu --seed 42 --no_localization \
  --stochastic_map_order 2 --stochastic_map_regularization 1 \
  --grid_search_num_seeds 4 --grid_search_skip_final_plot --num_loader_workers 0
```

This finite grid search does not repeat the original Optuna search over
ridge values. The released CSVs retain the original selected parameters.
SMF order, ridge, width, grid identity, and doubling-angle metric geometry
participate in result lookup, preventing accidental reuse of incompatible
settings. SMF grid selection requires valid metrics for every seed.
To evaluate a different method directly, replace `--v StochasticMap` with
`EnKF`, `ESRF`, `LETKF`, `iEnKS-PertObs`, or `iEnKS-Sqrt`.

`psef.filters.stochastic_map_filter` is the self-contained PyTorch
implementation from the research project. It needs no neighboring
`stochasticMaps` clone or MATLAB installation. Its module documentation
records the algorithm and numerical reference; the separate GPL reference
repository is not bundled here.
