# Proper Scoring Ensemble Filter

PyTorch implementation of **Learning Probabilistic Filters with Strictly Proper Scoring Rules**: train an ensemble analysis map with a proper scoring rule and use it with your own forecast model.

The public package provides the two architectures studied in the paper, its training objectives, and benchmark filters. Selected checkpoints, datasets, and saved results are available for trying the methods and running three example studies. The code follows the revised manuscript; the earlier [arXiv version](https://arxiv.org/abs/2606.26497) may differ in experiments and evaluation details.

## Install and try the method

Use Python 3.12 or later and a PyTorch installation suitable for your CPU or GPU. Run these commands from the repository root:

```bash
git clone https://github.com/wispcarey/Proper-Scoring-Ensemble-Filter.git
cd Proper-Scoring-Ensemble-Filter
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python examples/minimal_filter.py
```

The example generates a small linear problem on CPU, runs both learned architectures, takes an ES training step, and evaluates EnKF and SMF. It needs no downloaded artifacts. The networks start untrained; the example demonstrates the interface and gradient flow.

For a fresh virtual environment, run `PYTHON_BIN=python3.12 bash scripts/setup_venv.sh`, then `source .venv/bin/activate`. Run `python -m pytest` to check the installation. The [tested environment](docs/validation_environment.json) records the package versions used for validation.

## Use the analysis map

```python
import torch
from psef.models import LearnedAnalysis
from psef.losses import scoring_loss

forecast = torch.randn(4, 20, 3)  # [batch, ensemble members, state dimensions]
truth = torch.randn(4, 3)
observation = truth[:, :1] + 0.2 * torch.randn(4, 1)

model = LearnedAnalysis(state_dim=3, observation_dim=1, architecture="EtE-LRes")
analysis = model(forecast, observation, lambda x: x[..., :1], observation_noise=0.2)
loss = scoring_loss(analysis, truth, loss="es")
loss.backward()
```

The model returns an ensemble with the same shape as `forecast`. Supply your own dynamics between analysis steps. Switch `architecture` to `"CorrTerms"` to use the learned EnKF correction architecture. See [using your own model and data](docs/using_psef.md) for training loops, tensor conventions, circle geometry, and checkpoint loading.

Existing users can keep the original `set_models`, analysis-update, training, and checkpoint entry points. `LearnedAnalysis` is an additional interface. Compatibility focuses on using the learned methods; obsolete parameters and evaluation helpers may change. See [compatibility with the original public version](docs/compatibility.md) for details.

| Component | Public choices |
| --- | --- |
| Learned architectures | `EtE-LRes` (the residual EtE model in the paper), `CorrTerms` |
| Training objectives | `es`, `l2`, `nl2`; `es_unbiased` for the appendix comparison |
| Benchmark filters | EnKF, ESRF, LETKF, IEnKF, SMF; BPF for numerical references |
| Main diagnostics | ES, SED, FED, VS, RHVar, relative improvement; Gaussian W2 for the linear problem |
| Included systems | Linear Gaussian, doubling angle, Lorenz '63, Lorenz '96 |

All four training objectives use the same analysis-ensemble training loop with TBPTT. Evaluation metrics are independent of the selected training loss. VS is an evaluation diagnostic. ES uses Euclidean distances for Lorenz systems and chordal distances on the unit circle for doubling angle. The [public scope](docs/public_scope.md) explains how the implementation relates to the revised paper.

`--no_running_loss` remains the default: collect a trajectory's analysis ensembles, then compute its loss and update once per batch. `--running_loss` accumulates the same objective step by step, also updating once per batch. Use `--detach_steps 0` for full-sequence backpropagation or a positive interval for TBPTT.

## Train and compare methods

The experiment entry points are `train.py`, `finetune.py`, `evaluate.py`, `evaluate_benchmark.py`, `grid_search_benchmark.py`, and `gen_pf_results.py`.

```bash
DATASET=lorenz63 MODEL=EtE-LRes LOSS=es EPOCHS=1000 bash scripts/train_example.sh
DATASET=doubling1d MODEL=CorrTerms LOSS=nl2 EPOCHS=500 bash scripts/train_example.sh
python train.py --help
```

Shell templates default to CUDA and accept `PYTHON_BIN`. They demonstrate training with the public code; selected historical configurations are also provided in [experiments/source_profiles.json](experiments/source_profiles.json). For independent benchmark calls and evaluation commands, see [benchmarks](docs/benchmarks.md). SMF is implemented in PyTorch and requires no neighboring `stochasticMaps` checkout.

## Download checkpoints and data

Download the files you need from [Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing):

| Archive | Use |
| --- | --- |
| `psef-results-v1.tar.gz` | Saved results and tuning tables; enough to run all three metric notebooks |
| `psef-doubling1d-v1.tar.gz` | Doubling-angle checkpoints, trajectories, BPF reference |
| `psef-lorenz63-v1.tar.gz` | L63 checkpoints, trajectories, BPF references |
| `psef-lorenz96-v1.tar.gz` | L96 base and fine-tuned checkpoints, trajectories |

The accompanying `.sha256` files let you check that a download is intact. Extract archives at the repository root. Large files go under ignored `data/` and `save/`; Git contains the code and file manifests. See [artifact instructions](docs/artifacts.md) for sizes, verification, and contents.

The repository root is `Proper-Scoring-Ensemble-Filter/`, the directory containing `README.md`, `train.py`, and `psef/`. Downloaded archives can stay in your Downloads directory or in `artifacts/`. Each archive already contains the required relative paths: extracting it at the repository root places datasets and BPF references in `data/`, and checkpoints and saved results in `save/`. Keep the filenames and subdirectories supplied by the archives.

For checkpoint evaluation, extract the **results** archive and the relevant system archive:

```bash
tar -xzf /path/to/psef-results-v1.tar.gz -C .
tar -xzf /path/to/psef-lorenz63-v1.tar.gz -C .
python scripts/paper_artifacts.py verify --bundle lorenz63

# Inspect the selected checkpoint and matching experiment settings.
python scripts/run_paper_evaluation.py --dataset lorenz63 --dry-run

# Evaluate EtE-LRes + ES at N=20 with the archived BPF reference.
python scripts/run_paper_evaluation.py --dataset lorenz63 --N 20 --allow-legacy-pf-cache

# Evaluate the L96 square-observation checkpoint fine-tuned at N=20.
python scripts/run_paper_evaluation.py --dataset lorenz96 --obs-fn square --N 20
```

The wrapper selects settings from [experiments/checkpoints.json](experiments/checkpoints.json). Use `--model CorrTerms --loss nl2` for another configuration or `--variant base` for the L96 base model. It defaults to CUDA; `--device cpu --no-pf` runs inference without BPF comparisons. Runtime and random-number behavior can differ between devices.

The four archived BPF references predate weight-version metadata. Using them requires the explicit `--allow-legacy-pf-cache` option. Newly generated references use corrected likelihood normalization and `pf_weight_version=2`; see [BPF reference details](docs/artifacts.md#reference-provenance). No 40D L96 BPF reference is included.

## Plot the example results

After extracting the **results** archive:

```bash
python scripts/reproduce_figures.py
# Or one system:
python scripts/reproduce_figures.py --dataset lorenz63
```

This executes [`doubling1d_results`](test_notebooks/doubling1d_results.ipynb), [`L63_metric_curves`](test_notebooks/L63_metric_curves.ipynb), and [`L96_metric_curves`](test_notebooks/L96_metric_curves.ipynb). Figures, tables, and executed notebooks are written under `save/figures/`. You can also run the notebooks in Jupyter. Distribution snapshots and particle-cloud panels are omitted.

Checkpoint reruns receive `_rerun` by default. To replace a notebook input deliberately, evaluate with `--suffix ''`. The benchmark runner writes the canonical notebook inputs:

```bash
python scripts/run_paper_benchmarks.py --dataset lorenz63 --obs identity \
  --method StochasticMap --N 20 --allow-legacy-pf-cache --dry-run
```

Remove `--dry-run` to run it. After replacing records, use `python scripts/reproduce_figures.py --source local`; the default `--source archive` verifies downloaded records against their original checksums. Local mode still uses the notebooks' experiment and metadata requirements.

See [scripts](scripts/README.md) and the [validation notes](docs/release_audit.md) for the remaining entry points and checks.

## License

MIT License, copyright Bohan Chen. See [LICENSE](LICENSE).
