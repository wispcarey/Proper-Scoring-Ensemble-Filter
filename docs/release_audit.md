# Public implementation validation

This revision targets reuse of the paper's analysis methods, losses, and benchmark filters, supported by selected checkpoints, datasets, and three metric notebooks. The scientific scope was checked against the revised manuscript; it does not require every experiment or figure to be included.

## Scope and usability review

- Training accepts only ES, unbiased ES, L2, and NL2. Both trainers optimize a single loss on analysis ensembles with regular TBPTT, retaining whole-trajectory (`--no_running_loss`, default) and stepwise accumulation. Obsolete target-payload and normalization arguments are removed. Forecast-loss branches, combinations, and loss-specific schedules have been removed. The unbiased normalization is discussed in the appendix; VS remains an evaluation diagnostic.
- The two learned architectures use the joint Set Transformer and checkpoint-compatible EtE-LRes/CorrTerms updates. Experimental architectures, alternate input ablations, extra training objectives, and unrelated filter implementations were removed from the source and CLI.
- The benchmark implementations cover EnKF, ESRF, LETKF, IEnKF, SMF, and BPF references. Public SMF uses the separable order-2 map. The linear workflow retains exact Kalman/Gaussian-W2 evaluation; the grid-search CLI covers the three nonlinear systems.
- Explicit evaluation settings are independent of training: `--streaming_metrics` and `--no_streaming_metrics` select evaluation storage. When unspecified they follow the original running-loss setting. SED, FED, ES, VS, RHVar and the other paper diagnostics remain available.
- Unused exploratory PF diagnostics were removed; the quantile caches needed by SED, FED subsamples, ESS/abundance diagnostics, and mean/covariance seed-error analysis remain.
- `LearnedAnalysis`, `scoring_loss`, and the CPU example provide a direct route to the methods without downloading artifacts. The own-data guide explains tensor shapes, forecast/observation callables, loss selection, and checkpoint loading.
- Downloaded records are checksum-verified by default. `reproduce_figures.py --source local` supports plotting deliberately replaced rerun records.

## Retained numerical updates

- Rooted energy-distance convention for SED, projection aggregation, and doubling-angle circle/chordal ES/ED/SED with compatible geometry metadata.
- Corrected BPF likelihood normalization, per-seed reference lookup, posterior subsample groups, CPU-backed loading, and reference version/shape checks.
- Trajectory-based rank statistics, relative score summaries, variogram diagnostics, and failure handling needed by notebook curves and tables.
- Self-contained PyTorch SMF with matching tuning selection; scalar-observation ESRF and float64 localization fixes.
- Dataset-aware noise defaults, strict checkpoint loading, and a restored installable `psef/data` package.

## Validation after cleanup (2026-09-14)

Checks used the local conda Python 3.12 interpreter. A clean copy of the publishable files was exported to a temporary directory, without the outer research repository, sibling checkouts, downloaded data, or checkpoints.

- **255 tests and 66 subtests passed** on the final source, covering objectives, gradients, both training accumulation modes, model API compatibility, learned analysis, filters, geometry, BPF caches, CLI scope, and artifact workflows. Tests whose only purpose was to preserve removed diagnostic interfaces were dropped.
- A wheel built from the clean copy installed successfully into an isolated directory. The installed-package CPU example completed both learned architectures' training steps and EnKF/SMF analysis.
- Four small, actual CLI training runs completed one epoch with finite losses: both architectures across the linear and doubling-angle systems, covering all four retained objectives. Temporary checkpoints were saved successfully.
- Tiny BPF generation and analysis completed after diagnostic cleanup. Quantile averaging and posterior-subsample handling also passed targeted tests.
- All **112 released checkpoints** loaded strictly on CPU; all **12 dataset/model/loss families** passed short inference. The public analysis API matched the existing analysis update for all 12 families with matching localization and clamp settings.
- All **168 Lorenz benchmark selections** matched their archived tuning rows.
- Following training-mode cleanup, 16 deterministic comparisons with the preceding local revision (two systems × two architectures × four objectives) matched bit for bit in reported loss, updated model weights, Adam state, and scheduler state. These comparisons used the preceding local revision, not the GitHub baseline.
- Additional trainer tests cover posterior-only objectives, TBPTT gradients, invalid trajectories, and protection against observation noise modifying a truth tensor through an aliased view.
- All 112 checkpoint argument profiles parse with the simplified CLI. Retired training fields are omitted from the curated source profiles.
- All 583 local artifact files passed SHA256 verification again. The shared Drive folder anonymously listed the four archives and four checksum files; this did not redownload the full remote archives.
- All code cells in the **three metric notebooks** executed successfully against the released result records.
- Documentation links and the install → CPU example → custom model → checkpoint usage path were independently reviewed.

Earlier artifact validation checked every copied file and every member of the four release archives against the SHA256 manifest. This code cleanup does not change the distributed artifact bytes. The tested package versions are recorded in [validation_environment.json](validation_environment.json).

## Comparison with the actual GitHub version

The remote `main` was verified as `f7aafc00b15e11145d4fbceba5d57c6398d6fccc` on 2026-09-14. The following comparisons used source from that commit, rather than an intermediate local revision:

- Retained network definitions match the original source structurally. In **22 model comparisons**, initial weights, state-dictionary layouts, analysis outputs, and localization outputs were bitwise identical on CPU float32. Cases covered both architectures, state dimensions 1/3/6/40, ensemble sizes 3/8, and CorrTerms with and without localization. Backward differences were limited to floating-point accumulation (maximum relative gradient L2 difference `1.83e-8`).
- **12 end-to-end training comparisons** exercised the actual `--no_running_loss` path: linear and L63, both architectures, and ES/L2/NL2, with two batches, nonzero noise, and TBPTT. Maximum reported-loss difference was `2.24e-9`. EtE-LRes final weights and Adam state were bitwise identical; CorrTerms maximum weight difference was `7.45e-8`. RNG state and scheduler state were identical. These checks intentionally used Euclidean systems; doubling-angle ES has an authorized geometry change.
- **27 commands generated from the original public shell scripts and documented examples** all passed current argument parsing. Original model imports, singleton loss containers, checkpoint signatures and layouts, and `--no_running_loss` were retained. Removed experimental choices still fail explicitly.
- Original Euclidean ES/L2/NL2 matched directly on masked trajectory samples. Rank evaluation intentionally uses only the revised component/trajectory calculation; the old projected implementation is removed.
- The new optional `LearnedAnalysis` CorrTerms interface now applies the original centered-noise variance correction `sqrt(N/(N-1))`; this correction was missing from the initial wrapper. The updated wrapper passed the 12 released checkpoint-family comparisons.

The [compatibility guide](compatibility.md) distinguishes these preserved calls from deliberate SED, circle-geometry, BPF-reference, and public-scope changes. These bounded CPU checks do not establish identical long-run GPU training trajectories.

Compatibility is limited to useful method entry points. Inactive loss/plotting arguments, the artificial unit-weight configuration property, obsolete rank code, and duplicate demonstration dynamics were removed. Their removal does not change the retained model or training computations. Evaluation and utility callers should use the documented current options.

## Artifact interpretation

The four distributed million-particle BPF references lack weight-version metadata. Their use requires an explicit historical-reference option; they are not relabeled as corrected-weight references. The released L96 experiment does not require a BPF reference. See [artifact provenance](artifacts.md#reference-provenance).

The checkpoints and saved results retain their original settings. These checks establish that the public methods and selected workflows function; they do not certify exact reproduction of every manuscript experiment or rerun expensive training and tuning studies.
