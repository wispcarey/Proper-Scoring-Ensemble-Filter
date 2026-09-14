# Public implementation scope

This repository is a reusable implementation of the methods studied in **Learning Probabilistic Filters with Strictly Proper Scoring Rules**, with selected artifacts for the doubling-angle, Lorenz '63, and Lorenz '96 examples. The implementation follows the revised manuscript, whose experiment and metric details may differ from the earlier arXiv version.

## Scientific components

| Component | Manuscript basis | Public interface |
| --- | --- | --- |
| Residual EtE analysis map | Architecture and training strategy | `LearnedAnalysis(..., architecture="EtE-LRes")` |
| Learned EnKF correction terms | Methods: CorrTerms/MNMEF comparison | `LearnedAnalysis(..., architecture="CorrTerms")` |
| Empirical energy score | Proper scoring objective and methods | `scoring_loss(..., loss="es")` |
| L2 and normalized L2 | Methods: mean-based comparison objectives | `loss="l2"`, `loss="nl2"` |
| Unbiased ES normalization | Appendix: finite-ensemble ES normalization | `loss="es_unbiased"` |
| EnKF, ESRF, LETKF, IEnKF, SMF | Methods: five benchmark filters | Filter functions and benchmark CLI |
| Linear Gaussian sampling diagnostic | Linear experiment: exact-reference sampling comparison | `--v linear_sampling_error` |
| BPF numerical reference | Appendix: BPF reference | Generation, analysis, and cache validation |
| ES, SED, FED, VS, RHVar, RI, Gaussian W2 | Evaluation metrics and appendices | Diagnostics and metric notebooks |

Training exposes one paper objective at a time, applied only to the analysis ensemble through a shared TBPTT training loop. It has no weighted combination, forecast-loss mode, or loss-specific training schedule. Variogram score remains a diagnostic. The neural architecture uses the joint Set Transformer and the checkpoint-compatible residual/correction updates. General engineering settings such as batch size, network width, optimizer settings, device, and numerical solver tolerances are configurable.

The original `--no_running_loss` mode (the default) and `--running_loss` retain whole-trajectory and stepwise accumulation of the same posterior objective. Neither adds a scientific objective or a loss-specific schedule. Original model and checkpoint calls remain available; see [compatibility notes](compatibility.md).

The package includes the paper's linear-Gaussian diagnostic and three nonlinear systems. Its API accepts user-provided forecasts and observation callables so the same analysis methods can be applied to new problems.

## Included artifacts

The three metric notebooks are runnable with saved result records. Selected checkpoints and trajectories also support inference and benchmark comparisons. Fine-tuned L96 checkpoints are included at the released ensemble sizes. Distribution snapshots and their visualization caches are omitted.

The release does not need every manuscript experiment or exploratory research option to serve this purpose. The artifact manifest records the files being distributed; it does not imply that every figure, seed sweep, or training run is reproduced. Historical reference-version limitations are described in [the artifact guide](artifacts.md#reference-provenance).
