# Paper artifacts

The local release contains **583 files, 6.704 GiB**, copied from the exact runs selected by the three paper notebooks. File paths are preserved so datasets and result discovery use the established cache layout. These are independent copies, not links to the development checkout.

**Download: [PSEF paper artifacts on Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing).** Open the shared folder and download the required `.tar.gz` archives and their matching `.sha256` checksum files. All download links below open this same folder; select the listed filename there.

[`experiments/downloads.json`](../experiments/downloads.json) records archive sizes, checksums, and the Google Drive folder links. These are folder links, not direct archive download URLs. The compressed results archive is approximately 402 MiB.

| Bundle | Download | Files | Uncompressed size | Contents |
| --- | --- | ---: | ---: | --- |
| `psef-results-v1.tar.gz` | [Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing) | 461 | 0.634 GiB | 268 learned-filter records, 189 benchmark records, 3 tuning CSVs, adaptive-noise table |
| `psef-doubling1d-v1.tar.gz` | [Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing) | 7 | 0.298 GiB | 4 epoch-500 checkpoints, train/test trajectories, historical BPF reference |
| `psef-lorenz63-v1.tar.gz` | [Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing) | 17 | 5.475 GiB | 12 epoch-1000 checkpoints, train/test trajectories, 3 historical BPF references |
| `psef-lorenz96-v1.tar.gz` | [Google Drive](https://drive.google.com/drive/folders/1DMiN5-BrL_LW7tj4NkDcQLj9poWjrsK3?usp=sharing) | 98 | 0.297 GiB | 12 epoch-1000 checkpoints, 84 fine-tuned checkpoints, train/test trajectories |

For plotting alone, download **results**. To recompute one system, also download its system archive. The six trajectory files together occupy about 98 MiB. No particle-cloud images, snapshot directories, raw training logs, older checkpoint epochs, or unrelated experimental systems are included.

## Extraction and integrity

Downloaded `.tar.gz` files and their `.sha256` files can stay in any download directory, such as `~/Downloads`, or in the repository's ignored `artifacts/` directory. The scripts use the extracted files, not the archives themselves.

Open a terminal in `Proper-Scoring-Ensemble-Filter/`, the directory containing `README.md`, `train.py`, and `psef/`. This is the repository root; if this checkout is inside another project, use this checkout's root for extraction.

Extract each downloaded archive into the repository root; do not create an additional nested `data/data` or `save/save` directory:

```bash
(cd /path/to/downloads && sha256sum -c psef-results-v1.tar.gz.sha256)

tar -xzf /path/to/downloads/psef-results-v1.tar.gz -C .
python scripts/paper_artifacts.py verify --bundle results
python scripts/reproduce_figures.py
```

Run the block from the repository root. The checksum command uses a subshell in the download directory, so the extraction still runs from the repository root. The tracked [`experiments/artifacts.json`](../experiments/artifacts.json) records relative paths, roles, exact file sizes, SHA256 hashes, and available original metadata. `verify --bundle all` checks every uncompressed artifact. `--size-only` checks existence and size quickly, but does not establish content integrity.

Replace `/path/to/downloads` with your actual download directory. To add a system's checkpoints and data, extract its archive in the same way, for example:

```bash
tar -xzf /path/to/downloads/psef-lorenz63-v1.tar.gz -C .
python scripts/paper_artifacts.py verify --bundle lorenz63
```

The archives contain the directory structure already. These are the main directories after extracting all four; extracting a subset creates only the corresponding directories:

```text
Proper-Scoring-Ensemble-Filter/
├── README.md
├── train.py
├── psef/                       # Python source
├── data/
│   ├── doubling1d/             # Trajectories and BPF reference
│   ├── lorenz63/               # Trajectories and BPF references
│   └── lorenz96/               # Trajectories
└── save/
    ├── doubling1d_results/     # Checkpoints and learned-filter results
    ├── lorenz63_results/
    ├── lorenz96_results/
    ├── benchmark_doubling1d/   # Saved benchmark results
    ├── benchmark_lorenz63/
    ├── benchmark_lorenz96/
    ├── torch_grid_search/      # Benchmark tuning tables
    └── default_snr/            # Observation-noise calibration table
```

Additional `benchmark_doubling1d_*` folders contain archived classical-filter records. Keep the archive's internal filenames and subdirectories. If a graphical extraction tool creates an extra `psef-...-v1/` wrapper directory, merge the `data/` and `save/` directories inside it into the repository root.

Binary files under `data/`, `save/`, and `artifacts/` are ignored by Git. Source code under `psef/data/` remains tracked. The public repository has its own `.git` and upstream remote; it can run without the surrounding development repository.

## Checkpoints and datasets

| System | Observations and effective sigma_y | Learned evaluation N | Base checkpoints |
| --- | --- | --- | --- |
| Doubling angle | cos2pi: 0.2 | 10, 30, 100, 300 | EtE-LRes / CorrTerms × ES / NL2, epoch 500 |
| L63 | identity: 2.0; square: 16.97; arctan: 0.32 | 5, 10, 15, 20, 40, 60, 100 | The same 4 model/loss combinations per observation, epoch 1000 |
| L96 | identity: 1.0; square: 6.69; arctan: 0.27 | 5, 10, 15, 20, 40, 60, 100 | The same 4 combinations per observation, epoch 1000, plus 20-epoch fine-tuning for each N |

[`experiments/checkpoints.json`](../experiments/checkpoints.json) lists every checkpoint and its complete evaluation arguments. [`source_profiles.json`](../experiments/source_profiles.json) records historical training configurations and provenance; inferred architecture settings are identified. The wrapper defaults to the L96 tuned variant because that is what its main benchmark comparison plots use.

The copied trajectory filenames encode train length/count and test length/count. All systems use 64 test trajectories, with 200, 500, and 1500 steps for doubling, L63, and L96 respectively. L96 uses dimension 40 and dt=0.15; L63 uses dt=0.15; both use 5 integration substeps. Doubling uses dt=1 and one map iteration. Observation noise is generated using the configured seed, so dataset, observation function, sigma_y, seed, batch size, trajectory length, and initialization must agree with the PF reference.

## Reference provenance

The four historical references live under `data/<dataset>/pf_<observation>/` and use one million particles, seed 42, and batch size 64. They contain quantile summaries and posterior subsamples required for reference metrics; these are not visualization-only data.

**These files predate the corrected weight-version marker.** They do not certify use of the corrected BPF weighting. At large particle counts, adding epsilon to each likelihood before normalization can materially alter the filter, so the files are preserved byte for byte and explicitly labeled historical. Their hashes and absent version fields are retained in the manifest. Archived learned/classical scalar records are not recomputed or relabeled by this release.

Default reference loading rejects unversioned references. To evaluate against the archived reference intentionally:

```bash
python scripts/run_paper_evaluation.py --dataset lorenz63 --allow-legacy-pf-cache
python scripts/run_paper_benchmarks.py --dataset doubling1d --method ESRF --N 100 \
  --allow-legacy-pf-cache
```

To generate corrected references instead, use current `gen_pf_results.py` with matching settings. This is an expensive computation; the following command **replaces** the historical cache at the same path. Keep the archive if you need both versions:

```bash
python gen_pf_results.py --dataset lorenz63 --obs_fn identity --sigma_y 2.0 \
  --seed 42 --pf_N 1000000 --device cuda --no_localization \
  --test_steps 500 --test_traj_num 64 --test_batch_size 64 \
  --num_loader_workers 0 --sigma_reg None --normal_output
```

Repeat with `--obs_fn square --sigma_y 16.97` or `--obs_fn arctan --sigma_y 0.32` for the other L63 observations. For doubling use `--dataset doubling1d --obs_fn cos2pi --sigma_y 0.2 --test_steps 200`. Other dataset defaults resolve to the released configuration. No plotting flag is needed.

Newly generated caches have `pf_weight_version=2` and can be used without the legacy opt-in. Regenerate all learned/classical comparison records consistently before presenting a corrected-reference comparison. Updated files will no longer match the historical archive manifest. Per-seed caches preserve the four posterior subsample groups; averaged caches intentionally discard those samples and cannot replace the per-seed references for all ED diagnostics.

No valid current L96 PF reference was available, and the old six-dimensional files are deliberately omitted. The L96 paper curves rely on direct truth-based metrics and saved benchmark results.

The doubling notebook validates chordal metric metadata in its input records. Some historical Lorenz records lack newer trajectory-level summaries; notebook fallback behavior is retained, and unavailable uncertainty summaries remain unavailable rather than being inferred from incompatible quantities.

## Maintaining the Google Drive release

The prepared `artifacts/` directory contains four archives and matching `.sha256` sidecars. To rebuild archives after intentionally preparing a new version:

```bash
python scripts/paper_artifacts.py pack --output-dir artifacts/new-release
```

The packer verifies file SHA256 values first and refuses to overwrite an existing archive. If inputs change, prepare a new manifest/version before packing; do not silently replace a published release.

This release is distributed through Google Drive. For future versions, upload the archives and checksum files, keep **Anyone with the link / Viewer** access with downloads enabled, and update the README and download manifest if the folder link changes. See [Google Drive sharing instructions](https://support.google.com/drive/answer/2494822).
