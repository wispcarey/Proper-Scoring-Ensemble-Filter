# Linear-Gaussian Experiments

Runnable command templates:

```bash
DATASET=linear MODEL=EtE-LRes LOSS=es scripts/train_example.sh
DATASET=linear METHOD=EnKF scripts/benchmark_example.sh
DATASET=linear METHOD=linear_sampling_error scripts/benchmark_example.sh
```

Run these commands from the repository root. The training template defaults to `EPOCHS=100`.

Linear evaluation uses the exact Kalman filter and Gaussian W2. The grid-search CLI is provided for the three nonlinear systems. For a small example of analysis and training without downloading data, run `python examples/minimal_filter.py`.
