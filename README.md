# Fourier Learning 1D Experiments

This repository contains the experimental code for the arXiv paper
[arXiv:2504.16370](https://arxiv.org/abs/2504.16370). It implements the
one-dimensional Fourier-feature learning experiments for Heisenberg
Hamiltonians, including dataset generation, noiseless and noisy simulations,
IBM Quantum hardware runs, fidelity analysis, and regression notebooks.

## Overview

The experiments use a one-dimensional open-boundary Heisenberg Hamiltonian

```text
H = sum_i J_i (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1})
```

where the couplings `J_i` are sampled uniformly and normalized. For each
Hamiltonian sample, the code computes the target quantity

```text
y(H) = <psi| exp(-beta H) |psi>
```

using imaginary-time TEBD, then evaluates quantum Fourier features through
Trotterized circuits. The repository includes generated datasets and result
artifacts for several system sizes.

## Repository Layout

- `fourier_learning/scripts/`: command-line scripts for generating datasets,
  selecting hardware qubit chains, running simulations, submitting QPU jobs,
  fetching QPU results, and computing fidelity metrics.
- `fourier_learning/utils/`: shared utilities for Hamiltonians, circuit
  construction, backend setup, feature extraction, expected-value calculation,
  and post-processing.
- `fourier_learning/notebook/`: analysis notebooks for regression, plots,
  fidelity analysis, calibration data, and appendix figures.
- `fourier_learning/results/`: stored datasets, simulated features, QPU
  outputs, regression plots, weights, and fidelity results.
- `pyproject.toml`: Python package metadata and dependency list.
- `uv.lock`: locked dependency state for `uv`.

## Requirements

- Python `>=3.11,<3.12`
- `uv` for dependency installation and command execution
- IBM Quantum credentials for hardware submission and result fetching

The main Python dependencies include Qiskit, Qiskit Aer, Qiskit IBM Runtime,
TeNPy, NumPy, pandas, scikit-learn, PyCaret, NetworkX, and Matplotlib.

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

Most scripts are intended to be launched from the repository root. They change
into `fourier_learning/` internally and write outputs under
`fourier_learning/results/`.

## Typical Workflow

Generate a dataset:

```bash
uv run python fourier_learning/scripts/get_dataset.py --n_qubits 12
```

Search for a high-fidelity linear qubit chain on the IBM backend:

```bash
uv run python fourier_learning/scripts/search_chain.py --n_qubits 12
```

Run noiseless simulation:

```bash
uv run python fourier_learning/scripts/fourier_feature_sim_noiseless.py --n_qubits 12
```

Run noisy simulation over the configured error-rate list:

```bash
uv run python fourier_learning/scripts/fourier_feature_sim_noisy.py --n_qubits 12 --error_type 2q
uv run python fourier_learning/scripts/fourier_feature_sim_noisy.py --n_qubits 12 --error_type meas
```

Submit circuits to IBM Quantum hardware:

```bash
uv run python fourier_learning/scripts/fourier_feature_qpu_submit_circuits.py --n_qubits 12
```

Fetch completed IBM Quantum jobs and convert them into feature files:

```bash
uv run python fourier_learning/scripts/fourier_feature_qpu_fetch_data.py --n_qubits 12
```

Compute weighted fidelity for a noise model:

```bash
uv run python fourier_learning/scripts/get_fidelity.py --n_qubits 12 --error_type 2q
```

## Supported System Sizes

The shared configuration currently defines experiment settings for
`4`, `8`, `12`, `32`, `40`, and `72` qubits. Existing result directories also
include generated artifacts for these sizes, with some additional dataset or
noise-study outputs.

## IBM Quantum Notes

The hardware scripts use `ibm_kobe` in `fourier_learning/utils/setup_backend.py`.
Before running QPU submission or fetch scripts, configure your IBM Quantum
Runtime account. The fetch script expects the account name used in the code:

```python
QiskitRuntimeService(name="YutoMorohoshiOsakaU")
```

Update this name or save an account with the corresponding name before using
the QPU workflow.

The QPU workflow also depends on the timestamp selected by
`get_chain_searched_at()` in `fourier_learning/utils/get_config.py`, which maps
each supported system size to a stored qubit-chain search result.

## Analysis

The notebooks in `fourier_learning/notebook/` reproduce the analysis and plots
from stored outputs:

- `regression.ipynb`: regression analysis from Fourier features
- `fidelity_plot.ipynb`: fidelity plot generation
- `noisy_performance.ipynb`: noisy simulation performance analysis
- `get_weights.ipynb` and `w_plot.ipynb`: learned weight extraction and plots
- `analyze_dataset.ipynb`: dataset inspection
- `Appx01_trotter_step.ipynb` and `Appx02_get_calibration_data.ipynb`: appendix
  analyses

## Outputs

Important output locations include:

- `fourier_learning/results/dataset/{n}Q/dataset.json`
- `fourier_learning/results/noiseless/{n}Q/features.json`
- `fourier_learning/results/noisy/{n}Q/{error_type}/{p_error}/features.json`
- `fourier_learning/results/qpu/{n}Q/{timestamp}/features.json`
- `fourier_learning/results/regression/`
- `fourier_learning/results/fidelity/`
- `fourier_learning/results/weighted_fidelity/`
- `fourier_learning/results/weights/`

## Reproducibility Notes

Dataset generation uses a fixed NumPy random seed in `get_dataset.py`.
Simulation and QPU scripts reuse the datasets under `results/dataset/`. Exact
matrix-exponential simulation is also provided in
`fourier_learning/scripts/fourier_feature_exact.py`, but it can be very costly
for larger systems.
