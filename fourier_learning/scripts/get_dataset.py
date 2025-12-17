# In this notebook, we create a training dataset.
# A dataset is a set of input Hamiltonians $H_i$, and output observed values $y(H_i)$.

# The Hamiltonian used in this code is the 1D-Heisenberg Hamiltonian with open boundary conditions:
#
# \begin{aligned}
# H=\sum_{i=0}^{n-2} J_i\left(X_i X_{i+1}+Y_i Y_{i+1}+Z_i Z_{i+1}\right)
# \end{aligned}
#
# The interaction strengths $\{J_i\}$ are randomly sampled from a uniform distribution
# over the interval $[-1, 1]$.
# This Hamiltonian is represented as a graph using the `networkx` library.

## Create dataset
# We create a dataset for supervised learning, consisting of paired inputs and outputs.
#
# input: Hamiltonian $H$
# output: $y(H)=\operatorname{Tr}[f(H)\rho]$
#
# In this code,
# - $f(H)=e^{-\beta H}$
# - $\rho=\ket{\psi}\bra{\psi}$ (pure state),
#   $\ket{\psi}=\ket{0011\cdots1100}$ (the central half is 1, while the rest are 0).
#
# Therefore,
# output: $y(H)=\bra{\psi} e^{-\beta H} \ket{\psi}$.
#
# In the following, we first prepare the state $\ket{\psi}=\ket{0011\cdots1100}$.
#
# Next, we compute $y(H)=\bra{\psi} e^{-\beta H} \ket{\psi}$ using imaginary-time TEBD
# to create the dataset. For systems with up to 12 qubits, we verify the accuracy
# of the imaginary-time TEBD results by comparing them with exact values.

import numpy as np
import sys
import os
import pandas as pd
import argparse

# プロジェクトのルートディレクトリに移動
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from utils.calc_expected_value import calculate_expected_value

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits

    n_samples = 300

    data = []
    rng = np.random.default_rng(42)

    # 結果保存用のディレクトリを作成（存在しない場合）
    results_path = f"results/dataset/{n_qubits}Q/"
    os.makedirs(results_path, exist_ok=True)

    for i in range(n_samples):
        print(f"Sample {i}/{n_samples}")

        # Generate Js using a uniform distribution from -1 to 1. Then normalize so that sum(|Js|) = 1
        original_Js = rng.uniform(-1, 1, size=n_qubits - 1)
        Js = original_Js / np.sum(np.abs(original_Js))

        expected_value_tebd, expected_value_diag, diff = calculate_expected_value(
            n_qubits, Js
        )
        data.append(
            {
                "sample": i,
                "original_Js": original_Js,
                "sum_abs_original_Js": np.sum(np.abs(original_Js)),
                "Js": Js,
                "sum_abs_Js": np.sum(np.abs(Js)),
                "expected_value": expected_value_tebd,
                "expected_value_diag": expected_value_diag,
                "diff": diff,
            }
        )

    df = pd.DataFrame(data)
    print(f"diff mean: {df['diff'].mean():.3e}")
    print(
        "Note: The expected value is calculated by TEBD.\n"
        "For small number of qubits, to check the accuracy,\n"
        "the expected value is also calculated by diagonalizing the Hamiltonian."
    )

    # Save as json (save each line with orient="records")
    df.to_json(
        f"{results_path}/dataset.json",
        orient="records",
        indent=4,
    )
