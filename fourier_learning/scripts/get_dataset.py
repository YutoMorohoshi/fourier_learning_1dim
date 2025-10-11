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
import subprocess

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

from utils.calc_expected_value_1dim import calculate_expected_value_1dim
from utils.calc_expected_value_2dim import calculate_expected_value_2dim
from utils.hamil import HeisenbergModel, get_2dim_graph

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    parser.add_argument("--dim", type=int, default=1, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    dim = args.dim

    n_samples = 55

    # 共通処理：結果保存用のディレクトリを作成
    results_path = f"results/dataset/{n_qubits}Q/{dim}dim"
    os.makedirs(results_path, exist_ok=True)

    data = []
    rng = np.random.default_rng(42)

    if dim == 2:
        print("2次元の期待値を計算します")

        tree = get_2dim_graph(n_qubits)
        edges = tree.edge_list()

        for i in range(n_samples):
            print(f"Sample {i}/{n_samples}")

            # 各サンプルでランダムな結合定数を生成
            J_values = {}
            for u, v in edges:
                J = rng.uniform(0.5, 2.0)
                J_values[(u, v)] = J

            expected_value = calculate_expected_value_2dim(
                J_values,
                tree,
                n_qubits=n_qubits,
                beta=1.0,
                dt=0.01,
                seed=42 + i,
            )

            # J_valuesを配列に変換
            J_list = list(J_values.values())

            data.append(
                {
                    "sample": i,
                    "Js": J_list,
                    "expected_value": expected_value,
                    "expected_value_diag": None,  # 2次元では対角化計算なし
                    "diff": None,  # 2次元では差分計算なし
                }
            )

            print(f"期待値: {expected_value:.6f}")
            print(f"結合定数の統計:")
            print(f"  平均: {np.mean(J_list):.3f}")
            print(f"  標準偏差: {np.std(J_list):.3f}")
            print(f"  最小値: {np.min(J_list):.3f}")
            print(f"  最大値: {np.max(J_list):.3f}")
    elif dim == 1:
        # 1次元の場合は従来の処理
        print("1次元の期待値を計算します")

        for i in range(n_samples):
            print(f"Sample {i}/{n_samples}")

            # Generate Js using a uniform distribution from -1 to 1. Then normalize so that sum(|Js|) = 1
            Js = rng.uniform(-1, 1, size=n_qubits - 1)
            Js /= np.sum(np.abs(Js))

            expected_value_tebd, expected_value_diag, diff = (
                calculate_expected_value_1dim(HeisenbergModel(n_qubits, Js, dim))
            )
            data.append(
                {
                    "sample": i,
                    "Js": Js,
                    "expected_value": expected_value_tebd,
                    "expected_value_diag": expected_value_diag,
                    "diff": diff,
                }
            )

    # 共通処理：データフレーム作成と保存
    df = pd.DataFrame(data)

    if dim == 1:
        print(f"diff mean: {df['diff'].mean():.3e}")
        print(
            "Note: The expected value is calculated by TEBD.\n"
            "For small number of qubits, to check the accuracy,\n"
            "the expected value is also calculated by diagonalizing the Hamiltonian."
        )
    else:
        print(f"Total samples: {len(df)}")
        print("Note: The expected value is calculated by TEBD for 2D system.")

    # Save as json (save each line with orient="records")
    df.to_json(
        f"{results_path}/dataset.json",
        orient="records",
        indent=4,
    )
