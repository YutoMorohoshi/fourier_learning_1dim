import numpy as np
import sys
import os
import json
import time
import pandas as pd
from multiprocessing import Pool, cpu_count
from functools import partial
import scipy.sparse
from scipy.sparse.linalg import expm_multiply
from qiskit.quantum_info import Statevector, Operator
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.append(os.path.join(project_root, "fourier_learning"))

from utils.heisenberg import (
    get_graph,
    HeisenbergModel,
)

# from utils.setup_backend import setup_backend  # 未使用のためコメントアウト

import warnings

warnings.filterwarnings("ignore")


class UltraOptimizedHeisenbergModel(HeisenbergModel):
    """
    超最適化されたHeisenbergModelクラス
    - ハミルトニアン行列の事前計算とキャッシュ
    - GHZ回路の事前計算とキャッシュ
    - メモリ効率的な行列指数計算
    - 複数時間ステップの同時計算
    """

    def __init__(self, n_qubits, graph):
        super().__init__(n_qubits, graph)
        self._hamiltonian_matrix = None
        self._ghz_operators = {}
        self._initial_state = None
        self._eigenvals = None
        self._eigenvecs = None

    def _prepare_cached_objects(self):
        """キャッシュ用のオブジェクトを事前計算"""
        if self._hamiltonian_matrix is None:
            print("Precomputing Hamiltonian matrix...")
            self._hamiltonian_matrix = self.H.to_matrix(sparse=True)

        if self._initial_state is None:
            self._initial_state = Statevector.from_label("0" * self.n_qubits)

        # GHZ回路を事前計算
        for phase in [0, 1, 2, 3]:
            if phase not in self._ghz_operators:
                ghz_circuit = self.get_ghz_circuit(phase=phase)
                self._ghz_operators[phase] = Operator.from_circuit(ghz_circuit)

    def _prepare_eigen_decomposition(self):
        """固有値分解を事前計算（大きな時間ステップ用）"""
        if self._eigenvals is None or self._eigenvecs is None:
            print("Precomputing eigenvalue decomposition...")
            H_dense = self._hamiltonian_matrix.toarray()
            self._eigenvals, self._eigenvecs = np.linalg.eigh(H_dense)

    def exact_simulation_ultra_optimized(self, t, phase=0):
        """
        超最適化されたexact_simulation
        - 固有値分解を使用した高速計算
        """
        self._prepare_cached_objects()

        # 固有値分解を使用した高速計算
        if t > 0.5:  # 大きな時間ステップの場合
            self._prepare_eigen_decomposition()

            # exp(-iHt) = V exp(-iDt) V^†
            exp_eigenvals = np.exp(-1j * self._eigenvals * t)
            U = self._eigenvecs @ np.diag(exp_eigenvals) @ self._eigenvecs.conj().T
            U = scipy.sparse.csr_matrix(U)
        else:
            # 小さな時間ステップの場合は直接計算
            U = scipy.sparse.linalg.expm(-1j * self._hamiltonian_matrix * t)

        # 事前計算されたGHZ演算子を使用
        ghz_op = self._ghz_operators[0]
        ghz_op_with_phase = self._ghz_operators[phase]

        # 行列積の最適化
        U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data

        # 状態の進化
        final_state = self._initial_state.evolve(U_all)

        return final_state, U_all

    def compute_multiple_times_optimized(self, times, lambda_ref, n_qubits):
        """
        複数の時間ステップを一度に計算する超最適化版
        """
        self._prepare_cached_objects()
        self._prepare_eigen_decomposition()

        zero_state = "0" * n_qubits
        results = []

        # 固有値分解を使用
        for t in times:
            start = time.time()

            # 固有値分解を使用した高速計算
            exp_eigenvals = np.exp(-1j * self._eigenvals * t)
            U = self._eigenvecs @ np.diag(exp_eigenvals) @ self._eigenvecs.conj().T
            U = scipy.sparse.csr_matrix(U)

            # 各phaseに対して計算
            phase_results = []
            for phase in [0, 1, 2, 3]:
                ghz_op = self._ghz_operators[0]
                ghz_op_with_phase = self._ghz_operators[phase]

                U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data
                final_state = self._initial_state.evolve(U_all)

                prob = final_state.probabilities_dict().get(zero_state, 0)
                phase_results.append(prob)

            prob_phase0, prob_phase1, prob_phase2, prob_phase3 = phase_results

            # 内積計算
            inner_product = np.exp(-1j * lambda_ref * t) * (
                (prob_phase0 - prob_phase1) + 1j * (prob_phase2 - prob_phase3)
            )

            end = time.time()
            elapsed_time = end - start

            results.append(
                (
                    prob_phase0,
                    prob_phase1,
                    prob_phase2,
                    prob_phase3,
                    inner_product,
                    elapsed_time,
                )
            )

        return results


def compute_sample_optimized(args):
    """
    単一サンプルの全時間ステップを一度に計算
    """
    i, Js, times, n_qubits, lambda_ref = args

    start = time.time()

    # グラフとモデルを作成
    G = get_graph(n_qubits, Js)
    heisenberg = UltraOptimizedHeisenbergModel(n_qubits, G)

    # 全時間ステップを一度に計算
    results = heisenberg.compute_multiple_times_optimized(times, lambda_ref, n_qubits)

    # 結果を処理
    features_exact = []
    probs_phase0 = {}
    probs_phase1 = {}
    probs_phase2 = {}
    probs_phase3 = {}

    for k, (
        prob_phase0,
        prob_phase1,
        prob_phase2,
        prob_phase3,
        inner_product,
        elapsed_time,
    ) in enumerate(results):
        probs_phase0[f"f_{k}"] = prob_phase0
        probs_phase1[f"f_{k}"] = prob_phase1
        probs_phase2[f"f_{k}"] = prob_phase2
        probs_phase3[f"f_{k}"] = prob_phase3

        features_exact.append(inner_product.real)
        if k != 0:
            features_exact.append(inner_product.imag)

    end = time.time()
    total_elapsed_time = end - start

    return (
        i,
        features_exact,
        probs_phase0,
        probs_phase1,
        probs_phase2,
        probs_phase3,
        total_elapsed_time,
    )


if __name__ == "__main__":
    n_qubits = 12

    C = 3
    n_samples = 55
    n_shots = 1000

    if n_qubits <= 20:  # n_qubits <= 20
        threshold = 0.6

        # Load dataset (orient="records")
        if n_qubits == 20:  # For 20 qubits, use the 12-qubit dataset
            df_n_step = pd.read_json(
                f"results/trotter_step/12Q/threshold{threshold:.2f}/optimal_n_step.json",
                orient="records",
            )
        else:
            df_n_step = pd.read_json(
                f"results/trotter_step/{n_qubits}Q/threshold{threshold:.2f}/optimal_n_step.json",
                orient="records",
            )

        n_features = len(df_n_step)
        times = df_n_step["t"].values
        n_step_array = df_n_step["n_step"].values

    elif n_qubits <= 32:  # n_qubits <= 32
        threshold = None
        n_features = 12
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)

        if n_qubits == 32:
            max_n_step = 4
        else:
            max_n_step = 4  # デフォルト値
        n_step_array = np.linspace(1, max_n_step, n_features)
        n_step_array = [round(x) for x in n_step_array]

    else:  # n_qubits > 32
        raise ValueError(
            f"n_qubits: {n_qubits} is not supported. Please use n_qubits <= 32."
        )

    print(f"n_qubits: {n_qubits}")
    print(f"C: {C}")
    print(f"threshold: {threshold}")
    print(f"n_samples: {n_samples}")
    print(f"n_shots: {n_shots}")
    print(f"n_features: {n_features}")
    print(f"times: {times}")
    print(f"n_step_array: {n_step_array}")

    # Load dataset
    df_dataset = pd.read_json(
        f"results/dataset/{n_qubits}Q/dataset.json",
        orient="records",
    )
    all_Js = df_dataset["Js"].values
    all_expected_values = df_dataset["expected_value"].values
    n_samples = len(all_Js)

    data = []
    probs_phase0_exact = {}
    probs_phase1_exact = {}
    probs_phase2_exact = {}
    probs_phase3_exact = {}

    # 結果保存用のディレクトリを作成
    os.makedirs(f"results/fourier_feature_exact/{n_qubits}Q", exist_ok=True)

    # Initialize the save file
    with open(
        f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("")

    # サンプルごとの並列処理
    print(
        f"Using {min(cpu_count(), 4)} processes for sample-level parallel computation"
    )

    # サンプルごとの引数を準備
    sample_args = [
        (i, all_Js[i], times, n_qubits, np.sum(all_Js[i])) for i in range(n_samples)
    ]

    # 並列処理でサンプルを計算
    with ProcessPoolExecutor(max_workers=min(cpu_count(), 4)) as executor:
        # タスクを送信
        future_to_sample = {
            executor.submit(compute_sample_optimized, args): i
            for i, args in enumerate(sample_args)
        }

        # 結果を収集
        for future in as_completed(future_to_sample):
            sample_idx = future_to_sample[future]
            try:
                (
                    i,
                    features_exact,
                    probs_phase0,
                    probs_phase1,
                    probs_phase2,
                    probs_phase3,
                    total_elapsed_time,
                ) = future.result()

                # 結果を保存
                data.append([i, *features_exact, all_expected_values[i]])
                probs_phase0_exact[f"sample{i}"] = probs_phase0
                probs_phase1_exact[f"sample{i}"] = probs_phase1
                probs_phase2_exact[f"sample{i}"] = probs_phase2
                probs_phase3_exact[f"sample{i}"] = probs_phase3

                # 進捗を表示
                progress_report = f"Completed sample {i}/{n_samples}, elapsed time: {total_elapsed_time:.2f}[s]"
                print(progress_report)
                with open(
                    f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt",
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(progress_report + "\n")

                # メモリクリーンアップ
                gc.collect()

            except Exception as exc:
                print(f"Sample {sample_idx} generated an exception: {exc}")

    # Create column names for the DataFrame
    columns = []
    columns.append("sample_id")
    for k in range(n_features):
        columns.append(f"f_{k} Re")
        if k != 0:
            columns.append(f"f_{k} Im")
    columns.append("expected_value")

    # Convert to a DataFrame
    df_exact = pd.DataFrame(data, columns=columns)

    # Save the features
    path = f"results/fourier_feature_exact/{n_qubits}Q"
    df_exact.to_json(f"{path}/features.json", orient="records", indent=4)

    # Save the probabilities, for reference
    with open(f"{path}/probs_phase0.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase0_exact, f)

    with open(f"{path}/probs_phase1.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase1_exact, f)

    with open(f"{path}/probs_phase2.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase2_exact, f)

    with open(f"{path}/probs_phase3.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase3_exact, f)
