"""
Exact simulation of the Fourier feature.
'Exact' means that we compute the matrix exponential of the Hamiltonian, not Trotterized.
注意：このスクリプトは 12 量子ビットの場合でも非常に時間がかかるためテストされていません。
"""

import numpy as np
import scipy
import sys
import os
import json
import time
import pandas as pd

from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from qiskit.quantum_info import Statevector, Operator

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from utils.hamil import HeisenbergModel, get_1dim_graph
from utils.get_config import get_config
from utils.circuit.get_1dim_ghz_circuit import get_1dim_ghz_circuit

import warnings

warnings.filterwarnings("ignore")


def exact_simulation(n_qubits, H, t, phase=0, G=None):
    """
    Compute the exact evolution of the Heisenberg model using the GHZ state.
    'Exact' means that we compute the matrix exponential of the Hamiltonian, not Trotterized.
    Args:
        n_qubits: int
        H: SparsePauliOp
        t: float
        phase: int
        G: networkx.Graph
    Returns:
        final_state: Statevector
        U_all: numpy.ndarray
    """
    initial_state = Statevector.from_label("0" * n_qubits)

    # より効率的な行列指数計算を使用
    # スパース行列の指数関数を直接計算
    H_matrix = H.to_matrix(sparse=True)
    U = scipy.sparse.linalg.expm(-1j * H_matrix * t)

    # より効率的な方法でGHZ回路を構築
    ghz_circuit = get_1dim_ghz_circuit(n_qubits, phase=0, G=G)
    ghz_op = Operator.from_circuit(ghz_circuit)

    ghz_circuit_with_phase = get_1dim_ghz_circuit(n_qubits, phase=phase, G=G)
    ghz_op_with_phase = Operator.from_circuit(ghz_circuit_with_phase)

    # より効率的な行列乗算
    U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data

    # initial_state is big endian, but when using evolve(), we don't need to reverse the qubits
    final_state = initial_state.evolve(U_all)

    return final_state, U_all


def compute_fourier_feature_for_time(
    k, time_val, H, n_qubits, lambda_ref, G
):
    """
    Compute Fourier feature for a specific time.
    Matrix exponential is computed on-demand for memory efficiency.
    Args:
        k: int, feature index
        time_val: float, time value
        H: SparsePauliOp, Hamiltonian
        n_qubits: int
        lambda_ref: float
        G: networkx.Graph
    Returns:
        tuple: (k, prob_phase0, prob_phase1, prob_phase2, prob_phase3, inner_product, elapsed_time)
    """
    start = time.time()

    initial_state = Statevector.from_label("0" * n_qubits)

    # ハミルトニアンの行列指数を計算（メモリ効率のため、必要な時に計算）
    H_matrix = H.to_matrix(sparse=True)
    U = scipy.sparse.linalg.expm(-1j * H_matrix * time_val)

    # GHZ回路を構築
    ghz_circuit = get_1dim_ghz_circuit(n_qubits, phase=0, G=G)
    ghz_op = Operator.from_circuit(ghz_circuit)

    # 各フェーズでの計算
    phases = [0, 1, 2, 3]
    final_states = []

    for phase in phases:
        ghz_circuit_with_phase = get_1dim_ghz_circuit(n_qubits, phase=phase, G=G)
        ghz_op_with_phase = Operator.from_circuit(ghz_circuit_with_phase)

        U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data
        final_state = initial_state.evolve(U_all)
        final_states.append(final_state)
        
        # メモリを解放するため、使用後すぐにU_allを削除
        del U_all

    # 確率を計算
    prob_phase0 = abs(final_states[0].data[0]) ** 2
    prob_phase1 = abs(final_states[1].data[0]) ** 2
    prob_phase2 = abs(final_states[2].data[0]) ** 2
    prob_phase3 = abs(final_states[3].data[0]) ** 2

    # 内積を計算（get_features.pyと同じ計算式を使用）
    inner_product = np.exp(-1j * lambda_ref * time_val) * (
        (prob_phase0 - prob_phase1) + 1j * (prob_phase2 - prob_phase3)
    )

    # メモリを解放
    del U, final_states

    elapsed_time = time.time() - start

    return (
        k,
        prob_phase0,
        prob_phase1,
        prob_phase2,
        prob_phase3,
        inner_product,
        elapsed_time,
    )


def process_sample(args):
    """
    単一サンプルの処理を実行する関数（並列化用）
    Args:
        args: tuple (i, n_qubits, Js, times, n_features, all_expected_values, results_path)
    Returns:
        tuple: (i, features_exact, probs_dict, elapsed_time)
    """
    (
        i,
        n_qubits,
        Js,
        times,
        n_features,
        expected_value,
        results_path,
    ) = args

    start = time.time()

    # ハミルトニアンの構築
    heisenberg = HeisenbergModel(n_qubits=n_qubits, Js=Js)
    H = heisenberg.hamil
    G = get_1dim_graph(n_qubits, Js)

    lambda_ref = np.sum(Js)  # Reference eigenvalue.
    features_exact = []

    probs_dict = {
        "phase0": {},
        "phase1": {},
        "phase2": {},
        "phase3": {},
    }

    # シーケンシャル処理でFourier featuresを計算
    # メモリ効率のため、各時間に対して必要な時に行列指数を計算
    results = []
    for k in range(n_features):
        time_val = times[k]
        # 必要な時に行列指数を計算（キャッシュしない）
        result = compute_fourier_feature_for_time(
            k, time_val, H, n_qubits, lambda_ref, G
        )
        results.append(result)

    # 結果をソートして処理（kの順序で）
    results.sort(key=lambda x: x[0])

    # 結果を処理してfeatures_exactとprobabilitiesを構築
    for (
        k,
        prob_phase0,
        prob_phase1,
        prob_phase2,
        prob_phase3,
        inner_product,
        _,
    ) in results:
        probs_dict["phase0"][f"f_{k}"] = prob_phase0
        probs_dict["phase1"][f"f_{k}"] = prob_phase1
        probs_dict["phase2"][f"f_{k}"] = prob_phase2
        probs_dict["phase3"][f"f_{k}"] = prob_phase3

        features_exact.append(inner_product.real)
        if k != 0:
            features_exact.append(inner_product.imag)

    elapsed_time = time.time() - start

    return (i, features_exact, probs_dict, expected_value, elapsed_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits

    # Get configuration using the common function
    config = get_config(n_qubits)

    # Extract values from config
    n_samples = config["n_samples"]
    n_features = config["n_features"]
    times = config["times"]
    all_Js = config["all_Js"]
    all_expected_values = config["all_expected_values"]

    data = []
    probs_phase0_exact = {}
    probs_phase1_exact = {}
    probs_phase2_exact = {}
    probs_phase3_exact = {}

    # 結果保存用のディレクトリを作成（存在しない場合）
    results_path = f"results/exact/{n_qubits}Q"
    os.makedirs(results_path, exist_ok=True)

    # Initialize the save file
    with open(
        f"{results_path}/temp_progress.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("")  # clear the file

    # 並列処理のための引数を準備
    process_args = [
        (
            i,
            n_qubits,
            all_Js[i],
            times,
            n_features,
            all_expected_values[i],
            results_path,
        )
        for i in range(n_samples)
    ]

    # 並列処理でサンプルを処理
    # n_workers = min(cpu_count(), n_samples)
    n_workers = 5
    print(f"Processing {n_samples} samples in parallel using {n_workers} workers...")

    # 結果を格納する辞書（順序を保持するため）
    sample_results = {}

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # 全てのタスクを送信
        future_to_sample = {
            executor.submit(process_sample, args): args[0]
            for args in process_args
        }

        # 完了したタスクから順に処理
        completed = 0
        for future in as_completed(future_to_sample):
            sample_id = future_to_sample[future]
            try:
                i, features_exact, probs_dict, expected_value, elapsed_time = (
                    future.result()
                )
                sample_results[i] = (
                    features_exact,
                    probs_dict,
                    expected_value,
                    elapsed_time,
                )
                completed += 1

                # プログレスレポート
                progress_report = (
                    f"Completed sample {i}/{n_samples} "
                    f"({completed}/{n_samples} total, "
                    f"elapsed: {elapsed_time:.2f}[s])"
                )
                print(progress_report)
                with open(
                    f"{results_path}/temp_progress.txt",
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(progress_report + "\n")
            except Exception as exc:
                print(f"Sample {sample_id} generated an exception: {exc}")
                with open(
                    f"{results_path}/temp_progress.txt",
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(f"Sample {sample_id} generated an exception: {exc}\n")

    # 結果を順序通りに整理
    for i in range(n_samples):
        features_exact, probs_dict, expected_value, _ = sample_results[i]

        probs_phase0_exact[f"sample{i}"] = probs_dict["phase0"]
        probs_phase1_exact[f"sample{i}"] = probs_dict["phase1"]
        probs_phase2_exact[f"sample{i}"] = probs_dict["phase2"]
        probs_phase3_exact[f"sample{i}"] = probs_dict["phase3"]

        data.append([i, *features_exact, expected_value])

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
    df_exact.to_json(f"{results_path}/features.json", orient="records", indent=4)

    # Save the probabilities, for reference
    with open(f"{results_path}/probs_phase0.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase0_exact, f, indent=4)

    with open(f"{results_path}/probs_phase1.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase1_exact, f, indent=4)

    with open(f"{results_path}/probs_phase2.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase2_exact, f, indent=4)

    with open(f"{results_path}/probs_phase3.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase3_exact, f, indent=4)