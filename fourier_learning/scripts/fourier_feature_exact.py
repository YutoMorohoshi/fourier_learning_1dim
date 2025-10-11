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

# from multiprocessing import Pool, cpu_count  # Parallel processing is not used
import argparse
from qiskit.quantum_info import Statevector, Operator

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from utils.hamil import HeisenbergModel, get_1dim_graph, get_2dim_graph
from utils.get_config import get_config
from utils.circuit.get_1dim_ghz_circuit import get_1dim_ghz_circuit

import warnings

warnings.filterwarnings("ignore")


def compute_fourier_feature_for_time(args):
    """
    単一の時間ステップでのFourier feature計算を行うワーカー関数

    Args:
        args: (k, times[k], heisenberg, n_qubits, lambda_ref, G, dim) のタプル

    Returns:
        tuple: (k, prob_phase0, prob_phase1, prob_phase2, prob_phase3, inner_product, elapsed_time)
    """
    k, time_val, H, n_qubits, lambda_ref, G, dim = args

    start = time.time()
    final_state_phase0 = exact_simulation(n_qubits, H, time_val, phase=0, dim=dim, G=G)[
        0
    ]
    final_state_phase1 = exact_simulation(n_qubits, H, time_val, phase=1, dim=dim, G=G)[
        0
    ]
    final_state_phase2 = exact_simulation(n_qubits, H, time_val, phase=2, dim=dim, G=G)[
        0
    ]
    final_state_phase3 = exact_simulation(n_qubits, H, time_val, phase=3, dim=dim, G=G)[
        0
    ]

    # If "00...00" is not present, the probability is 0.
    prob_phase0 = final_state_phase0.probabilities_dict().get("0" * n_qubits, 0)
    prob_phase1 = final_state_phase1.probabilities_dict().get("0" * n_qubits, 0)
    prob_phase2 = final_state_phase2.probabilities_dict().get("0" * n_qubits, 0)
    prob_phase3 = final_state_phase3.probabilities_dict().get("0" * n_qubits, 0)

    inner_product = np.exp(-1j * lambda_ref * time_val) * (
        (prob_phase0 - prob_phase1) + 1j * (prob_phase2 - prob_phase3)
    )

    end = time.time()
    elapsed_time = end - start

    return (
        k,
        prob_phase0,
        prob_phase1,
        prob_phase2,
        prob_phase3,
        inner_product,
        elapsed_time,
    )


def exact_simulation(n_qubits, H, t, phase=0, dim=1, G=None):
    """
    Compute the exact evolution of the Heisenberg model using the GHZ state.
    'Exact' means that we compute the matrix exponential of the Hamiltonian, not Trotterized.
    Args:
        n_qubits: int
        H: SparsePauliOp
        t: float
        phase: int
        dim: int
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
    ghz_circuit = get_1dim_ghz_circuit(n_qubits, phase=0, dim=dim, G=G)
    ghz_op = Operator.from_circuit(ghz_circuit)

    ghz_circuit_with_phase = get_1dim_ghz_circuit(n_qubits, phase=phase, dim=dim, G=G)
    ghz_op_with_phase = Operator.from_circuit(ghz_circuit_with_phase)

    # より効率的な行列乗算
    U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data

    # initial_state is big endian, but when using evolve(), we don't need to reverse the qubits
    final_state = initial_state.evolve(U_all)

    return final_state, U_all


def compute_fourier_feature_for_time_cached(
    k, time_val, U, n_qubits, lambda_ref, G, dim
):
    """
    Compute Fourier feature for a specific time using pre-computed matrix exponential.
    Args:
        k: int, feature index
        time_val: float, time value
        U: numpy.ndarray, pre-computed matrix exponential
        n_qubits: int
        lambda_ref: float
        G: networkx.Graph
        dim: int
    Returns:
        tuple: (k, prob_phase0, prob_phase1, prob_phase2, prob_phase3, inner_product, elapsed_time)
    """
    start = time.time()

    initial_state = Statevector.from_label("0" * n_qubits)

    # GHZ回路を構築
    ghz_circuit = get_1dim_ghz_circuit(n_qubits, phase=0, dim=dim, G=G)
    ghz_op = Operator.from_circuit(ghz_circuit)

    # 各フェーズでの計算
    phases = [0, 1, 2, 3]
    final_states = []

    for phase in phases:
        ghz_circuit_with_phase = get_1dim_ghz_circuit(
            n_qubits, phase=phase, dim=dim, G=G
        )
        ghz_op_with_phase = Operator.from_circuit(ghz_circuit_with_phase)

        U_all = ghz_op_with_phase.adjoint().data @ U @ ghz_op.data
        final_state = initial_state.evolve(U_all)
        final_states.append(final_state)

    # 確率を計算
    prob_phase0 = abs(final_states[0].data[0]) ** 2
    prob_phase1 = abs(final_states[1].data[0]) ** 2
    prob_phase2 = abs(final_states[2].data[0]) ** 2
    prob_phase3 = abs(final_states[3].data[0]) ** 2

    # 内積を計算
    inner_product = final_states[0].inner(final_states[1])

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    parser.add_argument("--dim", type=int, default=1, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    dim = args.dim

    # Get configuration using the common function
    config = get_config(n_qubits, dim)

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
    results_path = f"results/fourier_feature_exact/{n_qubits}Q/{dim}dim"
    os.makedirs(results_path, exist_ok=True)

    # Initialize the save file
    with open(
        f"{results_path}/temp_progress.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("")  # clear the file

    for i in range(n_samples):
        start = time.time()

        # Show progress and save file
        progress_report = f"Calculating features for sample {i}/{n_samples}"
        print(progress_report)
        with open(
            f"{results_path}/temp_progress.txt",
            "a",
            encoding="utf-8",
        ) as f:
            f.write(progress_report + "\n")

        Js = all_Js[i]
        heisenberg = HeisenbergModel(n_qubits=n_qubits, Js=Js, dim=dim)
        H = heisenberg.hamil
        if dim == 1:
            G = get_1dim_graph(n_qubits, Js)
        elif dim == 2:
            G = get_2dim_graph(n_qubits, Js)

        lambda_ref = np.sum(Js)  # Reference eigenvalue.
        features_exact = []

        probs_phase0_exact[f"sample{i}"] = {}
        probs_phase1_exact[f"sample{i}"] = {}
        probs_phase2_exact[f"sample{i}"] = {}
        probs_phase3_exact[f"sample{i}"] = {}

        # Compute the Fourier features for different times using parallel processing
        # 並列処理のための引数を準備
        args_list = [
            (k, times[k], H, n_qubits, lambda_ref, G, dim) for k in range(n_features)
        ]

        # ハミルトニアンの行列指数を事前計算してキャッシュ
        print("Pre-computing Hamiltonian matrix exponentials...")
        H_matrix = H.to_matrix(sparse=True)
        U_cache = {}
        for k in range(n_features):
            t = times[k]
            print(f"Computing exp(-iH*t) for t={t:.3f} (k={k})")
            U_cache[k] = scipy.sparse.linalg.expm(-1j * H_matrix * t)

        # シーケンシャル処理でFourier featuresを計算
        print("Computing Fourier features sequentially...")
        results = []
        for idx, args in enumerate(args_list):
            k, time_val, _, n_qubits, lambda_ref, G, dim = args
            print(f"Processing feature {idx+1}/{len(args_list)} (k={k})")
            # キャッシュされた行列指数を使用
            result = compute_fourier_feature_for_time_cached(
                k, time_val, U_cache[k], n_qubits, lambda_ref, G, dim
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
            elapsed_time,
        ) in results:
            probs_phase0_exact[f"sample{i}"][f"f_{k}"] = prob_phase0
            probs_phase1_exact[f"sample{i}"][f"f_{k}"] = prob_phase1
            probs_phase2_exact[f"sample{i}"][f"f_{k}"] = prob_phase2
            probs_phase3_exact[f"sample{i}"][f"f_{k}"] = prob_phase3

            features_exact.append(inner_product.real)
            if k != 0:
                features_exact.append(inner_product.imag)

            # Show progress and save file
            progress_report = f"Time: {times[k]:.3f}, Feature: {k}, Elapsed time: {elapsed_time:.2f}[s]"
            print(progress_report)
            with open(
                f"{results_path}/temp_progress.txt",
                "a",
                encoding="utf-8",
            ) as f:
                f.write(progress_report + "\n")
        data.append([i, *features_exact, all_expected_values[i]])
        print()

        end = time.time()
        elapsed_time = end - start
        print(f"Total elapsed time: {elapsed_time:.2f}[s]")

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
    # display(df_exact)

    # Save the features
    df_exact.to_json(f"{results_path}/features.json", orient="records", indent=4)

    # Save the probabilities, for reference
    with open(f"{results_path}/probs_phase0.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase0_exact, f)

    with open(f"{results_path}/probs_phase1.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase1_exact, f)

    with open(f"{results_path}/probs_phase2.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase2_exact, f)

    with open(f"{results_path}/probs_phase3.json", "w", encoding="utf-8") as f:
        json.dump(probs_phase3_exact, f)
