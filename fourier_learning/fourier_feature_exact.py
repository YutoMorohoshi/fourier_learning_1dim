import numpy as np
import sys
import os
import json
import time
import pandas as pd
from multiprocessing import Pool, cpu_count
from functools import partial

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.append(os.path.join(project_root, "fourier_learning"))

from utils.heisenberg import (
    get_graph,
    HeisenbergModel,
)
from utils.setup_backend import setup_backend

import warnings

warnings.filterwarnings("ignore")


def compute_fourier_feature_for_time(args):
    """
    単一の時間ステップでのFourier feature計算を行うワーカー関数

    Args:
        args: (k, times[k], heisenberg, n_qubits, lambda_ref) のタプル

    Returns:
        tuple: (k, prob_phase0, prob_phase1, prob_phase2, prob_phase3, inner_product, elapsed_time)
    """
    k, time_val, heisenberg, n_qubits, lambda_ref = args

    start = time.time()
    final_state_phase0 = heisenberg.exact_simulation(time_val, phase=0)[0]
    final_state_phase1 = heisenberg.exact_simulation(time_val, phase=1)[0]
    final_state_phase2 = heisenberg.exact_simulation(time_val, phase=2)[0]
    final_state_phase3 = heisenberg.exact_simulation(time_val, phase=3)[0]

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


if __name__ == "__main__":
    # density matrix simulator
    backend_qpu, backend_dm_noiseless, backend_dm_noisy = setup_backend(
        qpu_name="ibm_kobe", method="density_matrix"
    )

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

        # Note that K = n_features-1.
        # n_features counts only the number of real features, also the one of t=0, i.e., constant term.
        # The number of all features, including imaginary numbers, is 2K+1.
        n_features = len(df_n_step)

        times = df_n_step["t"].values
        n_step_array = df_n_step["n_step"].values

    elif n_qubits <= 32:  # n_qubits <= 32
        threshold = None
        n_features = 12
        # Generate n_features points at intervals of np.pi/C
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)

        # If n_qubits > 20, n_step takes integer values from 1 to max_n_step.
        if n_qubits == 32:
            max_n_step = 4
        # Generate n_features equally spaced numbers from 1 to max_n_step
        n_step_array = np.linspace(1, max_n_step, n_features)
        # Round each element to the nearest integer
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

    # Load dataset (orient="records")
    df_dataset = pd.read_json(
        f"results/dataset/{n_qubits}Q/dataset.json",
        orient="records",
    )
    all_Js = df_dataset["Js"].values
    all_expected_values = df_dataset["expected_value"].values
    n_samples = len(all_Js)
    # display(df_dataset)

    data = []
    probs_phase0_exact = {}
    probs_phase1_exact = {}
    probs_phase2_exact = {}
    probs_phase3_exact = {}

    # 結果保存用のディレクトリを作成（存在しない場合）
    os.makedirs(f"results/fourier_feature_exact/{n_qubits}Q", exist_ok=True)

    # Initialize the save file
    with open(f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt", "w") as f:
        f.write("")  # clear the file

    for i in range(n_samples):
        start = time.time()

        # Show progress and save file
        progress_report = f"Calculating features for sample {i}/{n_samples}"
        print(progress_report)
        with open(
            f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt", "a"
        ) as f:
            f.write(progress_report + "\n")

        Js = all_Js[i]
        G = get_graph(n_qubits, Js)
        heisenberg = HeisenbergModel(n_qubits, G)

        lambda_ref = np.sum(Js)  # Reference eigenvalue.
        features_exact = []

        probs_phase0_exact[f"sample{i}"] = {}
        probs_phase1_exact[f"sample{i}"] = {}
        probs_phase2_exact[f"sample{i}"] = {}
        probs_phase3_exact[f"sample{i}"] = {}

        # Compute the Fourier features for different times using parallel processing
        # 並列処理のための引数を準備
        args_list = [
            (k, times[k], heisenberg, n_qubits, lambda_ref) for k in range(n_features)
        ]

        # 利用可能なCPUコア数を取得（最大8コアに制限）
        n_processes = min(cpu_count(), 8)
        print(f"Using {n_processes} processes for parallel computation")

        # 並列処理でFourier featuresを計算
        with Pool(processes=n_processes) as pool:
            results = pool.map(compute_fourier_feature_for_time, args_list)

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
                f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt", "a"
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
    path = f"results/fourier_feature_exact/{n_qubits}Q"
    df_exact.to_json(f"{path}/features.json", orient="records", indent=4)

    # Save the probabilities, for reference
    with open(f"{path}/probs_phase0.json", "w") as f:
        json.dump(probs_phase0_exact, f)

    with open(f"{path}/probs_phase1.json", "w") as f:
        json.dump(probs_phase1_exact, f)

    with open(f"{path}/probs_phase2.json", "w") as f:
        json.dump(probs_phase2_exact, f)

    with open(f"{path}/probs_phase3.json", "w") as f:
        json.dump(probs_phase3_exact, f)
