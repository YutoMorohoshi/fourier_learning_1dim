import numpy as np
import sys
import os
import json
import time
import pandas as pd
from multiprocessing import Pool, cpu_count
import argparse

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.append(os.path.join(project_root, "fourier_learning"))

from utils.heisenberg import (
    get_graph,
    HeisenbergModel,
)
from utils.get_config import get_config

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
    # display(df_dataset)

    data = []
    probs_phase0_exact = {}
    probs_phase1_exact = {}
    probs_phase2_exact = {}
    probs_phase3_exact = {}

    # 結果保存用のディレクトリを作成（存在しない場合）
    os.makedirs(f"results/fourier_feature_exact/{n_qubits}Q", exist_ok=True)

    # Initialize the save file
    with open(
        f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt",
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
            f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt",
            "a",
            encoding="utf-8",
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
                f"results/fourier_feature_exact/{n_qubits}Q/temp_progress.txt",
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
