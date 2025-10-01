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
from utils.run_job import run_job
from utils.get_features import get_features

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    # density matrix simulator
    backend_qpu, backend_dm_noiseless, backend_dm_noisy = setup_backend(
        qpu_name="ibm_kobe", method="density_matrix"
    )

    # matrix product state simulator
    backend_qpu, backend_mps_noiseless, backend_mps_noisy = setup_backend(
        qpu_name="ibm_kobe", method="matrix_product_state"
    )

    n_qubits = 12

    C = 3
    n_samples = 55
    n_shots = 1000

    if n_qubits <= 20:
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

    else:  # n_qubits > 20
        threshold = None
        n_features = 12
        # Generate n_features points at intervals of np.pi/C
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)

        # If n_qubits > 20, n_step takes integer values from 1 to max_n_step.
        if n_qubits == 32:
            max_n_step = 4
        elif n_qubits == 40:
            max_n_step = 5
        # Generate n_features equally spaced numbers from 1 to max_n_step
        n_step_array = np.linspace(1, max_n_step, n_features)
        # Round each element to the nearest integer
        n_step_array = [round(x) for x in n_step_array]

    print(f"n_qubits: {n_qubits}")
    print(f"C: {C}")
    print(f"threshold: {threshold}")
    print(f"n_samples: {n_samples}")
    print(f"n_shots: {n_shots}")
    print(f"n_features: {n_features}")
    print(f"times: {times}")
    print(f"n_step_array: {n_step_array}")

    # Path for saving the features
    path = f"results/fourier_feature_sim_noiseless/{n_qubits}Q"

    # Load dataset (orient="records")
    df_dataset = pd.read_json(
        f"results/dataset/{n_qubits}Q/dataset.json",
        orient="records",
    )
    all_Js = df_dataset["Js"].values
    all_expected_values = df_dataset["expected_value"].values
    n_samples = len(all_Js)

    # Calculate Fourier feature
    config = {
        "n_qubits": n_qubits,
        "n_samples": n_samples,
        "n_shots": n_shots,
        "n_features": n_features,
        "times": times,
        "all_Js": all_Js,
        "n_step_array": n_step_array,
        "backend": backend_mps_noiseless,  # This is important!!
        "all_expected_values": all_expected_values,
    }

    # For simulator, we need job instances instead of job ids
    # progress is saved to results/fourier_feature_sim_noiseless/temp_progress.txt
    _, jobs, _ = run_job(config, backend_qpu, sim_type="noiseless")

    features_df = get_features(config, jobs)

    # Save the DataFrame
    features_df.to_json(f"{path}/features.json", orient="records", indent=4)

    # Save probabilities (for reference)
    # Convert the probability data to the correct format
    probs_phase0_dict = {}
    probs_phase1_dict = {}
    probs_phase2_dict = {}
    probs_phase3_dict = {}

    for i in range(n_samples):
        probs_phase0_dict[f"sample{i}"] = features_df.iloc[i]["probs_phase0"]
        probs_phase1_dict[f"sample{i}"] = features_df.iloc[i]["probs_phase1"]
        probs_phase2_dict[f"sample{i}"] = features_df.iloc[i]["probs_phase2"]
        probs_phase3_dict[f"sample{i}"] = features_df.iloc[i]["probs_phase3"]

    with open(f"{path}/probs_phase0.json", "w") as f:
        json.dump(probs_phase0_dict, f, indent=4)
    with open(f"{path}/probs_phase1.json", "w") as f:
        json.dump(probs_phase1_dict, f, indent=4)
    with open(f"{path}/probs_phase2.json", "w") as f:
        json.dump(probs_phase2_dict, f, indent=4)
    with open(f"{path}/probs_phase3.json", "w") as f:
        json.dump(probs_phase3_dict, f, indent=4)
