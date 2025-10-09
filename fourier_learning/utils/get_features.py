import numpy as np
import pandas as pd
import json
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

warnings.filterwarnings("ignore")


def _get_prob0(result, n_qubits):
    """
    Extract the probability of measuring all qubits in state |0> from the result object.
    Args:
        result: The result object from the quantum circuit execution.
        n_qubits: The number of qubits in the circuit.
    Returns:
        prob0: The probability of measuring all qubits in state |0>.
    """
    meas_counts = result.data.meas.get_counts()
    num_shots = result.data.meas.num_shots

    prob0 = meas_counts.get("0" * n_qubits, 0) / num_shots

    return prob0


def _process_sample(i, config, jobs):
    """
    Process a single sample to extract features and probabilities.
    Args:
        i: Sample index
        config: Configuration dictionary
        jobs: List of job objects
    Returns:
        tuple: (sample_data, probs_phase0, probs_phase1, probs_phase2, probs_phase3)
    """
    n_qubits = config["n_qubits"]
    n_features = config["n_features"]
    times = config["times"]
    all_expected_values = config["all_expected_values"]

    features = []
    probs_phase0 = {}
    probs_phase1 = {}
    probs_phase2 = {}
    probs_phase3 = {}

    lambda_ref = np.sum(config["all_Js"][i])

    for k in range(n_features):
        # Get results of each phase in a batch
        results_phase0 = jobs[i].result()[:n_features]
        results_phase1 = jobs[i].result()[n_features : 2 * n_features]
        results_phase2 = jobs[i].result()[2 * n_features : 3 * n_features]
        results_phase3 = jobs[i].result()[3 * n_features :]

        prob_phase0 = _get_prob0(results_phase0[k], n_qubits)
        prob_phase1 = _get_prob0(results_phase1[k], n_qubits)
        prob_phase2 = _get_prob0(results_phase2[k], n_qubits)
        prob_phase3 = _get_prob0(results_phase3[k], n_qubits)

        probs_phase0[f"f_{k}"] = prob_phase0
        probs_phase1[f"f_{k}"] = prob_phase1
        probs_phase2[f"f_{k}"] = prob_phase2
        probs_phase3[f"f_{k}"] = prob_phase3

        inner_product = np.exp(-1j * lambda_ref * times[k]) * (
            (prob_phase0 - prob_phase1) + 1j * (prob_phase2 - prob_phase3)
        )

        features.append(inner_product.real)
        if k != 0:
            features.append(inner_product.imag)

    sample_data = [i, *features, all_expected_values[i]]

    return sample_data, probs_phase0, probs_phase1, probs_phase2, probs_phase3


def get_features(config, jobs, save_path=None):
    """
    Post-process the results of the quantum circuits and extract the features.
    Args:
        config: A dictionary containing the configuration parameters.
        jobs: A list of job objects for the simulator.
        save_path: Optional path to save probability data. If provided, saves probs_phase*.json files.
    Returns:
        df: A DataFrame containing the extracted features.
    """
    n_samples = config["n_samples"]
    n_features = config["n_features"]

    # Initialize data structures
    data = [None] * n_samples  # Pre-allocate list to maintain order
    probs_phase0 = [None] * n_samples  # Pre-allocate list to maintain order
    probs_phase1 = [None] * n_samples  # Pre-allocate list to maintain order
    probs_phase2 = [None] * n_samples  # Pre-allocate list to maintain order
    probs_phase3 = [None] * n_samples  # Pre-allocate list to maintain order

    # Process samples in parallel
    with ThreadPoolExecutor(max_workers=None) as executor:
        # Submit all tasks
        future_to_index = {
            executor.submit(_process_sample, i, config, jobs): i
            for i in range(n_samples)
        }

        # Collect results as they complete
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            try:
                (
                    sample_data,
                    sample_probs_phase0,
                    sample_probs_phase1,
                    sample_probs_phase2,
                    sample_probs_phase3,
                ) = future.result()

                # Store data in correct order
                data[i] = sample_data

                # Store probabilities in correct order
                probs_phase0[i] = sample_probs_phase0
                probs_phase1[i] = sample_probs_phase1
                probs_phase2[i] = sample_probs_phase2
                probs_phase3[i] = sample_probs_phase3

                print(f"Post-processing sample {i}/{n_samples} completed")

            except Exception as exc:
                print(f"Sample {i} generated an exception: {exc}")
                raise exc

    # Create column names for the DataFrame
    columns = []
    columns.append("sample_id")
    for k in range(n_features):
        columns.append(f"f_{k} Re")
        if k != 0:
            columns.append(f"f_{k} Im")
    columns.append("expected_value")

    # Convert to a DataFrame
    df = pd.DataFrame(data, columns=columns)

    # Save probability data if save_path is provided
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

        # Convert lists to dictionaries with sample_id keys for JSON serialization
        probs_phase0_dict = {f"sample{i}": probs_phase0[i] for i in range(n_samples)}
        probs_phase1_dict = {f"sample{i}": probs_phase1[i] for i in range(n_samples)}
        probs_phase2_dict = {f"sample{i}": probs_phase2[i] for i in range(n_samples)}
        probs_phase3_dict = {f"sample{i}": probs_phase3[i] for i in range(n_samples)}

        with open(f"{save_path}/probs_phase0.json", "w", encoding="utf-8") as f:
            json.dump(probs_phase0_dict, f, indent=4)
        with open(f"{save_path}/probs_phase1.json", "w", encoding="utf-8") as f:
            json.dump(probs_phase1_dict, f, indent=4)
        with open(f"{save_path}/probs_phase2.json", "w", encoding="utf-8") as f:
            json.dump(probs_phase2_dict, f, indent=4)
        with open(f"{save_path}/probs_phase3.json", "w", encoding="utf-8") as f:
            json.dump(probs_phase3_dict, f, indent=4)

    return df
