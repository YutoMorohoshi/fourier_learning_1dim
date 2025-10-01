import numpy as np
import pandas as pd
import json
import warnings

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


def get_features(config, jobs):
    """
    Post-process the results of the quantum circuits and extract the features.
    Args:
        config: A dictionary containing the configuration parameters.
        jobs: A list of job objects for the simulator.
    Returns:
        df: A DataFrame containing the extracted features.
    """
    data = []
    probs_phase0 = {}
    probs_phase1 = {}
    probs_phase2 = {}
    probs_phase3 = {}

    n_qubits = config["n_qubits"]
    n_samples = config["n_samples"]
    n_features = config["n_features"]
    times = config["times"]
    backend = config["backend"]
    all_expected_values = config["all_expected_values"]

    # Whether the backend is a simulator or not
    is_sim = True if "aer_simulator" in backend.name else False

    # Whether the backend is noisy simulator or not
    is_sim_noisy = True if backend.options.noise_model else False

    for i in range(n_samples):
        print(f"Post-processing sample {i}/{n_samples}")
        features = []
        probs_phase0[f"sample{i}"] = {}
        probs_phase1[f"sample{i}"] = {}
        probs_phase2[f"sample{i}"] = {}
        probs_phase3[f"sample{i}"] = {}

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

            probs_phase0[f"sample{i}"][f"f_{k}"] = prob_phase0
            probs_phase1[f"sample{i}"][f"f_{k}"] = prob_phase1
            probs_phase2[f"sample{i}"][f"f_{k}"] = prob_phase2
            probs_phase3[f"sample{i}"][f"f_{k}"] = prob_phase3

            inner_product = np.exp(-1j * lambda_ref * times[k]) * (
                (prob_phase0 - prob_phase1) + 1j * (prob_phase2 - prob_phase3)
            )

            features.append(inner_product.real)
            if k != 0:
                features.append(inner_product.imag)
        data.append([i, *features, all_expected_values[i]])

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

    # Add probability data for each sample
    df["probs_phase0"] = [probs_phase0[f"sample{i}"] for i in range(n_samples)]
    df["probs_phase1"] = [probs_phase1[f"sample{i}"] for i in range(n_samples)]
    df["probs_phase2"] = [probs_phase2[f"sample{i}"] for i in range(n_samples)]
    df["probs_phase3"] = [probs_phase3[f"sample{i}"] for i in range(n_samples)]

    return df
