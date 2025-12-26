import itertools
import json
import math
import pandas as pd
from utils.get_config import get_chain_searched_at


def get_prob0(result, n_qubits):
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


def extract_probs(probs_dict):
    """
    Extracts the probabilities from the given dictionaries.
    Args:
        probs_dict: A dictionary containing the probabilities from the simulator.
    Returns:
        A list of probabilities extracted from the dictionaries.
    """
    probs_extracted = []

    for probs in probs_dict.values():
        # Handle different key formats: "sample0" vs "0"
        # Check if probs is a dictionary with valid values
        if isinstance(probs, dict):
            valid_probs = [
                v
                for v in probs.values()
                if not (isinstance(v, float) and math.isnan(v))
            ]
            if valid_probs:
                probs_extracted.append(valid_probs)

    return list(itertools.chain.from_iterable(probs_extracted))


def get_probs(n_qubits, sim_type, error_type=None, p_error=None, is_DataFrame=False):
    chain_searched_at = get_chain_searched_at(n_qubits)
    if sim_type == "noisy":
        results_path = f"results/noisy/{n_qubits}Q/{error_type}/{p_error}/"
    elif sim_type == "noiseless":
        results_path = f"results/noiseless/{n_qubits}Q/"
    elif sim_type == "qpu":
        results_path = f"results/qpu/{n_qubits}Q/{chain_searched_at}/"
    elif sim_type == "exact":
        results_path = f"results/exact/{n_qubits}Q/"
    else:
        raise ValueError(f"Invalid sim_type: {sim_type}")

    with open(results_path + "probs_phase0.json", "r") as f:
        probs_phase0 = json.load(f)
    with open(results_path + "probs_phase1.json", "r") as f:
        probs_phase1 = json.load(f)
    with open(results_path + "probs_phase2.json", "r") as f:
        probs_phase2 = json.load(f)
    with open(results_path + "probs_phase3.json", "r") as f:
        probs_phase3 = json.load(f)

    if is_DataFrame:
        probs_phase0 = pd.DataFrame(probs_phase0).T  # [n_samples, n_features]
        probs_phase1 = pd.DataFrame(probs_phase1).T
        probs_phase2 = pd.DataFrame(probs_phase2).T
        probs_phase3 = pd.DataFrame(probs_phase3).T
    else:
        probs_phase0 = extract_probs(probs_phase0)
        probs_phase1 = extract_probs(probs_phase1)
        probs_phase2 = extract_probs(probs_phase2)
        probs_phase3 = extract_probs(probs_phase3)

    return probs_phase0, probs_phase1, probs_phase2, probs_phase3
