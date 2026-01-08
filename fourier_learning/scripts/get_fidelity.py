import sys
import os
import argparse
import json
import warnings

from networkx import house_graph
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

from utils.setup_backend import setup_backend
from utils.get_config import get_config, get_chain_searched_at, get_p_error_list
from utils.circuit.get_circuit import get_circuit
from utils.hamil import get_1dim_graph
from qiskit.quantum_info import DensityMatrix, state_fidelity
from qiskit import transpile

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    parser.add_argument(
        "--error_type", type=str, default=None, choices=["2q", "meas"], required=True
    )
    parser.add_argument(
        "--fidelities_dummy", type=float, default=0.5, required=False
    )
    args = parser.parse_args()
    n_qubits = args.n_qubits
    fidelities_dummy = args.fidelities_dummy
    chain_searched_at = get_chain_searched_at(n_qubits)
    print(f"Using dataset created at: {chain_searched_at}")

    error_type = args.error_type
    print(f"error_type: {error_type}")

    # Get config
    config = get_config(n_qubits)
    n_shots = config["n_shots"]
    n_features = config["n_features"]
    times = config["times"]
    all_Js = config["all_Js"]
    n_step_array = config["n_step_array"]

    # Use the first graph info for fidelity calculation
    Js = all_Js[0]
    G = get_1dim_graph(n_qubits, Js)

    backend_qpu, backend_sim_noiseless = setup_backend(
        qpu_name="ibm_kobe",
        error_type=None,
        p_error=None,
    )

    # load weights
    weights_path = f"results/weights/weights.json"
    with open(weights_path, "r") as f:
        weights = json.load(f)
    weights_df = pd.DataFrame(weights)
    weights_df = weights_df[weights_df["n_qubits"] == n_qubits]
    abs_weights_sum = weights_df["weight"].abs().sum()

    p_error_list = get_p_error_list()
    weighted_fidelity_list = []
    for p_error in p_error_list:
        print(f"Calculating fidelity for p_error: {p_error} ...")

        backend_qpu, backend_sim_noisy = setup_backend(
            qpu_name="ibm_kobe",
            error_type=error_type,
            p_error=p_error,
        )

        weighted_fidelity = 0
        fidelities_dummy_list = [fidelities_dummy] * n_features
        for i in range(n_features):
            n_step = n_step_array[i]
            time = times[i]
            re_weight_series = weights_df[
                (weights_df["feature_index"] == i) & (weights_df["complex"] == "Re")
            ]["weight"]
            im_weight_series = weights_df[
                (weights_df["feature_index"] == i) & (weights_df["complex"] == "Im")
            ]["weight"]
            re_weight = re_weight_series.iloc[0]
            # f_0 Im は必ず 0 なので、その場合は im_weight は 0 とする
            im_weight = im_weight_series.iloc[0] if not im_weight_series.empty else 0
            if im_weight_series.empty:
                mean_weight = np.abs(re_weight) / abs_weights_sum
            else:
                mean_weight = (
                    (np.abs(re_weight) + np.abs(im_weight)) / 2 / abs_weights_sum
                )
            if n_qubits == 72:
                fidelity = fidelities_dummy_list[i]
            else:
                circuit = get_circuit(n_qubits, time, n_step, phase=0, G=G, Js=Js)
                circuit.remove_final_measurements()
                # print(f"Before transpile: {circuit.count_ops()}")
                noiseless_rho = DensityMatrix(circuit)

                exec_circuit = transpile(
                    circuit,
                    backend_sim_noisy,
                    optimization_level=1,
                    layout_method="trivial",
                )
                exec_circuit.save_density_matrix()
                # print(f"After transpile: {exec_circuit.count_ops()}")

                # Run on noisy simulator and get density matrix
                result = backend_sim_noisy.run(exec_circuit, shots=n_shots).result()
                noisy_rho = DensityMatrix(result.data()["density_matrix"])

                # calculate fidelity
                fidelity = state_fidelity(noiseless_rho, noisy_rho)
            weighted_fidelity += fidelity * mean_weight
            print(
                f"fidelity: {fidelity}, mean_weight: {mean_weight}, weighted_fidelity: {weighted_fidelity}"
            )

        weighted_fidelity_list.append(
            {"p_error": p_error, "weighted_fidelity": weighted_fidelity}
        )

    weighted_fidelity_path = (
        f"results/weighted_fidelity/{n_qubits}Q/{chain_searched_at}/{error_type}/"
    )
    if n_qubits == 72:
        weighted_fidelity_path = weighted_fidelity_path + f"fidelities_dummy_{fidelities_dummy}/"
    os.makedirs(weighted_fidelity_path, exist_ok=True)
    with open(weighted_fidelity_path + f"weighted_fidelity.json", "w") as f:
        json.dump(weighted_fidelity_list, f, indent=4)
