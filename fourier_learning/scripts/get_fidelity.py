import sys
import os
import argparse
import json
import warnings

warnings.filterwarnings("ignore")

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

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
    args = parser.parse_args()
    n_qubits = args.n_qubits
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

    p_error_list = get_p_error_list()
    fidelity_list = []
    for p_error in p_error_list:
        print(f"Calculating fidelity for p_error: {p_error} ...")

        backend_qpu, backend_sim_noisy = setup_backend(
            qpu_name="ibm_kobe",
            error_type=error_type,
            p_error=p_error,
        )

        # Use the last step
        n_step = n_step_array[-1]
        circuit = get_circuit(n_qubits, times[-1], n_step, phase=0, G=G, Js=Js)
        circuit.remove_final_measurements()
        print(f"Before transpile: {circuit.count_ops()}")
        noiseless_rho = DensityMatrix(circuit)

        exec_circuit = transpile(
            circuit,
            backend_sim_noisy,
            optimization_level=1,
            layout_method="trivial",
        )
        exec_circuit.save_density_matrix()
        print(f"After transpile: {exec_circuit.count_ops()}")

        # Run on noisy simulator and get density matrix
        result = backend_sim_noisy.run(exec_circuit, shots=n_shots).result()
        noisy_rho = DensityMatrix(result.data()["density_matrix"])

        fidelity = state_fidelity(noiseless_rho, noisy_rho)
        fidelity_list.append({"p_error": p_error, "fidelity": fidelity})

    fidelity_path = f"results/fidelity/{n_qubits}Q/{chain_searched_at}/{error_type}/"
    os.makedirs(fidelity_path, exist_ok=True)
    with open(fidelity_path + f"fidelity.json", "w") as f:
        json.dump(fidelity_list, f, indent=4)
