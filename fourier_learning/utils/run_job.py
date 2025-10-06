from .heisenberg import (
    HeisenbergModel,
    get_graph,
)
from .save_circuit_info import save_circuit_info
from qiskit import transpile
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_ibm_runtime import EstimatorV2 as Estimator, Batch
from qiskit.visualization import plot_circuit_layout
from qiskit.quantum_info import SparseObservable, SparsePauliOp
import warnings
import time
import os

warnings.filterwarnings("ignore")


def run_job(config, backend_qpu, sim_type="noiseless"):
    """
    Run the job on the backend and return the job ids.
    Args:
        config: A dictionary containing the configuration parameters.
        backend_qpu: The backend to run the job on.
        sim_type: The type of simulation (noiseless, noisy, or qpu).
    Returns:
        batch: The batch object for the job.
        jobs: A list of job objects for the simulator.
        job_ids: A list of job ids for the QPU.
    """

    n_qubits = config["n_qubits"]
    n_samples = config["n_samples"]
    n_shots = config["n_shots"]
    n_features = config["n_features"]
    times = config["times"]
    all_Js = config["all_Js"]
    n_step_array = config["n_step_array"]
    backend = config["backend"]

    circuits_phase0 = {}
    circuits_phase1 = {}
    circuits_phase2 = {}
    circuits_phase3 = {}
    exec_circuits_phase0 = {}
    exec_circuits_phase1 = {}
    exec_circuits_phase2 = {}
    exec_circuits_phase3 = {}
    exec_observable_phase0 = {}
    exec_observable_phase1 = {}
    exec_observable_phase2 = {}
    exec_observable_phase3 = {}

    # Projector observable
    observable = SparseObservable.from_label("0" * n_qubits)
    observable = SparsePauliOp.from_sparse_observable(observable)

    if sim_type == "noiseless":
        results_path = f"results/fourier_feature_sim_noiseless/{n_qubits}Q/"
    elif sim_type == "noisy":
        results_path = f"results/fourier_feature_sim_noisy/{n_qubits}Q/"
    elif sim_type == "qpu":
        results_path = f"results/fourier_feature_qpu/{n_qubits}Q/"
    results_path_phase0 = results_path + "phase0/"
    results_path_phase1 = results_path + "phase1/"
    results_path_phase2 = results_path + "phase2/"
    results_path_phase3 = results_path + "phase3/"

    initial_layout_52 = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        19,
        35,
        34,
        33,
        32,
        31,
        30,
        29,
        28,
        27,
        26,
        25,
        37,
        45,
        46,
        47,
        57,
        67,
        66,
        65,
        77,
        85,
        86,
        87,
        97,
        107,
        106,
        105,
        117,
        125,
        124,
        123,
        136,
        143,
        144,
        145,
    ]
    if n_qubits <= 15:
        initial_layout = list(
            range(n_qubits)
        )  # Use physical qubits [0, 1, ..., n_qubits-1]
    else:
        initial_layout = initial_layout_52[:n_qubits]

    # create directory if it doesn't exist
    os.makedirs(results_path_phase0, exist_ok=True)
    os.makedirs(results_path_phase1, exist_ok=True)
    os.makedirs(results_path_phase2, exist_ok=True)
    os.makedirs(results_path_phase3, exist_ok=True)

    # initialize the file for saving progress
    with open(results_path + "temp_progress.txt", "w") as f:
        f.write("")  # clear the file

    for i in range(n_samples):
        # save the start time
        sample_start = time.time()
        # show the progress and save it to a file
        progress_report = f"Preparing circuits for sample {i}/{n_samples}"
        with open(results_path + "temp_progress.txt", "a") as f:
            f.write(progress_report + "\n")

        Js = all_Js[i]
        G = get_graph(n_qubits, Js)

        heisenberg = HeisenbergModel(n_qubits, G)

        circuits_phase0[f"sample{i}"] = {}
        circuits_phase1[f"sample{i}"] = {}
        circuits_phase2[f"sample{i}"] = {}
        circuits_phase3[f"sample{i}"] = {}
        exec_circuits_phase0[f"sample{i}"] = {}
        exec_circuits_phase1[f"sample{i}"] = {}
        exec_circuits_phase2[f"sample{i}"] = {}
        exec_circuits_phase3[f"sample{i}"] = {}
        exec_observable_phase0[f"sample{i}"] = {}
        exec_observable_phase1[f"sample{i}"] = {}
        exec_observable_phase2[f"sample{i}"] = {}
        exec_observable_phase3[f"sample{i}"] = {}

        # measure the time for generating and transpiling circuits
        for k in range(n_features):
            feat_start = time.time()
            # Compute the Fourier features for different times
            n_step = n_step_array[k]
            circuit_phase0 = heisenberg.get_circuit(times[k], n_step, phase=0)
            circuit_phase1 = heisenberg.get_circuit(times[k], n_step, phase=1)
            circuit_phase2 = heisenberg.get_circuit(times[k], n_step, phase=2)
            circuit_phase3 = heisenberg.get_circuit(times[k], n_step, phase=3)

            # Transpile circuits
            exec_circuit_phase0 = transpile(
                RemoveBarriers()(circuit_phase0),
                backend_qpu,
                initial_layout=initial_layout,
            )
            exec_circuit_phase1 = transpile(
                RemoveBarriers()(circuit_phase1),
                backend_qpu,
                initial_layout=initial_layout,
            )
            exec_circuit_phase2 = transpile(
                RemoveBarriers()(circuit_phase2),
                backend_qpu,
                initial_layout=initial_layout,
            )
            exec_circuit_phase3 = transpile(
                RemoveBarriers()(circuit_phase3),
                backend_qpu,
                initial_layout=initial_layout,
            )
            exec_observable_phase0[f"sample{i}"][f"f_{k}"] = observable.apply_layout(
                exec_circuit_phase0.layout
            )
            exec_observable_phase1[f"sample{i}"][f"f_{k}"] = observable.apply_layout(
                exec_circuit_phase1.layout
            )
            exec_observable_phase2[f"sample{i}"][f"f_{k}"] = observable.apply_layout(
                exec_circuit_phase2.layout
            )
            exec_observable_phase3[f"sample{i}"][f"f_{k}"] = observable.apply_layout(
                exec_circuit_phase3.layout
            )

            circuits_phase0[f"sample{i}"][f"f_{k}"] = circuit_phase0
            circuits_phase1[f"sample{i}"][f"f_{k}"] = circuit_phase1
            circuits_phase2[f"sample{i}"][f"f_{k}"] = circuit_phase2
            circuits_phase3[f"sample{i}"][f"f_{k}"] = circuit_phase3
            exec_circuits_phase0[f"sample{i}"][f"f_{k}"] = exec_circuit_phase0
            exec_circuits_phase1[f"sample{i}"][f"f_{k}"] = exec_circuit_phase1
            exec_circuits_phase2[f"sample{i}"][f"f_{k}"] = exec_circuit_phase2
            exec_circuits_phase3[f"sample{i}"][f"f_{k}"] = exec_circuit_phase3

            feat_end = time.time()
            duration = feat_end - feat_start
            with open(results_path + "temp_progress.txt", "a") as f:
                f.write(
                    f"Sample {i}, feature {k}: generation and transpile took {duration:.2f} sec\n"
                )

            # 各フェーズの回路情報を保存
            save_circuit_info(
                circuit_phase0, exec_circuit_phase0, results_path_phase0, i, k
            )
            save_circuit_info(
                circuit_phase1, exec_circuit_phase1, results_path_phase1, i, k
            )
            save_circuit_info(
                circuit_phase2, exec_circuit_phase2, results_path_phase2, i, k
            )
            save_circuit_info(
                circuit_phase3, exec_circuit_phase3, results_path_phase3, i, k
            )

            # sample only the 5th feature of the 0th sample
            if i == 0 and k == 5:
                # save the transpiled circuit layout as pdf
                plot_circuit_layout(
                    exec_circuit_phase0,
                    backend_qpu,
                    view="virtual",  # logical qubits
                ).savefig(results_path_phase0 + f"circuit_layout_virtual.pdf")
                plot_circuit_layout(
                    exec_circuit_phase0,
                    backend_qpu,
                    view="physical",  # physical qubits
                ).savefig(results_path_phase0 + f"circuit_layout_physical.pdf")

                # save the circuit as pdf
                circuit_phase0.draw(
                    output="mpl",
                    idle_wires=False,
                    fold=-1,
                    filename=results_path_phase0 + f"circuit.pdf",
                )
                exec_circuit_phase0.draw(
                    output="mpl",
                    idle_wires=False,
                    fold=-1,
                    filename=results_path_phase0 + f"exec_circuit.pdf",
                )

        sample_end = time.time()
        with open(results_path + "temp_progress.txt", "a") as f:
            f.write(
                f"Sample {i}: total circuit generation and transpile time {sample_end - sample_start:.2f} sec\n"
            )
    print()

    # Run jobs in batch
    job_ids = []  # For QPU
    jobs = (
        []
    )  # For AerSimulator. we can't use job ids with AerSimulator. Instead, we store the jobs in a list.
    with Batch(backend=backend) as batch:
        estimator = Estimator(mode=batch)
        estimator.options.default_shots = n_shots

        for i in range(n_samples):
            start = time.time()
            exec_circuits_per_sample = []
            exec_observable_per_sample = []
            exec_circuits_per_sample += [
                exec_circuits_phase0[f"sample{i}"][f"f_{k}"] for k in range(n_features)
            ]
            exec_circuits_per_sample += [
                exec_circuits_phase1[f"sample{i}"][f"f_{k}"] for k in range(n_features)
            ]
            exec_circuits_per_sample += [
                exec_circuits_phase2[f"sample{i}"][f"f_{k}"] for k in range(n_features)
            ]
            exec_circuits_per_sample += [
                exec_circuits_phase3[f"sample{i}"][f"f_{k}"] for k in range(n_features)
            ]
            exec_observable_per_sample = [
                exec_observable_phase0[f"sample{i}"][f"f_{k}"]
                for k in range(n_features)
            ]
            exec_observable_per_sample += [
                exec_observable_phase1[f"sample{i}"][f"f_{k}"]
                for k in range(n_features)
            ]
            exec_observable_per_sample += [
                exec_observable_phase2[f"sample{i}"][f"f_{k}"]
                for k in range(n_features)
            ]
            exec_observable_per_sample += [
                exec_observable_phase3[f"sample{i}"][f"f_{k}"]
                for k in range(n_features)
            ]
            # EstimatorV2では、回路と観測可能量のペアを個別に作成
            pubs = []
            for circuit, observable in zip(
                exec_circuits_per_sample, exec_observable_per_sample
            ):
                pubs.append((circuit, observable))

            # Run the circuits
            job = estimator.run(pubs)

            if "simulator" in backend.name:  # AerSimulator
                jobs.append(job)
            else:  # QPU
                job_ids.append(job.job_id())

            end = time.time()
            elapsed_time = end - start
            with open(results_path + "temp_progress.txt", "a") as f:
                f.write(
                    f"Submitted circuits to backend for sample {i}/{n_samples} in {elapsed_time:.2f} sec\n"
                )

    return batch, jobs, job_ids
