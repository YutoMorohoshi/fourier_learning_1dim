from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error, ReadoutError


def setup_backend(
    qpu_name: str = "ibm_kobe",
    error_type: str = None,  # 2q or meas
    p_error: float = 0.0,
):
    ########################################################
    # Option1: Use IBM Quantum backend.
    ########################################################

    # Save credentials in first time.
    QiskitRuntimeService.save_account(
        token="bKLGasu5ATyZ-lXPY5Rcsf-PGDIV_2PjWzZltLSLbiG1",  # IBM Cloud API key.
        # Your token is confidential. Do not share your token in public code.
        instance="crn:v1:bluemix:public:quantum-computing:us-east:a/fc93289da39b4de6b7c94ee611ed4500:a4a7ca41-ac9c-427d-9dfe-48bb8bb3a88a::",  # Optionally specify the instance to use.
        # plans_preference="['open', 'premium']",  # Optionally set the types of plans to prioritize.  This is ignored if the instance is specified.
        # Additionally, instances of a certain plan type are excluded if the instance is specified.
        # region="us-east", # Optionally set the region to prioritize. Accepted values are 'us-east' or 'eu-de'. This is ignored if the instance is specified.
        name="YutoMorohoshiOsakaU",  # Optionally name this set of account credentials.
        set_as_default=True,  # Optionally set these as your default credentials.
        overwrite=True,  # Optionally overwrite existing saved credentials with the same name.
    )

    # Load saved credentials in second time.
    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
    backend_qpu = service.backend(qpu_name)
    print(f"Using backend QPU: {backend_qpu}\n")

    ########################################################
    # Option2: Use local AerSimulator as the backend.
    ########################################################
    # Noisy
    if error_type:
        noise_model = NoiseModel()
        # fourier_feature_sim.py の assert 文で、 error_type が与えられている場合、
        # p_error が与えられていることを確認している。
        # 2q error
        if error_type == "2q":
            # When applying a 2-qubit gate apply single-qubit errors to each qubit,
            # where the single-qubit errors are flip errors with probability p_error.
            error_gate1 = pauli_error([("X", p_error), ("I", 1 - p_error)])
            error_gate2 = error_gate1.tensor(error_gate1)
            # gate includes cz for QPU and cx for simulator
            noise_model.add_all_qubit_quantum_error(error_gate2, ["cz", "cx"])
        # meas error
        elif error_type == "meas":
            # When measuring a qubit, apply readout errors with probability p_error.
            readout_errors = [[1 - p_error, p_error], [p_error, 1 - p_error]]
            noise_model.add_all_qubit_readout_error(readout_errors)
        print(f"Using noise model: {noise_model}")
        backend = AerSimulator(
            noise_model=noise_model,
            # method="density_matrix",
        )
    # noiseless
    else:
        backend = AerSimulator(
            method="matrix_product_state",
            matrix_product_state_max_bond_dimension=100,
            matrix_product_state_truncation_threshold=1e-8,
            blocking_enable=True,
            blocking_qubits=20,
            batched_shots_gpu=True,
            batched_shots_gpu_max_qubits=32,
        )

    # noise_backend = NoiseModel.from_backend(backend_qpu)
    # backend = AerSimulator(noise_model=noise_backend)
    # print(f"Using noise model: {noise_backend}")
    print(f"Using backend simulator: {backend}\n")

    return backend_qpu, backend
