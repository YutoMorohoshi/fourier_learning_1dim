from qiskit import QuantumCircuit
from qiskit.quantum_info import SparseObservable
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit_ibm_runtime import QiskitRuntimeService


def main():
    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
    backend = service.backend("ibm_kingston")
    n_qubits = 40
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(1, n_qubits):
        qc.cx(0, i)

    # If chaning "Z" to "0", ie., projecting (|0><0|), it fails.
    observable = SparseObservable.from_label("0" * n_qubits)

    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_circuit = pass_manager.run(qc)
    isa_observable = observable.apply_layout(isa_circuit.layout)

    pub = [(isa_circuit, isa_observable)]
    estimator = Estimator(mode=backend)
    job = estimator.run(pub)
    result = job.result()
    print(f"Expected value: {result[0].data.evs}")


if __name__ == "__main__":
    main()
