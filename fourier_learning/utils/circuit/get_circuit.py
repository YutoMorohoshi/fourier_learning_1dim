from qiskit import QuantumCircuit

from .get_1dim_ghz_circuit import get_1dim_ghz_circuit
from .get_1dim_trotter_circuit import get_1dim_trotter_circuit


def get_circuit(n_qubits, total_time, n_step, phase=0, G=None, Js=None):
    t = total_time / n_step

    # add 'is_entangled' attribute to the nodes
    for node in G.nodes:
        G.nodes[node]["is_entangled"] = False

    qc = QuantumCircuit(n_qubits, n_qubits)

    # Create GHZ state
    qc.compose(get_1dim_ghz_circuit(n_qubits, phase=0, G=G), inplace=True)
    # qc.barrier()

    # Apply time-evolution
    if Js is not None:
        # Generate pairs and Js for Trotter decomposition
        if n_qubits % 4 == 0:
            first_half_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
            first_Js = [Js[i] for i in range(1, n_qubits - 1, 2)]
            second_half_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
            second_Js = [Js[i] for i in range(0, n_qubits - 1, 2)]
        else:
            first_half_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
            first_Js = [Js[i] for i in range(0, n_qubits - 1, 2)]
            second_half_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
            second_Js = [Js[i] for i in range(1, n_qubits - 1, 2)]

        qc.compose(
            get_1dim_trotter_circuit(
                n_qubits,
                first_half_pairs,
                first_Js,
                second_half_pairs,
                second_Js,
                t,
                n_step,
                G,
            ),
            inplace=True,
        )
    # qc.barrier()

    # Uncompute GHZ state
    qc.compose(
        get_1dim_ghz_circuit(n_qubits, phase=phase, G=G).inverse(),
        inplace=True,
    )
    # qc.barrier()

    # Measure
    # qc.measure_all()
    qc.measure(range(n_qubits), range(n_qubits))

    return qc
