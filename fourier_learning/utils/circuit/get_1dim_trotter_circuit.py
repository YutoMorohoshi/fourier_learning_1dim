from qiskit import QuantumCircuit


def add_heisenberg_interaction(qc, pairs, Js, t, G):
    for (i, j), J in zip(pairs, Js):
        # Check if the qubits are entangled
        is_entangled = G.nodes[i]["is_entangled"] or G.nodes[j]["is_entangled"]
        if not is_entangled:
            continue

        # Function to add Heisenberg interactions between specific pairs of qubits
        # this corresponds to exp(-i J t (X_i X_j + Y_i Y_j + Z_i Z_j))
        theta = 2 * J * t
        qc.cx(i, j)
        qc.rx(theta, i)
        qc.rz(theta, j)

        # Note: order of qubits
        qc.rzx(-theta, j, i)

        qc.cx(i, j)

        # update the 'is_entangled' attribute of the nodes
        G.nodes[i]["is_entangled"] = True
        G.nodes[j]["is_entangled"] = True


def get_1dim_trotter_circuit(
    n_qubits, first_half_pairs, first_Js, second_half_pairs, second_Js, t, n_step, G
):
    qc = QuantumCircuit(n_qubits)

    # Apply time-evolution
    add_heisenberg_interaction(qc, first_half_pairs, first_Js, t / 2, G)
    add_heisenberg_interaction(qc, second_half_pairs, second_Js, t, G)
    for _ in range(n_step - 1):
        add_heisenberg_interaction(qc, first_half_pairs, first_Js, t, G)
        add_heisenberg_interaction(qc, second_half_pairs, second_Js, t, G)
    add_heisenberg_interaction(qc, first_half_pairs, first_Js, t / 2, G)
    # qc.barrier()

    return qc
