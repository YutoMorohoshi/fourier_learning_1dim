import networkx as nx
import numpy as np
from qiskit.quantum_info import SparsePauliOp


# Create a graph
def get_1dim_graph(n_qubits, Js):
    G = nx.Graph()

    # add nodes
    nodes = list(range(n_qubits))
    G.add_nodes_from(nodes)

    # add 'hadamard' attribute to the nodes
    for node in nodes:
        if node == n_qubits // 2 - 1:
            G.nodes[node]["hadamard"] = True
        else:
            G.nodes[node]["hadamard"] = False

    # add edges between nearest neighbors
    edges = [(i, i + 1) for i in range(n_qubits - 1)]
    G.add_edges_from(edges)

    # add 'J' attribute (interaction strength) to the edges
    for edge in G.edges:
        G.edges[edge]["J"] = Js[edge[0]]

    # add 'cnot' attribute to the edges
    # State |0011...1100> (center qubits are 1 and the rest are 0)
    leftmost = n_qubits // 4
    rightmost = leftmost + n_qubits // 2 - 1
    hadamard = list(filter(lambda x: G.nodes[x]["hadamard"], G.nodes))[0]
    left_start = hadamard
    right_start = hadamard

    for i in range(hadamard - leftmost + 1):
        if i == 0:
            # processing on the right side of Hadamard
            control = hadamard
            target = hadamard + 1
            right_start = target
            G.edges[(control, target)]["cnot"] = {
                "order": i,
                "control": control,
                "target": target,
            }
        else:
            # processing on the left side of Hadamard
            control = left_start
            target = left_start - 1

            # apply CNOT only if target is not less than leftmost
            if target >= leftmost:
                G.edges[(control, target)]["cnot"] = {
                    "order": i,
                    "control": control,
                    "target": target,
                }
                left_start = target

            # processing on the right side of Hadamard
            control = right_start
            target = right_start + 1

            # apply CNOT only if target is not greater than rightmost
            if target <= rightmost:
                G.edges[(control, target)]["cnot"] = {
                    "order": i,
                    "control": control,
                    "target": target,
                }
                right_start = target

        # add None of 'cnot_order' attribute to the other edges
        for edge in G.edges:
            if "cnot" not in G.edges[edge]:
                G.edges[edge]["cnot"] = {"order": None, "control": None, "target": None}

    return G


def get_pauli_strings(n_qubits, G):
    """
    Get Pauli strings for the 1D Heisenberg model.

    Args:
        n_qubits (int): The number of qubits
        G (networkx.Graph): The graph of the 1D Heisenberg model
    Returns:
        list: A list of Pauli strings
    """
    paulis = ["X", "Y", "Z"]
    strings = []

    for i, j in G.edges:
        for pauli in paulis:
            pauli_string = ["I"] * n_qubits
            pauli_string[i] = pauli
            pauli_string[j] = pauli

            # Convert to little-endian for Qiskit's SparsePauliOp
            # See: https://docs.quantum.ibm.com/api/qiskit/qiskit.quantum_info.SparsePauliOp#from_list
            # This is necessary because Qiskit uses little-endian order for qubits
            pauli_string.reverse()

            strings.append("".join(pauli_string))

    return strings


def get_1dim_hamil(n_qubits, Js):
    G = get_1dim_graph(n_qubits, Js)
    pauli_strings = get_pauli_strings(n_qubits, G)
    coefficients = np.repeat(Js, 3)  # 3 for X, Y, Z

    H = SparsePauliOp.from_list(
        [(pauli_string, J) for pauli_string, J in zip(pauli_strings, coefficients)]
    )

    return H

    # first_half_pairs starts from 1 if n_qubits % 4 == 0, otherwise starts from 0
    # if n_qubits % 4 == 0:
    #     first_half_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
    #     first_Js = [Js[i] for i in range(1, n_qubits - 1, 2)]
    #     second_half_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
    #     second_Js = [Js[i] for i in range(0, n_qubits - 1, 2)]
    # else:
    #     first_half_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
    #     first_Js = [Js[i] for i in range(0, n_qubits - 1, 2)]
    #     second_half_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
    #     second_Js = [Js[i] for i in range(1, n_qubits - 1, 2)]
