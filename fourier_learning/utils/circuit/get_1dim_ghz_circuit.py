from qiskit import QuantumCircuit


def get_1dim_ghz_circuit(n_qubits, phase=0, dim=1, G=None):
    """Prepare the GHZ state on the first half of the qubits.
    phase = 0 corresponds to |0...0> + |1...1>
    phase = 1 corresponds to |0...0> - |1...1>
    phase = 2 corresponds to |0...0> + i|1...1>
    phase = 3 corresponds to |0...0> - i|1...1>

    Args:
        n_qubits (int): number of qubits
        phase (int): phase of the GHZ state (0, 1, 2, or 3)
        dim (int): dimension of the GHZ state (1 or 2)
        G (networkx.Graph): graph of the 1D Heisenberg model
    """

    if dim == 1:
        if G is None:
            raise ValueError("G must be provided for dim=1")
        max_order = max(
            [
                G.edges[edge]["cnot"]["order"]
                for edge in G.edges
                if G.edges[edge]["cnot"]["order"] is not None
            ]
        )
        qc = QuantumCircuit(n_qubits)

        # extract the node with 'hadamard' attribute
        hadamard_node = None
        for node in G.nodes:
            if G.nodes[node]["hadamard"]:
                hadamard_node = node
                break

        qc.h(hadamard_node)
        if phase == 1:
            qc.z(hadamard_node)
        elif phase == 2:
            qc.s(hadamard_node)
        elif phase == 3:
            qc.s(hadamard_node)
            qc.z(hadamard_node)
        # determine the order of cnot gates based on the 'cnot' 'order' attribute
        for i in range(max_order + 1):
            for j, k in G.edges:
                if G.edges[(j, k)]["cnot"]["order"] == i:
                    control = G.edges[(j, k)]["cnot"]["control"]
                    target = G.edges[(j, k)]["cnot"]["target"]
                    qc.cx(control, target)

                    # ノードの 'is_entangled' 属性を更新
                    G.nodes[j]["is_entangled"] = True
                    G.nodes[k]["is_entangled"] = True

    return qc
