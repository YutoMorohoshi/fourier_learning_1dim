import rustworkx as rx
from rustworkx.visualization import graphviz_draw
import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.visualization import plot_gate_map
import os


def get_2dim_hamil(n_qubits: int, Js, tree) -> SparsePauliOp:
    """
    2D Tree構造に基づくハイゼンベルグハミルトニアンを構築する関数

    Args:
        n_qubits (int): 量子ビット数
        Js (dict): エッジの結合定数辞書 {(u, v): J_value}
        tree: Tree構造のグラフオブジェクト

    Returns:
        SparsePauliOp: ハイゼンベルグハミルトニアン
    """
    # 物理ノード番号を論理量子ビット番号にマッピング
    node_mapping = create_node_mapping(tree, n_qubits)

    pauli_strings = get_2dim_pauli_strings(n_qubits, tree, node_mapping)

    # 結合定数をPauli文字列の順序に合わせて配列に変換
    coefficients = []
    for edge in tree.edge_list():
        if edge in Js:
            J = Js[edge]
        else:
            # エッジの順序を考慮して逆順もチェック
            reverse_edge = (edge[1], edge[0])
            J = Js.get(reverse_edge, 1.0)  # デフォルト値1.0

        # X, Y, Zの3つのPauli文字列に対応する係数
        coefficients.extend([J, J, J])

    H = SparsePauliOp.from_list(
        [(pauli_string, J) for pauli_string, J in zip(pauli_strings, coefficients)]
    )

    return H


def create_node_mapping(tree, n_qubits):
    """
    Tree構造の物理ノード番号を論理量子ビット番号（0からn_qubits-1）にマッピングする

    Args:
        tree: Tree構造のグラフオブジェクト
        n_qubits (int): 量子ビット数

    Returns:
        dict: 物理ノード番号 -> 論理量子ビット番号のマッピング
    """
    # Tree構造のノードを取得
    nodes = list(tree.node_indices())

    # ノード数を量子ビット数に制限
    if len(nodes) > n_qubits:
        nodes = nodes[:n_qubits]

    # 物理ノード番号を論理量子ビット番号にマッピング
    node_mapping = {
        physical_node: logical_qubit
        for logical_qubit, physical_node in enumerate(nodes)
    }

    return node_mapping


def get_2dim_pauli_strings(n_qubits, tree, node_mapping):
    """
    Tree構造に基づく2次元ハイゼンベルグモデルのPauli文字列を生成する

    Args:
        n_qubits (int): 量子ビット数
        tree: Tree構造のグラフオブジェクト
        node_mapping (dict): 物理ノード番号 -> 論理量子ビット番号のマッピング

    Returns:
        list: Pauli文字列のリスト
    """
    paulis = ["X", "Y", "Z"]
    strings = []

    # Tree構造のエッジを取得
    edges = tree.edge_list()

    for physical_i, physical_j in edges:
        # 物理ノード番号を論理量子ビット番号に変換
        if physical_i in node_mapping and physical_j in node_mapping:
            logical_i = node_mapping[physical_i]
            logical_j = node_mapping[physical_j]

            for pauli in paulis:
                pauli_string = ["I"] * n_qubits
                pauli_string[logical_i] = pauli
                pauli_string[logical_j] = pauli

                # Qiskitのlittle-endian順序に変換
                pauli_string.reverse()

                strings.append("".join(pauli_string))

    return strings


def to_edges(path):  # create edges list from node paths
    edges = []
    prev_node = None
    for node in path:
        if prev_node is not None:
            if G.has_edge(prev_node, node):
                edges.append((prev_node, node))
            else:
                edges.append((node, prev_node))
        prev_node = node
    return edges


def path_fidelity(path, correct_by_duration: bool = True, readout_scale: float = None):
    """Compute an estimate of the total fidelity of 2-qubit gates on a path.
    If `correct_by_duration` is true, each gate fidelity is worsen by
    scale = max_duration / duration, that is, gate_fidelity^scale.
    If `readout_scale` > 0 is supplied, readout_fidelity^readout_scale
    for each qubit on the path is multiplied to the total fielity.
    The path is given in node indices form, for example, [0, 1, 2].
    An external function `to_edges` is used to obtain edge list, for example, [(0, 1), (1, 2)].
    """
    path_edges = to_edges(path)
    max_duration = max(backend.target[twoq_gate][qs].duration for qs in path_edges)

    def gate_fidelity(qpair):
        duration = backend.target[twoq_gate][qpair].duration
        scale = max_duration / duration if correct_by_duration else 1.0
        # 1.25 = (d+1)/d with d = 4
        return max(0.25, 1 - (1.25 * backend.target[twoq_gate][qpair].error)) ** scale

    def readout_fidelity(qubit):
        return max(0.25, 1 - backend.target["measure"][(qubit,)].error)

    total_fidelity = np.prod(
        [gate_fidelity(qs) for qs in path_edges]
    )  # two qubits gate fidelity for each path
    if readout_scale:
        total_fidelity *= (
            np.prod([readout_fidelity(q) for q in path]) ** readout_scale
        )  # multiply readout fidelity
    return total_fidelity


def flatten(paths, cutoff=None):  # cutoff is for not making run time too large
    return [
        path
        for s, s_paths in paths.items()
        for t, st_paths in s_paths.items()
        for path in st_paths[:cutoff]
        if s < t
    ]


def get_2dim_graph(n_qubits: int) -> rx.PyDiGraph:
    # See: https://quantum.cloud.ibm.com/learning/en/courses/utility-scale-quantum-computing/utility-iii
    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
    backend_qpu = service.backend("ibm_kobe")

    BAD_READOUT_ERROR_THRESHOLD = 0.1
    BAD_CZGATE_ERROR_THRESHOLD = 0.1
    bad_readout_qubits = [
        q
        for q in range(backend_qpu.num_qubits)
        if backend_qpu.target["measure"][(q,)].error > BAD_READOUT_ERROR_THRESHOLD
    ]
    bad_czgate_edges = [
        qpair
        for qpair in backend_qpu.target["cz"]
        if backend_qpu.target["cz"][qpair].error > BAD_CZGATE_ERROR_THRESHOLD
    ]
    # print("Bad readout qubits:", bad_readout_qubits)
    # print("Bad CZ gates:", bad_czgate_edges)

    g = backend_qpu.coupling_map.graph.copy().to_undirected()
    g.remove_edges_from(
        bad_czgate_edges
    )  # remove edge first (otherwise might fail with a NoEdgeBetweenNodes error)
    g.remove_nodes_from(bad_readout_qubits)

    qubit_color = []
    for i in range(backend_qpu.num_qubits):
        if i in bad_readout_qubits:
            qubit_color.append("#000000")  # black
        else:
            qubit_color.append("#8c00ff")  # purple
    line_color = []
    for e in backend_qpu.target.build_coupling_map().get_edges():
        if e in bad_czgate_edges:
            line_color.append("#ffffff")  # white
        else:
            line_color.append("#888888")  # gray

    # 介在的中心性 (Betweenness Centrality) が最も高いqubitを選択する
    # See: https://www.rustworkx.org/tutorial/betweenness_centrality.html
    c_degree = dict(rx.betweenness_centrality(g))
    central = max(c_degree, key=c_degree.get)
    print(central)

    vis = TreeEdgesRecorder(n_qubits)
    rx.bfs_search(g, [central], vis)
    best_qubits = sorted(list(set(q for e in vis.edges for q in (e[0], e[1]))))
    # print("Best qubits:", best_qubits)

    qubit_color = []
    for i in range(backend_qpu.num_qubits):
        if i in bad_readout_qubits:
            qubit_color.append("#000000")  # black
        elif i in best_qubits:
            qubit_color.append("#ff00dd")  # pink
        else:
            qubit_color.append("#8c00ff")  # purple

    # 保存先のディレクトリを作成
    results_path = f"results/gate_map/{n_qubits}Q/2dim"
    os.makedirs(results_path, exist_ok=True)
    plot_gate_map(
        backend_qpu,
        qubit_color=qubit_color,
        line_color=line_color,
        qubit_size=60,
        font_size=30,
        figsize=(24, 24),
    ).savefig(results_path + "/gate_map.pdf")

    tree = rx.PyDiGraph()
    tree.extend_from_weighted_edge_list(vis.edges)
    tree.remove_nodes_from(
        [n for n in range(max(best_qubits) + 1) if n not in best_qubits]
    )
    # print(tree.edge_list())

    graphviz_draw(
        tree,
        method="dot",
        filename=results_path + "/tree.pdf",
        image_type="pdf",
    )
    return tree


class TreeEdgesRecorder(rx.visit.BFSVisitor):
    def __init__(self, N):
        self.edges = []
        self.N = N

    def tree_edge(self, edge):
        self.edges.append(edge)
        if len(self.edges) >= self.N - 1:
            raise rx.visit.StopSearch()
