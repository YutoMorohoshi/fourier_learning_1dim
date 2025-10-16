import rustworkx as rx
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.visualization import plot_gate_map
import os
import subprocess
import json
import numpy as np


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


# これらの関数は現在使用されていないため、コメントアウト
# def to_edges(path):  # create edges list from node paths
#     edges = []
#     prev_node = None
#     for node in path:
#         if prev_node is not None:
#             if G.has_edge(prev_node, node):
#                 edges.append((prev_node, node))
#             else:
#                 edges.append((node, prev_node))
#         prev_node = node
#     return edges


# def path_fidelity(path, correct_by_duration: bool = True, readout_scale: float = None):
#     """Compute an estimate of the total fidelity of 2-qubit gates on a path.
#     If `correct_by_duration` is true, each gate fidelity is worsen by
#     scale = max_duration / duration, that is, gate_fidelity^scale.
#     If `readout_scale` > 0 is supplied, readout_fidelity^readout_scale
#     for each qubit on the path is multiplied to the total fielity.
#     The path is given in node indices form, for example, [0, 1, 2].
#     An external function `to_edges` is used to obtain edge list, for example, [(0, 1), (1, 2)].
#     """
#     path_edges = to_edges(path)
#     max_duration = max(backend.target[twoq_gate][qs].duration for qs in path_edges)

#     def gate_fidelity(qpair):
#         duration = backend.target[twoq_gate][qpair].duration
#         scale = max_duration / duration if correct_by_duration else 1.0
#         # 1.25 = (d+1)/d with d = 4
#         return max(0.25, 1 - (1.25 * backend.target[twoq_gate][qpair].error)) ** scale

#     def readout_fidelity(qubit):
#         return max(0.25, 1 - backend.target["measure"][(qubit,)].error)

#     total_fidelity = np.prod(
#         [gate_fidelity(qs) for qs in path_edges]
#     )  # two qubits gate fidelity for each path
#     if readout_scale:
#         total_fidelity *= (
#             np.prod([readout_fidelity(q) for q in path]) ** readout_scale
#         )  # multiply readout fidelity
#     return total_fidelity


# def flatten(paths, cutoff=None):  # cutoff is for not making run time too large
#     return [
#         path
#         for s, s_paths in paths.items()
#         for t, st_paths in s_paths.items()
#         for path in st_paths[:cutoff]
#         if s < t
#     ]


def get_shallowest_nodes(tree, num_nodes: int) -> list:
    """
    Tree構造のノードのうち、深さが1番浅いノードから順に指定された数だけ選ぶ

    Args:
        tree: Tree構造のグラフオブジェクト
        num_nodes: 選ぶノード数

    Returns:
        list: 選ばれたノードのリスト
    """
    # ルートノードを見つける（入次数が0のノード）
    root_nodes = [node for node in tree.node_indices() if tree.in_degree(node) == 0]

    if not root_nodes:
        # ルートノードが見つからない場合は、最初のノードをルートとする
        root_nodes = [list(tree.node_indices())[0]]

    # エッジリストから深さを計算
    node_depths = {}

    # ルートノードの深さを0に設定
    for root in root_nodes:
        node_depths[root] = 0

    # エッジリストから深さを計算
    edges = tree.edge_list()

    # 深さ1のノードを設定
    for parent, child in edges:
        if parent in node_depths and child not in node_depths:
            node_depths[child] = node_depths[parent] + 1

    # 深さ2以上のノードを設定（複数回実行して確実に計算）
    for _ in range(len(edges)):
        for parent, child in edges:
            if parent in node_depths and child not in node_depths:
                node_depths[child] = node_depths[parent] + 1

    # 深さでソートして、指定された数のノードを選ぶ
    sorted_nodes = sorted(node_depths.items(), key=lambda x: x[1])
    return [node for node, _ in sorted_nodes[:num_nodes]]


def get_2dim_graph(n_qubits: int):
    """
    2D Tree構造のグラフを作成する
    See: https://quantum.cloud.ibm.com/learning/en/courses/utility-scale-quantum-computing/utility-iii

    Args:
        n_qubits (int): 量子ビット数

    Returns:
        rx.PyDiGraph: 2D Tree構造のグラフオブジェクト
    """

    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
    backend_qpu = service.backend("ibm_kobe")

    # Threshold 以上のエラーを持つノード (量子ビット) とエッジを削除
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

    # tree構造を作成して深さを計算
    tree = rx.PyDiGraph()
    tree.extend_from_weighted_edge_list(vis.edges)
    tree.remove_nodes_from(
        [n for n in range(max(best_qubits) + 1) if n not in best_qubits]
    )

    # 深さが1番浅いノードから順にn_qubits/2個選ぶ
    selected_nodes = get_shallowest_nodes(tree, n_qubits // 2)
    print(f"|1> nodes (shallowest {n_qubits // 2} nodes): {selected_nodes}")

    qubit_color = []
    for i in range(backend_qpu.num_qubits):
        if i in bad_readout_qubits:
            qubit_color.append("#000000")  # black
        elif i in selected_nodes:
            qubit_color.append("#ff0000")  # red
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
    print(tree.edge_list())

    # 深さが1番浅いノードから順にn_qubits/2個選んで色をつける
    selected_nodes = get_shallowest_nodes(tree, n_qubits // 2)
    print(f"|1> nodes (shallowest {n_qubits // 2} nodes): {selected_nodes}")

    np.random.seed(42)  # 再現性のためのシード設定
    Js = {
        (u, v): np.random.uniform(-1.0, 1.0) for (u, v) in tree.edge_list()
    }  # ランダム結合
    # 結合定数の合計を1になるように正規化
    total_abs = np.sum(np.abs(list(Js.values())))
    Js = {edge: J / total_abs for edge, J in Js.items()}

    # Graphviz DOTファイルを生成
    dot_content = "digraph G {\n"
    dot_content += "  rankdir=TB;\n"
    dot_content += "  node [shape=circle, style=filled];\n"

    # ノードを追加
    for node in tree.node_indices():
        if node in selected_nodes:
            dot_content += (
                f'  {node} [fillcolor="red", color="red", fontcolor="white"];\n'
            )
        else:
            dot_content += (
                f'  {node} [fillcolor="pink", color="black", fontcolor="black"];\n'
            )

    # エッジを追加
    for edge in tree.edge_list():
        dot_content += f"  {edge[0]} -> {edge[1]};\n"

    dot_content += "}\n"

    # DOTファイルを保存
    dot_file = results_path + "/tree.dot"
    with open(dot_file, "w") as f:
        f.write(dot_content)

    # GraphvizコマンドでPDFを生成
    try:
        subprocess.run(
            ["dot", "-Tpdf", "-o", results_path + "/tree.pdf", dot_file], check=True
        )
        print(f"Tree PDF generated: {results_path}/tree.pdf")
    except subprocess.CalledProcessError as e:
        print(f"Error generating PDF: {e}")
        raise

    # |1>ノード（赤のノード）とEdgeList、J（エッジの重み）をJSONとして出力
    edge_list = list(tree.edge_list())
    couplings = []

    # エッジの重みJを取得
    for edge in edge_list:
        if edge in Js:
            J = Js[edge]
        else:
            # エッジの順序を考慮して逆順もチェック
            reverse_edge = (edge[1], edge[0])
            if reverse_edge in Js:
                J = Js[reverse_edge]
            else:
                J = 1.0  # デフォルト値

        couplings.append({"edge": list(edge), "J": J})

    output_data = {
        "n_qubits": n_qubits,
        "one_nodes": sorted(selected_nodes),
        "couplings": couplings,
    }

    # JSONファイルを保存
    json_file = results_path + "/tree_info.json"
    with open(json_file, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Tree info JSON saved: {json_file}")

    return tree


class TreeEdgesRecorder(rx.visit.BFSVisitor):
    def __init__(self, N):
        self.edges = []
        self.N = N

    def tree_edge(self, edge):
        self.edges.append(edge)
        if len(self.edges) >= self.N - 1:
            raise rx.visit.StopSearch()
