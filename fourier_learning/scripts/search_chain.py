import sys
import os
import argparse
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.visualization import plot_gate_map
from functools import partial
import numpy as np
import networkx as nx

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

import warnings

warnings.filterwarnings("ignore")


def to_edges(path, g_nx):  # create edges list from node paths
    edges = []
    prev_node = None
    for node in path:
        if prev_node is not None:
            if g_nx.has_edge(prev_node, node):
                edges.append((prev_node, node))
            else:
                edges.append((node, prev_node))
        prev_node = node
    return edges


def path_fidelity(
    path, g_nx, correct_by_duration: bool = True, readout_scale: float = None
):
    """パス上の2量子ビットゲートの総忠実度の推定値を計算する。
    `correct_by_duration`がTrueの場合、各ゲートの忠実度は
    scale = max_duration / duration によって悪化させられる。つまり、gate_fidelity^scale。
    `readout_scale` > 0が指定された場合、パス上の各量子ビットの
    readout_fidelity^readout_scale が総忠実度に掛けられる。
    パスはノードインデックスの形式で与えられる。例：[0, 1, 2]。
    外部関数`to_edges`がエッジリストを取得するために使用される。例：[(0, 1), (1, 2)]。
    """
    path_edges = to_edges(path, g_nx)
    # パス上の 2-qubit gate のうち、最も時間の長い gate duration を取得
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


def find_paths_dfs(g_nx, n_qubits, max_paths=1000):
    """DFSを使用して長さn_qubitsのパスを効率的に探索する。
    メモリ使用量を制限するため、最大max_paths個のパスを見つけたら探索を停止する。
    g_nxはNetworkXのGraphオブジェクト
    """
    paths = []
    nodes = list(g_nx.nodes())

    def dfs(current_path, visited):
        if len(current_path) == n_qubits:
            paths.append(current_path[:])
            return len(paths) >= max_paths

        if len(paths) >= max_paths:
            return True

        current_node = current_path[-1]
        neighbors = list(g_nx.neighbors(current_node))

        for neighbor in neighbors:
            if neighbor not in visited:
                current_path.append(neighbor)
                visited.add(neighbor)
                should_stop = dfs(current_path, visited)
                visited.remove(neighbor)
                current_path.pop()
                if should_stop:
                    return True
        return False

    # 各ノードから開始して探索
    for start_node in nodes:
        if len(paths) >= max_paths:
            break
        dfs([start_node], {start_node})
        if len(paths) >= max_paths:
            break

    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits

    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
    backend = service.backend("ibm_kobe")
    twoq_gate = "cz"
    print(f"Device {backend.name} Loaded with {backend.num_qubits} qubits")
    # print(f"Two Qubit Gate: {twoq_gate}")

    BAD_READOUT_ERROR_THRESHOLD = 0.1
    BAD_TWOQ_GATE_ERROR_THRESHOLD = 0.1
    bad_readout_qubits = [
        q
        for q in range(backend.num_qubits)
        if backend.target["measure"][(q,)].error > BAD_READOUT_ERROR_THRESHOLD
    ]
    bad_twoqgate_edges = [
        qpair
        for qpair in backend.target["cz"]
        if backend.target["cz"][qpair].error > BAD_TWOQ_GATE_ERROR_THRESHOLD
    ]
    print("Bad readout qubits:", bad_readout_qubits)
    print("Bad CZ gates:", bad_twoqgate_edges)

    # coupling_mapからエッジリストを取得してNetworkXグラフを作成
    coupling_map = backend.coupling_map
    edges = list(coupling_map.get_edges())
    # 悪いエッジを除外
    edges = [
        e
        for e in edges
        if e not in bad_twoqgate_edges and (e[1], e[0]) not in bad_twoqgate_edges
    ]
    # 悪いノードを含むエッジを除外
    edges = [
        e
        for e in edges
        if e[0] not in bad_readout_qubits and e[1] not in bad_readout_qubits
    ]

    # NetworkXグラフを作成
    g_nx = nx.Graph()
    g_nx.add_edges_from(edges)

    # paths = rx.all_pairs_all_simple_paths(
    #     g,
    #     min_depth=n_qubits,
    #     cutoff=n_qubits,
    # )
    # paths = flatten(
    #     paths, cutoff=25
    # )  # If you have time, you could set a larger cutoff.

    # メモリ効率の良いDFS探索を使用
    # 40量子ビットの場合、all_pairs_all_simple_pathsはメモリ不足でkillされる可能性がある
    print(f"Searching for paths of length {n_qubits} using DFS...")
    max_candidate_paths = 1_000_000  # メモリ使用量を制限
    paths = find_paths_dfs(g_nx, n_qubits, max_paths=max_candidate_paths)

    if not paths:
        raise Exception(
            f"No qubit chain with length={n_qubits} exists in {backend.name}. Try smaller n_qubits."
        )

    print(f"Selecting the best from {len(paths)} candidate paths")

    best_qubit_chain = max(
        paths,
        key=partial(
            path_fidelity, g_nx=g_nx, correct_by_duration=True, readout_scale=1.0
        ),
    )
    assert len(best_qubit_chain) == n_qubits
    print(
        f"Predicted (best possible) process fidelity: {path_fidelity(best_qubit_chain, g_nx)}"
    )
    print(f"Best qubit chain: {best_qubit_chain}")
    qubit_color = []
    for i in range(backend.num_qubits):
        if i in best_qubit_chain:
            qubit_color.append("#ff00dd")  # pink
        elif i in bad_readout_qubits:
            qubit_color.append("#000000")  # black
        else:
            qubit_color.append("#8c00ff")  # purple
    line_color = []
    for e in backend.target.build_coupling_map().get_edges():
        if e in bad_twoqgate_edges:
            line_color.append("#ffffff")  # white
        else:
            line_color.append("#888888")  # gray

    # 保存先のディレクトリを作成
    results_path = f"results/dataset/{n_qubits}Q"
    os.makedirs(results_path, exist_ok=True)
    plot_gate_map(
        backend,
        qubit_color=qubit_color,
        line_color=line_color,
        qubit_size=60,
        font_size=30,
        figsize=(24, 24),
    ).savefig(results_path + "/gate_map.pdf")
    with open(results_path + "/best_qubit_chain.txt", "w") as f:
        f.write("\n".join(map(str, best_qubit_chain)))
