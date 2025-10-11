#!/usr/bin/env python3
"""
Tree構造に対応したTenPyのカスタムLatticeクラス
"""

from tenpy.models.lattice import Chain
from tenpy.networks.site import SpinHalfSite


class TreeLattice(Chain):
    """
    Tree構造を表現するカスタムLatticeクラス
    Chainクラスを継承して、tree構造の接続関係を追加
    """

    def __init__(self, tree, n_qubits, site_class=SpinHalfSite, **kwargs):
        """
        Tree構造のLatticeを初期化

        Args:
            tree: rustworkxのPyDiGraphオブジェクト（tree構造）
            n_qubits (int): 量子ビット数
            site_class: サイトクラス（デフォルトはSpinHalfSite）
            **kwargs: その他のLatticeパラメータ
        """
        self.tree = tree
        self.n_qubits = n_qubits

        # ノードマッピングを作成
        self.node_mapping = self._create_node_mapping()

        # Chainクラスを初期化（1次元鎖として扱う）
        # conserveパラメータをsite_classに渡す
        site_kwargs = {k: v for k, v in kwargs.items() if k in ["conserve"]}
        lattice_kwargs = {k: v for k, v in kwargs.items() if k not in ["conserve"]}

        super().__init__(L=n_qubits, site=site_class(**site_kwargs), **lattice_kwargs)

        # Tree構造の接続関係を設定
        self._setup_tree_connections()

    def _create_node_mapping(self):
        """物理ノード番号を論理量子ビット番号にマッピング"""
        nodes = list(self.tree.node_indices())
        if len(nodes) > self.n_qubits:
            nodes = nodes[: self.n_qubits]

        return {
            physical_node: logical_qubit
            for logical_qubit, physical_node in enumerate(nodes)
        }

    def _setup_tree_connections(self):
        """Tree構造の接続関係を設定"""
        # 各サイトの近傍情報を格納する辞書
        self.neighbors = {}

        # 各サイトの近傍を初期化
        for i in range(self.n_qubits):
            self.neighbors[i] = []

        # Tree構造のエッジから近傍関係を構築
        for physical_i, physical_j in self.tree.edge_list():
            if physical_i in self.node_mapping and physical_j in self.node_mapping:
                logical_i = self.node_mapping[physical_i]
                logical_j = self.node_mapping[physical_j]

                # 双方向の接続を追加
                if logical_j not in self.neighbors[logical_i]:
                    self.neighbors[logical_i].append(logical_j)
                if logical_i not in self.neighbors[logical_j]:
                    self.neighbors[logical_j].append(logical_i)

    def nearest_neighbors(self, u, v):
        """
        2つのサイトが近傍かどうかを判定

        Args:
            u, v: サイトのインデックス

        Returns:
            bool: 近傍の場合True
        """
        return v in self.neighbors.get(u, [])

    def get_neighbors(self, u):
        """
        指定されたサイトの近傍サイトのリストを取得

        Args:
            u: サイトのインデックス

        Returns:
            list: 近傍サイトのインデックスのリスト
        """
        return self.neighbors.get(u, [])

    def get_all_edges(self):
        """
        Tree構造のすべてのエッジを取得

        Returns:
            list: (u, v)のタプルのリスト
        """
        edges = []
        for u in range(self.n_qubits):
            for v in self.neighbors[u]:
                if u < v:  # 重複を避ける
                    edges.append((u, v))
        return edges
