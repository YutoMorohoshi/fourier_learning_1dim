#!/usr/bin/env python3
"""
Tree構造に対応したTenPyのカスタムModelクラス
"""

from tenpy.models.model import CouplingModel
from utils.hamil.tree_lattice import TreeLattice


class TreeHeisenbergModel(CouplingModel):
    """
    Tree構造のハイゼンベルグモデル
    """

    def __init__(self, model_params):
        """
        Tree構造のハイゼンベルグモデルを初期化

        Args:
            model_params (dict): モデルパラメータ
                - tree: rustworkxのPyDiGraphオブジェクト
                - n_qubits (int): 量子ビット数
                - J_values (dict): エッジの結合定数 {(u, v): J_value}
                - conserve (str): 保存量（デフォルト: "Sz"）
                - bc_MPS (str): MPS境界条件（デフォルト: "finite"）
        """
        # パラメータを設定
        self.tree = model_params.get("tree")
        self.n_qubits = model_params.get("n_qubits", 12)
        self.J_values = model_params.get("J_values", {})
        self.conserve = model_params.get("conserve", "Sz")
        self.bc_MPS = model_params.get("bc_MPS", "finite")

        # Tree構造のLatticeを作成
        self.lattice = TreeLattice(
            tree=self.tree, n_qubits=self.n_qubits, conserve=self.conserve
        )

        # 親クラスを初期化
        CouplingModel.__init__(self, self.lattice)

    def _add_hamiltonian_terms(self):
        """ハミルトニアンの項を追加"""
        # 各エッジに対してハイゼンベルグ相互作用を追加
        for physical_i, physical_j in self.tree.edge_list():
            if (
                physical_i in self.lattice.node_mapping
                and physical_j in self.lattice.node_mapping
            ):
                logical_i = self.lattice.node_mapping[physical_i]
                logical_j = self.lattice.node_mapping[physical_j]

                # 結合定数を取得
                edge = (physical_i, physical_j)
                reverse_edge = (physical_j, physical_i)

                if edge in self.J_values:
                    J = self.J_values[edge]
                elif reverse_edge in self.J_values:
                    J = self.J_values[reverse_edge]
                else:
                    J = 1.0  # デフォルト値

                # ハイゼンベルグ相互作用を追加
                # H = J * (Sx_i * Sx_j + Sy_i * Sy_j + Sz_i * Sz_j)
                self.add_coupling(
                    J, logical_i, "Sx", logical_j, "Sx", plus_hc=False, dx=0
                )
                self.add_coupling(
                    J, logical_i, "Sy", logical_j, "Sy", plus_hc=False, dx=0
                )
                self.add_coupling(
                    J, logical_i, "Sz", logical_j, "Sz", plus_hc=False, dx=0
                )

    def init_sites(self, model_params):
        """サイトを初期化"""
        # このメソッドはCouplingModelで自動的に呼ばれる
        # 実際のサイト初期化はTreeLatticeで行われる
        return self.lattice.site

    def init_terms(self, model_params):
        """項を初期化"""
        # このメソッドはCouplingModelで自動的に呼ばれる
        # 実際の項の追加は_add_hamiltonian_termsで行われる
        self._add_hamiltonian_terms()

        # H_bondを生成（TEBDに必要）
        self.init_H_bond()

    def calc_energy(self, psi):
        """
        状態のエネルギーを計算

        Args:
            psi: MPS状態

        Returns:
            float: エネルギー期待値
        """
        return self.H_MPO.expectation_value(psi)

    def calc_energy_per_site(self, psi):
        """
        サイトあたりのエネルギーを計算

        Args:
            psi: MPS状態

        Returns:
            float: サイトあたりのエネルギー
        """
        return self.calc_energy(psi) / self.n_qubits
