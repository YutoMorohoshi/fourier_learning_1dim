#!/usr/bin/env python3
"""
Tree構造の虚時間TEBD計算のデモンストレーションスクリプト

このスクリプトは、tree構造のグラフオブジェクトの各エッジに重みJ_{uv}が設定されている
ハイゼンベルグハミルトニアンに対して、虚時間TEBDを実行し、
overlap <ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>を計算します。
"""

import sys
import os
import numpy as np
import time

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from utils.tree_imaginary_tebd import (
    calculate_tree_imaginary_tebd,
    create_random_j_values,
)
from utils.hamil.get_2dim_hamil import get_2dim_graph


def demo_tree_tebd():
    """Tree構造の虚時間TEBD計算のデモンストレーション"""

    print("=" * 60)
    print("Tree構造の虚時間TEBD計算デモンストレーション")
    print("=" * 60)

    # パラメータ設定
    n_qubits = 12
    beta = 1.0
    dt = 0.01
    seed = 42

    print(f"設定:")
    print(f"  量子ビット数: {n_qubits}")
    print(f"  逆温度 β: {beta}")
    print(f"  時間刻み dt: {dt}")
    print(f"  ランダムシード: {seed}")
    print()

    # Step 1: Tree構造のグラフを取得
    print("Step 1: Tree構造のグラフを生成中...")
    start_time = time.time()
    tree = get_2dim_graph(n_qubits)
    graph_time = time.time() - start_time
    print(f"  グラフ生成完了 (所要時間: {graph_time:.2f}秒)")
    print(f"  エッジ数: {len(tree.edge_list())}")
    print()

    # Step 2: ランダムな結合定数を生成
    print("Step 2: ランダムな結合定数を生成中...")
    J_values = create_random_j_values(tree, n_qubits, seed)
    print(f"  生成された結合定数の数: {len(J_values)}")
    print("  結合定数の例:")
    for (u, v), J in list(J_values.items())[:5]:
        print(f"    Edge ({u}, {v}): J = {J:.3f}")
    if len(J_values) > 5:
        print(f"    ... (他 {len(J_values) - 5} 個)")
    print()

    # Step 3: 虚時間TEBD計算を実行
    print("Step 3: 虚時間TEBD計算を実行中...")
    print("  初期状態: |ψ₀⟩ = |0011...1100⟩ (center qubits are 1 and the rest are 0)")
    print("  計算: |ψ'⟩ = exp(-β/2 * H) |ψ₀⟩")
    print("  目標: overlap <ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>")
    print()

    start_time = time.time()
    expected_value = calculate_tree_imaginary_tebd(
        J_values=J_values, tree=tree, n_qubits=n_qubits, beta=beta, dt=dt, seed=seed
    )
    total_time = time.time() - start_time

    print()
    print("=" * 60)
    print("計算結果")
    print("=" * 60)
    print(f"Overlap <ψ₀|exp(-βH)|ψ₀> = {expected_value:.6f}")
    print(f"総計算時間: {total_time:.2f}秒")
    print()

    # 結果の解釈
    print("結果の解釈:")
    print("  - この値は、初期状態|ψ₀⟩から虚時間発展exp(-βH)を")
    print("    適用した後の状態の重複度を表します。")
    print("  - β=1.0の場合、この値は有限温度での期待値に関連します。")
    print("  - 値が大きいほど、初期状態がハミルトニアンの基底状態に")
    print("    近いことを示します。")

    return expected_value


def demo_custom_j_values():
    """カスタムの結合定数を使用したデモンストレーション"""

    print("\n" + "=" * 60)
    print("カスタム結合定数を使用したデモンストレーション")
    print("=" * 60)

    # パラメータ設定
    n_qubits = 8  # より小さなシステムでテスト
    beta = 0.5
    dt = 0.01
    seed = 123

    print(f"設定:")
    print(f"  量子ビット数: {n_qubits}")
    print(f"  逆温度 β: {beta}")
    print(f"  時間刻み dt: {dt}")
    print()

    # Tree構造のグラフを取得
    tree = get_2dim_graph(n_qubits)

    # カスタムの結合定数を設定
    # 例: 特定のパターンの結合定数
    J_values = {}
    np.random.seed(seed)

    # 物理ノード番号を論理量子ビット番号にマッピング
    nodes = list(tree.node_indices())
    if len(nodes) > n_qubits:
        nodes = nodes[:n_qubits]

    node_mapping = {
        physical_node: logical_qubit
        for logical_qubit, physical_node in enumerate(nodes)
    }

    # カスタムパターン: 中心のエッジは強い結合、外側は弱い結合
    for physical_i, physical_j in tree.edge_list():
        if physical_i in node_mapping and physical_j in node_mapping:
            logical_i = node_mapping[physical_i]
            logical_j = node_mapping[physical_j]

            # 中心からの距離に基づいて結合定数を設定
            center = n_qubits // 2
            distance = min(abs(logical_i - center), abs(logical_j - center))

            if distance == 0:
                J = 1.0  # 中心のエッジ
            elif distance == 1:
                J = 0.5  # 隣接エッジ
            else:
                J = 0.1  # 外側のエッジ

            J_values[(logical_i, logical_j)] = J

    print("カスタム結合定数:")
    for (u, v), J in J_values.items():
        print(f"  Edge ({u}, {v}): J = {J:.3f}")
    print()

    # 虚時間TEBD計算を実行
    expected_value = calculate_tree_imaginary_tebd(
        J_values=J_values, tree=tree, n_qubits=n_qubits, beta=beta, dt=dt, seed=seed
    )

    print(f"\n結果: Overlap <ψ₀|exp(-βH)|ψ₀> = {expected_value:.6f}")

    return expected_value


if __name__ == "__main__":
    # メインのデモンストレーション
    result1 = demo_tree_tebd()

    # カスタム結合定数のデモンストレーション
    result2 = demo_custom_j_values()

    print("\n" + "=" * 60)
    print("デモンストレーション完了")
    print("=" * 60)
    print(f"ランダム結合定数の結果: {result1:.6f}")
    print(f"カスタム結合定数の結果: {result2:.6f}")
