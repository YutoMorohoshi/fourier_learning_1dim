#!/usr/bin/env python3
"""
Tree構造の虚時間TEBD計算と解析を実行するメインスクリプト

このスクリプトはtree構造のみを対象とし、
grid構造等の他の構造には対応していません。
"""

import sys
import os
import numpy as np
import time
from tenpy.networks.mps import MPS
from tenpy.algorithms.tebd import TEBDEngine

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from .hamil.tree_model import TreeHeisenbergModel


def calculate_expected_value_2dim(
    J_values, tree, n_qubits=12, beta=1.0, dt=0.01, seed=42
):
    """2次元Tree構造の期待値を計算する関数

    Args:
        J_values (dict): エッジの結合定数辞書 {(u, v): J_value}
        tree: Tree構造のグラフオブジェクト
        n_qubits (int): 量子ビット数
        beta (float): 逆温度パラメータ
        dt (float): 時間刻み
        seed (int): ランダムシード

    Returns:
        float: overlap <ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>
    """

    # ランダムシードを設定
    np.random.seed(seed)

    print(
        f"Tree構造に基づく虚時間TEBD計算を開始します (n_qubits={n_qubits}, beta={beta})"
    )

    for (u, v), J in J_values.items():
        print(f"Edge ({u}, {v}): J = {J:.3f}")

    # Tree構造に対応したカスタムモデルを作成
    # 各エッジの結合定数を個別に使用
    model_params = {
        "tree": tree,
        "n_qubits": n_qubits,
        "J_values": J_values,
        "conserve": "Sz",  # conserve the Sz component of the total spin
        "bc_MPS": "finite",
    }

    # TreeHeisenbergModelを作成
    model = TreeHeisenbergModel(model_params)

    # 初期状態を作成 |ψ₀⟩ = |0011...1100⟩ (center qubits are 1 and the rest are 0)
    product_state = (
        ["up"] * (n_qubits // 4) + ["down"] * (n_qubits // 2) + ["up"] * (n_qubits // 4)
    )
    print(f"初期状態: {product_state}")

    # MPSを作成
    psi = MPS.from_product_state(model.lat.mps_sites(), product_state, "finite")

    # TEBDエンジンを設定
    tebd_params = {
        "trunc_params": {
            "chi_max": 100,
            "svd_min": 1e-8,
        },
    }
    engine = TEBDEngine(psi, model, tebd_params)

    print("虚時間TEBDを実行中...")
    print(f"β/2 = {beta/2:.3f}, dt = {dt:.3f}, ステップ数 = {int(beta/2/dt)}")

    # calculate |ψ'⟩ = exp(-β/2 * H) |ψ₀⟩
    start = time.time()
    for _ in range(int(beta / 2 / dt)):
        engine.calc_U(order=2, delta_t=dt, type_evo="imag")
        engine.update_imag(N_steps=1)
    end = time.time()
    elapsed_time = end - start
    print(f"Elapsed time for TEBD: {elapsed_time:.2f}[s]")

    # calculate the expected value as overlap of |ψ'⟩, i.e., <ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>
    expected_value = engine.psi.overlap(engine.psi)
    print(f"Expected value <ψ₀|exp(-βH)|ψ₀> = {expected_value:.6f}")

    return expected_value
