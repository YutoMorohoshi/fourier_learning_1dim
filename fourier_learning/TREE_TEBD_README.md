# Tree構造の虚時間TEBD計算

この実装は、tree構造のグラフオブジェクトの各エッジに重みJ_{uv}が設定されているハイゼンベルグハミルトニアンに対して、虚時間TEBD（Time-Evolving Block Decimation）を実行し、overlap <ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>を計算します。

## ファイル構成

- `utils/tree_imaginary_tebd.py`: メインの実装ファイル
- `utils/calc_expected_value_2dim.py`: 既存の実装を更新（tree構造の重みを考慮）
- `scripts/tree_tebd_demo.py`: デモンストレーションスクリプト

## 使用方法

### 基本的な使用方法

```python
from utils.tree_imaginary_tebd import calculate_tree_imaginary_tebd, create_random_j_values
from utils.hamil.get_2dim_hamil import get_2dim_graph

# パラメータ設定
n_qubits = 12
beta = 1.0
dt = 0.01
seed = 42

# Tree構造のグラフを取得
tree = get_2dim_graph(n_qubits)

# ランダムな結合定数を生成
J_values = create_random_j_values(tree, n_qubits, seed)

# 虚時間TEBD計算を実行
expected_value = calculate_tree_imaginary_tebd(
    J_values=J_values,
    tree=tree,
    n_qubits=n_qubits,
    beta=beta,
    dt=dt,
    seed=seed
)

print(f"Overlap <ψ₀|exp(-βH)|ψ₀> = {expected_value:.6f}")
```

### デモンストレーションの実行

```bash
cd fourier_learning
python scripts/tree_tebd_demo.py
```

## 実装の詳細

### 初期状態

初期状態は以下のように設定されます：
```
|ψ₀⟩ = |0011...1100⟩
```
- 中心の量子ビット（n_qubits//2個）は "down" 状態（|1⟩）
- 両端の量子ビット（各n_qubits//4個）は "up" 状態（|0⟩）

### 虚時間発展

以下の計算を実行します：
```
|ψ'⟩ = exp(-β/2 * H) |ψ₀⟩
```

ここで、Hはtree構造のハイゼンベルグハミルトニアン：
```
H = Σ_{<i,j>} J_{ij} (Sx_i Sx_j + Sy_i Sy_j + Sz_i Sz_j)
```

### 期待値の計算

最終的に以下のoverlapを計算します：
```
<ψ'|ψ'> = <ψ₀|exp(-β * H)|ψ₀>
```

## パラメータ

- `n_qubits`: 量子ビット数（デフォルト: 12）
- `beta`: 逆温度パラメータ（デフォルト: 1.0）
- `dt`: 時間刻み（デフォルト: 0.01）
- `seed`: ランダムシード（デフォルト: 42）

## 出力

- `expected_value`: overlap <ψ₀|exp(-βH)|ψ₀>の値
- 計算時間
- 各エッジの結合定数

## 注意事項

1. この実装はtree構造のみを対象としています
2. 各エッジの重みJ_{uv}は個別に設定可能です
3. TenPyライブラリを使用してMPS（Matrix Product State）で計算を行います
4. 大きなシステムでは計算時間が長くなる可能性があります

## 依存関係

- tenpy
- numpy
- rustworkx
- qiskit
- qiskit-ibm-runtime
