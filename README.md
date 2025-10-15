# Fourier Learning Project

このプロジェクトは、量子コンピューティングにおけるフーリエ特徴量の学習に関する研究プロジェクトです。

## 概要

このプロジェクトでは、2次元Tree構造に基づくハイゼンベルグハミルトニアンを使用して、量子ビットの深さに基づいたノード選択と可視化を行います。

## 主要機能

- **2D Tree構造の生成**: IBM Quantumのバックエンドから最適なTree構造を生成
- **深さベースのノード選択**: 深さが1番浅いノードから順にn_qubits/2個を選択
- **可視化**: gate_map.pdfとtree.pdfの生成
- **データ出力**: tree_info.jsonとして構造化されたデータを出力

## セットアップ

### 必要な依存関係

```bash
pip install qiskit qiskit-ibm-runtime rustworkx numpy matplotlib
```

### IBM Quantumアカウントの設定

1. [IBM Quantum](https://quantum-computing.ibm.com/)でアカウントを作成
2. APIトークンを取得
3. 以下のコマンドで認証情報を保存：

```python
from qiskit_ibm_runtime import QiskitRuntimeService
service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")
```

## 使用方法

### test_2dim.py の実行

```bash
# 8量子ビットで実行
uv run fourier_learning/scripts/test_2dim.py --n_qubits 8

# 12量子ビットで実行
uv run fourier_learning/scripts/test_2dim.py --n_qubits 12

# 40量子ビットで実行
uv run fourier_learning/scripts/test_2dim.py --n_qubits 40
```

### 引数

- `--n_qubits`: 使用する量子ビット数（必須）

### 出力ファイル

実行すると、`results/gate_map/{n_qubits}Q/2dim/` ディレクトリに以下のファイルが生成されます：

#### 1. gate_map.pdf
- IBM Quantumバックエンドの量子ビット配置図
- 赤色: 深さが1番浅いノード（|1>ノード）
- ピンク色: その他の選択された量子ビット
- 紫色: その他の量子ビット
- 黒色: 不良な量子ビット

#### 2. tree.pdf
- Tree構造の可視化
- 赤色: 深さが1番浅いノード（|1>ノード）
- ピンク色: その他のノード

#### 3. tree_info.json
構造化されたデータファイル：

```json
{
  "n_qubits": 8,
  "one_nodes": [96, 102, 103, 104],
  "couplings": [
    {
      "edge": [103, 104],
      "J": -0.250919762305275
    },
    {
      "edge": [103, 102],
      "J": 0.9014286128198323
    }
  ]
}
```

### データ構造の説明

- `n_qubits`: 使用した量子ビット数
- `one_nodes`: 深さが1番浅いノード（昇順でソート済み）
- `couplings`: エッジとその結合定数Jのリスト
  - `edge`: エッジの両端のノード番号
  - `J`: そのエッジの結合定数（-1.0から1.0のランダム値で、総和が 1 になるように正規化されている）

## アルゴリズムの詳細

### 1. バックエンドからの最適化
- 介在的中心性（Betweenness Centrality）が最も高い量子ビットをルートとして選択
- エラー率が閾値以上の量子ビットとエッジを除外

### 2. Tree構造の構築
- BFS（幅優先探索）を使用してTree構造を構築
- 指定された量子ビット数に制限

### 3. 深さベースのノード選択
- ルートノード（深さ0）から開始
- 深さが1番浅いノードから順にn_qubits/2個を選択
- 選択されたノードを|1>ノードとして赤色で表示

## トラブルシューティング

### よくある問題

1. **IBM Quantum認証エラー**
   - APIトークンが正しく設定されているか確認
   - インターネット接続を確認

2. **Graphvizエラー**
   - Graphvizがインストールされているか確認：
   ```bash
   # macOS
   brew install graphviz
   
   # Ubuntu/Debian
   sudo apt-get install graphviz
   ```

3. **メモリ不足**
   - 大きな量子ビット数（40以上）では十分なメモリを確保

## ライセンス

このプロジェクトは研究目的で作成されています。

## 貢献

バグ報告や機能追加の提案は、GitHubのIssuesページでお知らせください。
