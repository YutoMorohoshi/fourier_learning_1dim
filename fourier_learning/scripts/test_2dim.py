import os
import sys
import argparse

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.insert(0, project_root)

# 相対インポートを使用
from utils.hamil.get_2dim_hamil import get_2dim_graph


def imaginary_tebd(n_qubits: int):
    # グラフ作成
    tree = get_2dim_graph(n_qubits)

    print(tree.edge_list())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    imaginary_tebd(n_qubits=n_qubits)
