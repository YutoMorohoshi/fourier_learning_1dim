import json
import os


def save_circuit_info(circuit, exec_circuit, results_path, sample_i, feature_k):
    """
    回路の情報（depth、count_ops）をJSONファイルに保存する関数

    Args:
        circuit: 元の回路
        exec_circuit: トランスパイル後の回路
        results_path: 結果を保存するディレクトリのパス
        sample_i: サンプル番号
        feature_k: フィーチャー番号
    """
    # ディレクトリが存在しない場合は作成
    os.makedirs(results_path, exist_ok=True)

    # 元の回路の情報を保存
    with open(results_path + "circuit_depth.json", "a", encoding="utf-8") as f:
        depth = {"sample": sample_i, "feature": feature_k, "depth": circuit.depth()}
        json.dump(depth, f, indent=4)

    with open(results_path + "circuit_count_ops.json", "a", encoding="utf-8") as f:
        count_ops = {
            "sample": sample_i,
            "feature": feature_k,
            "count_ops": circuit.count_ops(),
        }
        json.dump(count_ops, f, indent=4)

    # トランスパイル後の回路の情報を保存
    with open(results_path + "exec_circuit_depth.json", "a", encoding="utf-8") as f:
        depth = {
            "sample": sample_i,
            "feature": feature_k,
            "depth": exec_circuit.depth(),
        }
        json.dump(depth, f, indent=4)

    with open(results_path + "exec_circuit_count_ops.json", "a", encoding="utf-8") as f:
        count_ops = {
            "sample": sample_i,
            "feature": feature_k,
            "count_ops": exec_circuit.count_ops(),
        }
        json.dump(count_ops, f, indent=4)
