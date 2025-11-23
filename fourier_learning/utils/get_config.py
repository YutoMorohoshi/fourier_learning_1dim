import numpy as np
import pandas as pd


def get_config(n_qubits):
    """
    Fourier feature計算用のconfigを生成する共通関数

    Args:
        n_qubits (int): 量子ビット数
    Returns:
        dict: config辞書
    """
    # 定数設定
    C = 3
    n_samples = 300
    n_shots = 1000
    threshold = None

    if n_qubits == 12:
        threshold = 0.6
        df_n_step = pd.read_json(
            f"results/trotter_step/12Q/threshold{threshold:.2f}/optimal_n_step.json",
            orient="records",
        )
        n_features = len(df_n_step)
        times = df_n_step["t"].values
        n_step_array = df_n_step["n_step"].values
    elif n_qubits == 32:
        n_features = 12
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)
        n_step_array = np.linspace(1, 4, n_features)
        n_step_array = [round(x) for x in n_step_array]
    elif n_qubits == 40:
        n_features = 12
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)
        n_step_array = np.linspace(1, 5, n_features)
        n_step_array = [round(x) for x in n_step_array]
    elif n_qubits == 72:
        n_features = 12
        times = np.linspace(0, np.pi / C * (n_features - 1), n_features)
        n_step_array = np.linspace(1, 9, n_features)
        n_step_array = [round(x) for x in n_step_array]
    else:
        raise ValueError(
            f"n_qubits: {n_qubits} is not supported. Please use n_qubits 12, 32, 40, or 72."
        )

    print(f"n_qubits: {n_qubits}")
    print(f"C: {C}")
    print(f"threshold: {threshold}")
    print(f"n_samples: {n_samples}")
    print(f"n_shots: {n_shots}")
    print(f"n_features: {n_features}")
    print(f"times: {times}")
    print(f"n_step_array: {n_step_array}")

    # Load dataset (orient="records")
    df_dataset = pd.read_json(
        f"results/dataset/{n_qubits}Q/dataset.json",
        orient="records",
    )
    all_Js = df_dataset["Js"].values
    all_expected_values = df_dataset["expected_value"].values
    n_samples = len(all_Js)

    # Calculate Fourier feature
    config = {
        "n_qubits": n_qubits,
        "n_samples": n_samples,
        "n_shots": n_shots,
        "n_features": n_features,
        "times": times,
        "all_Js": all_Js,
        "n_step_array": n_step_array,
        "all_expected_values": all_expected_values,
    }

    return config
