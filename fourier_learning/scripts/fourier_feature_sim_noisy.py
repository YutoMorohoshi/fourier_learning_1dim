import sys
import os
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
from utils.get_config import get_config, get_p_error_list
from utils.run_job import run_job
from utils.get_features import get_features
from utils.setup_backend import setup_backend

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    parser.add_argument("--error_type", type=str, default="2q", required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    error_type = args.error_type

    p_error_list = get_p_error_list()

    for p_error in p_error_list:
        # matrix product state simulator
        backend_qpu, backend_sim_noisy = setup_backend(
            qpu_name="ibm_kobe",
            error_type=error_type,
            p_error=p_error,
        )

        # Path for saving the features
        results_path = f"results/noisy/{n_qubits}Q/{error_type}/{p_error}/"

        # Calculate Fourier feature
        config = get_config(n_qubits)

        # For simulator, we need job instances instead of job ids
        _, jobs, _ = run_job(
            config,
            backend_qpu=backend_qpu,
            backend=backend_sim_noisy,
            sim_type="noisy",
        )

        features_df = get_features(config, jobs, save_path=results_path)

        # Save the DataFrame
        features_df.to_json(f"{results_path}/features.json", orient="records", indent=4)
