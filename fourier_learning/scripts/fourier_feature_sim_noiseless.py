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
from utils.get_config import get_config
from utils.run_job import run_job
from utils.get_features import get_features
from utils.setup_backend import setup_backend

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits

    # matrix product state simulator
    backend_qpu, backend_mps_noiseless, _ = setup_backend(
        qpu_name="ibm_kobe", method="matrix_product_state"
    )

    # Path for saving the features
    results_path = f"results/fourier_feature_sim_noiseless/{n_qubits}Q/"

    # Calculate Fourier feature
    config = get_config(n_qubits)

    # For simulator, we need job instances instead of job ids
    # progress is saved to results/fourier_feature_sim_noiseless/{n_qubits}Q/temp_progress.txt
    _, jobs, _ = run_job(
        config,
        backend_qpu=backend_qpu,
        backend=backend_mps_noiseless,
        sim_type="noiseless",
    )

    features_df = get_features(config, jobs, save_path=results_path)

    # Save the DataFrame
    features_df.to_json(f"{results_path}/features.json", orient="records", indent=4)
