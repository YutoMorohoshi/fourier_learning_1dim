import sys
import os
import argparse

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.append(os.path.join(project_root, "fourier_learning"))
from utils.setup_backend import setup_backend
from utils.run_job import run_job
from utils.get_features import get_features
from utils.get_config import get_config

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    # matrix product state simulator
    backend_qpu, backend_mps_noiseless, backend_mps_noisy = setup_backend(
        qpu_name="ibm_kobe", method="matrix_product_state"
    )

    # Path for saving the features
    results_path = f"results/fourier_feature_sim_noisy/{n_qubits}Q"

    # Calculate Fourier feature
    config = get_config(n_qubits, backend_mps_noisy)

    # For simulator, we need job instances instead of job ids
    # progress is saved to results/fourier_feature_sim_noisy/temp_progress.txt
    _, jobs, _ = run_job(config, backend_qpu, sim_type="noisy")

    features_df = get_features(config, jobs, save_path=results_path)

    # Save the DataFrame
    features_df.to_json(f"{results_path}/features.json", orient="records", indent=4)
