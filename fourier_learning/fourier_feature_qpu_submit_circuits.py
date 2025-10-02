import sys
import os
import argparse
import pickle

# プロジェクトのルートディレクトリを取得
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

# パッケージのルートディレクトリをパスに追加
sys.path.append(os.path.join(project_root, "fourier_learning"))
from utils.setup_backend import setup_backend
from utils.run_job import run_job
from utils.get_config import get_config

import warnings

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_qubits", type=int, default=12, required=True)
    args = parser.parse_args()
    n_qubits = args.n_qubits
    results_path = f"results/fourier_feature_qpu/{n_qubits}Q"

    # Use IBM Quantum backend.
    # matrix product state simulator
    backend_qpu, _, _ = setup_backend(qpu_name="ibm_kobe")

    # Path for saving the features
    results_path = f"results/fourier_feature_qpu/{n_qubits}Q"

    # Calculate Fourier feature
    config = get_config(n_qubits, backend_qpu)

    # backend のデータ を取得し、保存
    os.makedirs(results_path, exist_ok=True)
    with open(f"{results_path}/backend_target.pkl", "wb") as f:
        pickle.dump(backend_qpu.target, f)

    # For QPU, we need batch instance and job_ids instead of job instances
    batch, _, job_ids = run_job(config, backend_qpu, sim_type="qpu")

    with open(f"{results_path}/job_ids.json", "w", encoding="utf-8") as f:
        for job_id in job_ids:
            f.write(f"{job_id}\n")
