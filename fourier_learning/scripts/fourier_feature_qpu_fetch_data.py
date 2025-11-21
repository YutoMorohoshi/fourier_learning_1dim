import sys
import os
import argparse
from qiskit_ibm_runtime import QiskitRuntimeService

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

    # Change this to the date and time of the features you want to fetch.
    dt_now = "2025-11-22T00:30:52.200479"

    # Use IBM Quantum backend.
    # matrix product state simulator
    backend_qpu, _, _ = setup_backend(qpu_name="ibm_kobe")

    # Save the account (for first time)
    # QiskitRuntimeService.save_account(
    #     token="your_token",
    #     instance="your_instance",
    #     name="YutoMorohoshiOsakaU",
    #     set_as_default=False,
    #     overwrite=True,
    # )

    # Load the account
    service = QiskitRuntimeService(name="YutoMorohoshiOsakaU")

    # Load the job ids
    job_ids_path = f"results/fourier_feature_qpu/{n_qubits}Q/{dt_now}/job_ids.txt"
    with open(job_ids_path, "r") as f:
        job_ids = [line.strip() for line in f.readlines()]

    jobs = []
    # Check whether all jobs are completed
    for job_id in job_ids:
        job = service.job(job_id)
        if job.status() != "DONE":
            raise ValueError(f"Job {job_id} is {job.status()}, not DONE")
        jobs.append(job)
    # Load the features
    results_path = f"results/fourier_feature_qpu/{n_qubits}Q/{dt_now}"
    config = get_config(n_qubits)
    features_df = get_features(config, jobs, save_path=results_path)

    # Save the DataFrame
    features_df.to_json(f"{results_path}/features.json", orient="records", indent=4)
