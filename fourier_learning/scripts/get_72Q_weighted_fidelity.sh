for fidelities_dummy in 0.2 0.4 0.6 0.8 1.0; do
    uv run fourier_learning/scripts/get_fidelity.py --n_qubits 72 --error_type 2q --fidelities_dummy $fidelities_dummy
done