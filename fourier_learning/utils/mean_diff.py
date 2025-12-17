from utils.post_process import get_probs


def get_mean_diff(n_qubits, error_type, p_error):
    (
        probs_phase0_sim_noisy,
        probs_phase1_sim_noisy,
        probs_phase2_sim_noisy,
        probs_phase3_sim_noisy,
    ) = get_probs(n_qubits, "noisy", error_type, p_error, is_DataFrame=True)
    (
        probs_phase0_sim_noiseless,
        probs_phase1_sim_noiseless,
        probs_phase2_sim_noiseless,
        probs_phase3_sim_noiseless,
    ) = get_probs(n_qubits, "noiseless", is_DataFrame=True)

    diff_abs_phase0 = (probs_phase0_sim_noiseless - probs_phase0_sim_noisy).abs()
    diff_abs_phase1 = (probs_phase1_sim_noiseless - probs_phase1_sim_noisy).abs()
    diff_abs_phase2 = (probs_phase2_sim_noiseless - probs_phase2_sim_noisy).abs()
    diff_abs_phase3 = (probs_phase3_sim_noiseless - probs_phase3_sim_noisy).abs()

    return (
        diff_abs_phase0.mean().mean(),
        diff_abs_phase1.mean().mean(),
        diff_abs_phase2.mean().mean(),
        diff_abs_phase3.mean().mean(),
    )
