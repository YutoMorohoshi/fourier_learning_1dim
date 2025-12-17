import pandas as pd
from pycaret.regression import RegressionExperiment
from sklearn.metrics import r2_score


def calculate_R2(n_qubits, sim_type, error_type=None, p_error=None):
    if error_type:
        path = f"results/{sim_type}/{n_qubits}Q/{error_type}/{p_error}/"
    else:
        path = f"results/{sim_type}/{n_qubits}Q/"
    train_size = 0.8
    session_id = 41
    sort = "MSE"

    feature_df = pd.read_json(path + "features.json")

    experiment = RegressionExperiment()
    experiment.setup(
        data=feature_df,
        target="expected_value",
        ignore_features=["sample_id"],
        train_size=train_size,
        session_id=session_id,
        use_gpu=True,
    )
    # best model
    # model = experiment.compare_models(turbo=True, sort=sort, verbose=False)

    # linear regression
    model = experiment.create_model("lr")
    model_name = model.__class__.__name__

    pred = experiment.predict_model(model)
    x = pred["expected_value"].values.reshape(-1, 1)
    y = pred["prediction_label"].values
    r2 = r2_score(x, y)

    # experiment.plot_model(model, plot="error")
    # experiment.plot_model(model, plot="feature")

    return r2, model_name


def calculate_R2_list(n_qubits, sim_type, error_type=None, p_errors=None):
    r2s = []
    for p_error in p_errors:
        r2, model_name = calculate_R2(n_qubits, sim_type, error_type, p_error)
        r2s.append(
            {
                "n_qubits": n_qubits,
                "error_type": error_type,
                "model_name": model_name,
                "p_error": p_error,
                "R2": r2,
            }
        )
    return r2s
