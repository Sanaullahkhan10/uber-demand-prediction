"""
evaluate.py

Fifth step of the pipeline: measure how good the trained model is and
record the result on DagsHub (MLflow).

What this script does:
1. Loads the encoder and the model that train.py saved.
2. Calculates the MAPE (average error in percent) of the model on the
   training data and on the test data (March, never seen during training).
3. Calculates the MAPE of two very simple baselines on the test data, so we
   can see if the model is really better than a trivial guess:
   - baseline 1: use the pickups of the slot right before (lag_1)
   - baseline 2: use the recent average (avg_pickups)
4. Saves all numbers to reports/metrics.json.
5. Sends the settings of the model, the numbers, the two datasets and the
   model itself to MLflow on DagsHub.
6. Saves the address of the logged model in run_information.json, so the
   next steps (registering the model, the tests) know which model to use.
"""

import json
import logging
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_percentage_error

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("evaluate")

# The column the model has to predict
TARGET_COLUMN = "total_pickups"

# The names we use on DagsHub
EXPERIMENT_NAME = "DVC Pipeline"
RUN_NAME = "model"
MODEL_NAME = "demand_prediction"


def connect_to_mlflow(root_path):
    """
    Point MLflow to our DagsHub repository.

    The settings come from the private .env file (see .env.example).
    When the script runs somewhere else (for example on GitHub Actions),
    the same settings can be given as normal environment variables.
    """

    # Read the .env file (if there is no .env file, nothing happens)
    load_dotenv(root_path / ".env")

    # Make sure all settings are there
    needed_settings = ["DAGSHUB_REPO_OWNER", "DAGSHUB_REPO_NAME", "DAGSHUB_USER_TOKEN"]
    for setting_name in needed_settings:
        if not os.environ.get(setting_name):
            raise ValueError(f"The setting {setting_name} is missing. Put it in the .env file (see .env.example).")

    owner = os.environ["DAGSHUB_REPO_OWNER"]
    repo_name = os.environ["DAGSHUB_REPO_NAME"]
    token = os.environ["DAGSHUB_USER_TOKEN"]

    # MLflow reads the login from these two environment variables.
    # On DagsHub the user name is the login and the token is the password.
    os.environ["MLFLOW_TRACKING_USERNAME"] = owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token

    tracking_address = f"https://dagshub.com/{owner}/{repo_name}.mlflow"
    mlflow.set_tracking_uri(tracking_address)
    return tracking_address


def load_table(path):
    """Read a train or test table (the time is the row label)."""
    table = pd.read_csv(path, parse_dates=["tpep_pickup_datetime"])
    table = table.set_index("tpep_pickup_datetime")
    return table


def predict_table(table, encoder, model):
    """
    Predict every row of the table with the model.

    Returns the encoded inputs, the real values and the predictions.
    """

    # The inputs are all columns except the answer
    inputs = table.drop(columns=[TARGET_COLUMN])
    real_values = table[TARGET_COLUMN]

    # Encode the inputs in the same way as during training, then predict
    encoded_inputs = encoder.transform(inputs)
    predictions = model.predict(encoded_inputs)

    return encoded_inputs, real_values, predictions


def calculate_baseline_mape(table, column_name):
    """Return the MAPE if we use one existing column directly as the prediction (no model)."""
    real_values = table[TARGET_COLUMN]
    guesses = table[column_name]
    return float(mean_absolute_percentage_error(real_values, guesses))


def save_json(data, path):
    """Write a dictionary to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def main():
    # This file lives in <project>/src/models/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    train_path = root_path / "data" / "processed" / "train.csv"
    test_path = root_path / "data" / "processed" / "test.csv"
    encoder_path = root_path / "models" / "encoder.joblib"
    model_path = root_path / "models" / "model.joblib"
    requirements_path = root_path / "requirements.txt"
    metrics_path = root_path / "reports" / "metrics.json"
    run_information_path = root_path / "run_information.json"

    # 1. Load the saved encoder and model
    encoder = joblib.load(encoder_path)
    model = joblib.load(model_path)
    logger.info("Encoder and model loaded")

    # 2. Load the tables
    train_table = load_table(train_path)
    test_table = load_table(test_path)
    logger.info(f"Train rows: {len(train_table):,}, test rows: {len(test_table):,}")

    # 3. Predict both tables
    train_encoded, train_real, train_predictions = predict_table(train_table, encoder, model)
    test_encoded, test_real, test_predictions = predict_table(test_table, encoder, model)

    # 4. Calculate all numbers
    metrics = {
        "train_rows": len(train_table),
        "test_rows": len(test_table),
        "train_mape": round(float(mean_absolute_percentage_error(train_real, train_predictions)), 4),
        "test_mape": round(float(mean_absolute_percentage_error(test_real, test_predictions)), 4),
        "baseline_copy_lag_1_test_mape": round(calculate_baseline_mape(test_table, "lag_1"), 4),
        "baseline_avg_pickups_test_mape": round(calculate_baseline_mape(test_table, "avg_pickups"), 4),
    }

    for name, value in metrics.items():
        logger.info(f"{name}: {value}")

    # 5. Tell honestly if the model is better than the simple baselines
    if metrics["test_mape"] < metrics["baseline_copy_lag_1_test_mape"]:
        logger.info("The model is better than copying the previous slot (lag_1)")
    else:
        logger.info("The model is NOT better than copying the previous slot (lag_1)")

    if metrics["test_mape"] < metrics["baseline_avg_pickups_test_mape"]:
        logger.info("The model is better than using only the recent average (avg_pickups)")
    else:
        logger.info("The model is NOT better than using only the recent average (avg_pickups)")

    # 6. Save the numbers to a file
    save_json(metrics, metrics_path)
    logger.info(f"Metrics saved to {metrics_path}")

    # 7. Connect to DagsHub and send everything to MLflow
    tracking_address = connect_to_mlflow(root_path)
    logger.info(f"MLflow address: {tracking_address}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=RUN_NAME):
        # The settings of the model
        mlflow.log_params(model.get_params())

        # The main number (error on the test data) and all the other numbers
        mlflow.log_metric("MAPE", metrics["test_mape"])
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # The two tables that were used
        train_dataset = mlflow.data.from_pandas(train_table, targets=TARGET_COLUMN)
        test_dataset = mlflow.data.from_pandas(test_table, targets=TARGET_COLUMN)
        mlflow.log_input(train_dataset, context="training")
        mlflow.log_input(test_dataset, context="validation")

        # The signature describes the columns the model needs and what it returns
        signature = mlflow.models.infer_signature(test_encoded, test_predictions)

        # The model itself (together with the list of libraries it needs)
        model_info = mlflow.sklearn.log_model(
            model,
            name=MODEL_NAME,
            signature=signature,
            pip_requirements=str(requirements_path),
        )

    logger.info("Everything was sent to MLflow")

    # 8. Save the address of the logged model, the next steps will read this file
    run_information = {
        "run_id": model_info.run_id,
        "model_name": MODEL_NAME,
        "model_uri": model_info.model_uri,
    }
    save_json(run_information, run_information_path)
    logger.info(f"Run information saved to {run_information_path}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()