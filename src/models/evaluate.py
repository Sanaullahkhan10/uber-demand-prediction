"""
evaluate.py

Fifth step of the pipeline: measure how good the trained model is.

What this script does:
1. Loads the encoder and the model that train.py saved.
2. Calculates the MAPE (average error in percent) of the model on the
   training data and on the test data (March, never seen during training).
3. Calculates the MAPE of two very simple baselines on the test data, so we
   can see if the model is really better than a trivial guess:
   - baseline 1: use the pickups of the slot right before (lag_1)
   - baseline 2: use the recent average (avg_pickups)
4. Saves all numbers to reports/metrics.json.
"""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("evaluate")

# The column the model has to predict
TARGET_COLUMN = "total_pickups"


def load_table(path):
    """Read a train or test table (the time is the row label)."""
    table = pd.read_csv(path, parse_dates=["tpep_pickup_datetime"])
    table = table.set_index("tpep_pickup_datetime")
    return table


def calculate_model_mape(table, encoder, model):
    """Predict every row of the table with the model and return the MAPE."""

    # The inputs are all columns except the answer
    inputs = table.drop(columns=[TARGET_COLUMN])
    real_values = table[TARGET_COLUMN]

    # Encode the inputs in the same way as during training, then predict
    encoded_inputs = encoder.transform(inputs)
    predictions = model.predict(encoded_inputs)

    return float(mean_absolute_percentage_error(real_values, predictions))


def calculate_baseline_mape(table, column_name):
    """Return the MAPE if we use one existing column directly as the prediction (no model)."""
    real_values = table[TARGET_COLUMN]
    guesses = table[column_name]
    return float(mean_absolute_percentage_error(real_values, guesses))


def main():
    # This file lives in <project>/src/models/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    train_path = root_path / "data" / "processed" / "train.csv"
    test_path = root_path / "data" / "processed" / "test.csv"
    encoder_path = root_path / "models" / "encoder.joblib"
    model_path = root_path / "models" / "model.joblib"
    metrics_path = root_path / "reports" / "metrics.json"

    # 1. Load the saved encoder and model
    encoder = joblib.load(encoder_path)
    model = joblib.load(model_path)
    logger.info("Encoder and model loaded")

    # 2. Load the tables
    train_table = load_table(train_path)
    test_table = load_table(test_path)
    logger.info(f"Train rows: {len(train_table):,}, test rows: {len(test_table):,}")

    # 3. Calculate all numbers
    metrics = {
        "train_rows": len(train_table),
        "test_rows": len(test_table),
        "train_mape": round(calculate_model_mape(train_table, encoder, model), 4),
        "test_mape": round(calculate_model_mape(test_table, encoder, model), 4),
        "baseline_copy_lag_1_test_mape": round(calculate_baseline_mape(test_table, "lag_1"), 4),
        "baseline_avg_pickups_test_mape": round(calculate_baseline_mape(test_table, "avg_pickups"), 4),
    }

    for name, value in metrics.items():
        logger.info(f"{name}: {value}")

    # 4. Tell honestly if the model is better than the simple baselines
    if metrics["test_mape"] < metrics["baseline_copy_lag_1_test_mape"]:
        logger.info("The model is better than copying the previous slot (lag_1)")
    else:
        logger.info("The model is NOT better than copying the previous slot (lag_1)")

    if metrics["test_mape"] < metrics["baseline_avg_pickups_test_mape"]:
        logger.info("The model is better than using only the recent average (avg_pickups)")
    else:
        logger.info("The model is NOT better than using only the recent average (avg_pickups)")

    # 5. Save the numbers
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)
    logger.info(f"Metrics saved to {metrics_path}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()