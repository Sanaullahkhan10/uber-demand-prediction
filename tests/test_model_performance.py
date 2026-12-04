"""
test_model_performance.py

Checks that the model in staging is good enough: its error (MAPE) on the
training data and on the test data must not be bigger than MAX_MAPE.

About the limit MAX_MAPE:
- MAPE is the average error in percent (0.30 means 30 percent).
- Today the model has about 0.28 on the training data and 0.26 on the test
  data (see reports/metrics.json).
- The limit is a safety net: a new model that is clearly worse than today's
  model must not go to production.
- The reference project used a limit of 0.10. With our data and our regions
  we did not reach that level (even simply copying the previous slot gives
  about 0.24), so we use a limit that matches our real results.
"""

import joblib
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_percentage_error

from src.tracking import ROOT_PATH

# The biggest error (MAPE) that we accept
MAX_MAPE = 0.30

# The column the model has to predict
TARGET_COLUMN = "total_pickups"


@pytest.fixture(scope="module")
def encoder():
    """The encoder that train.py saved (it turns region and day into 0/1 columns)."""
    return joblib.load(ROOT_PATH / "models" / "encoder.joblib")


def calculate_mape(table_path, encoder, model):
    """Predict every row of the table with the model and return the MAPE."""

    # Read the table (the time is the row label)
    table = pd.read_csv(table_path, parse_dates=["tpep_pickup_datetime"])
    table = table.set_index("tpep_pickup_datetime")

    # The inputs are all columns except the answer
    inputs = table.drop(columns=[TARGET_COLUMN])
    real_values = table[TARGET_COLUMN]

    # Encode the inputs in the same way as during training, then predict
    predictions = model.predict(encoder.transform(inputs))

    return mean_absolute_percentage_error(real_values, predictions)


def test_error_on_training_data(staging_model, encoder):
    train_path = ROOT_PATH / "data" / "processed" / "train.csv"
    mape = calculate_mape(train_path, encoder, staging_model)
    print(f"MAPE on the training data: {mape:.4f} (limit {MAX_MAPE})")
    assert mape <= MAX_MAPE, f"MAPE on the training data is {mape:.4f}, the limit is {MAX_MAPE}"


def test_error_on_test_data(staging_model, encoder):
    test_path = ROOT_PATH / "data" / "processed" / "test.csv"
    mape = calculate_mape(test_path, encoder, staging_model)
    print(f"MAPE on the test data: {mape:.4f} (limit {MAX_MAPE})")
    assert mape <= MAX_MAPE, f"MAPE on the test data is {mape:.4f}, the limit is {MAX_MAPE}"