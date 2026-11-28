"""
train.py

Fourth step of the pipeline: train the model.

What this script does:
1. Reads the training table (data/processed/train.csv).
2. Splits it into the inputs (x_train) and the answer we want to predict
   (y_train = total_pickups).
3. Builds an encoder that turns the columns "region" and "day_of_week"
   into 0/1 columns (one-hot encoding), because a linear model needs numbers.
4. Trains a Linear Regression model on the encoded inputs.
5. Saves the encoder and the model, so later steps (evaluation, the app)
   can use exactly the same encoding and the same model.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import OneHotEncoder

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("train")

# The column we want to predict
TARGET_COLUMN = "total_pickups"

# The columns that are labels (not real quantities), so they need one-hot encoding
CATEGORY_COLUMNS = ["region", "day_of_week"]


def build_encoder():
    """
    Build the encoder (it is not trained yet).

    - The columns region and day_of_week are turned into 0/1 columns.
      drop="first" removes the first column of each group, because it is
      already known from the other columns (all others 0 means "the first one").
    - All other columns (lags and avg_pickups) are passed through unchanged.
    - The result is a table with column names (pandas), so we can see what is what.
    """
    one_hot = OneHotEncoder(drop="first", sparse_output=False)

    encoder = ColumnTransformer(
        transformers=[("ohe", one_hot, CATEGORY_COLUMNS)],
        remainder="passthrough",
    )

    # Make the encoder return a pandas table instead of a plain array
    encoder.set_output(transform="pandas")

    return encoder


def main():
    # This file lives in <project>/src/models/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    train_path = root_path / "data" / "processed" / "train.csv"
    models_folder = root_path / "models"
    encoder_path = models_folder / "encoder.joblib"
    model_path = models_folder / "model.joblib"

    # Make sure the folder for the saved models exists
    models_folder.mkdir(parents=True, exist_ok=True)

    # 1. Read the training table (the time is the row label)
    train_data = pd.read_csv(train_path, parse_dates=["tpep_pickup_datetime"])
    train_data = train_data.set_index("tpep_pickup_datetime")
    logger.info(f"Rows in the training data: {len(train_data):,}")

    # 2. Split into the inputs and the answer
    x_train = train_data.drop(columns=[TARGET_COLUMN])
    y_train = train_data[TARGET_COLUMN]
    logger.info(f"Input columns: {list(x_train.columns)}")

    # 3. Learn the encoding from the training data and apply it
    encoder = build_encoder()
    x_train_encoded = encoder.fit_transform(x_train)
    encoded_names = list(x_train_encoded.columns)
    logger.info(f"Columns after encoding: {len(encoded_names)}")
    logger.info(f"First 3 encoded columns: {encoded_names[:3]}")
    logger.info(f"Last 5 encoded columns: {encoded_names[-5:]}")

    # 4. Train the model
    model = LinearRegression()
    model.fit(x_train_encoded, y_train)
    logger.info("Model trained")

    # 5. Sanity check on the training data: how big is the error (MAPE)?
    #    MAPE = the average error in percent (0.10 means 10 percent).
    predictions = model.predict(x_train_encoded)
    train_mape = mean_absolute_percentage_error(y_train, predictions)
    logger.info(f"MAPE on the training data: {train_mape:.4f}")

    # A model for pickups should not predict a negative number of pickups
    negative_predictions = (predictions < 0).sum()
    logger.info(f"Predictions below zero: {negative_predictions}")

    # Show the first 5 predictions next to the real values
    for row_number in range(5):
        real_value = y_train.iloc[row_number]
        predicted_value = predictions[row_number]
        logger.info(f"  real {real_value} -> predicted {predicted_value:.1f}")

    # 6. Save the encoder and the model
    joblib.dump(encoder, encoder_path)
    joblib.dump(model, model_path)
    logger.info(f"Encoder saved to {encoder_path}")
    logger.info(f"Model saved to {model_path}")

    # 7. Final check: load both files again and predict the first 5 rows again.
    #    The result must be the same as before saving.
    loaded_encoder = joblib.load(encoder_path)
    loaded_model = joblib.load(model_path)
    sample_encoded = loaded_encoder.transform(x_train.head(5))
    sample_predictions = loaded_model.predict(sample_encoded)
    biggest_difference = abs(sample_predictions - predictions[:5]).max()
    logger.info(f"Difference after loading the saved files again: {biggest_difference}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()