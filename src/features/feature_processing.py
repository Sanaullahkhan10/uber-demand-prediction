"""
feature_processing.py

Third step of the pipeline: build the final tables for the model.

What this script does:
1. Reads the table of pickups per region and 15-minute slot.
2. Adds the day of the week of every slot.
3. Adds the lag features: the pickups of the same region in the 4 slots
   before the current slot (lag_1 is the slot right before, lag_4 is four
   slots before).
4. Removes the rows where a lag feature (or the average) is missing.
5. Splits the rows by time: January and February are used for training,
   March is used for testing.
6. Saves the two tables to data/processed/train.csv and test.csv.
"""

import logging
from pathlib import Path

import pandas as pd

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("feature_processing")

# How many slots back we look (lag_1, lag_2, lag_3, lag_4)
NUMBER_OF_LAGS = 4

# Which months go into which table
TRAIN_MONTHS = [1, 2]
TEST_MONTHS = [3]

# The columns we save in the final tables, in this order
FINAL_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "region",
    "total_pickups",
    "avg_pickups",
    "day_of_week",
]


def add_lag_features(data):
    """
    Add the columns lag_1 ... lag_4 to the table.

    The lags are made for every region separately, so a region never
    uses the pickups of another region.
    """

    region_tables = []

    # Go through the regions one by one
    for region_number in sorted(data["region"].unique()):
        # Take the rows of this region and make sure they are sorted by time
        region_table = data[data["region"] == region_number].copy()
        region_table = region_table.sort_values("tpep_pickup_datetime")

        # lag_1 is the number of pickups one slot earlier, lag_2 two slots earlier, ...
        for lag in range(1, NUMBER_OF_LAGS + 1):
            region_table[f"lag_{lag}"] = region_table["total_pickups"].shift(lag)

        region_tables.append(region_table)

    # Put the tables of all regions below each other again
    result = pd.concat(region_tables, ignore_index=True)
    return result


def main():
    # This file lives in <project>/src/features/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    input_path = root_path / "data" / "processed" / "resampled_data.csv"
    train_path = root_path / "data" / "processed" / "train.csv"
    test_path = root_path / "data" / "processed" / "test.csv"

    # 1. Read the table
    data = pd.read_csv(input_path, parse_dates=["tpep_pickup_datetime"])
    number_of_regions = data["region"].nunique()
    logger.info(f"Read {len(data):,} rows ({number_of_regions} regions)")

    # 2. Add the day of the week (Monday = 0, ..., Sunday = 6) and the month.
    #    The month is only needed to split the data, we do not save it.
    data["day_of_week"] = data["tpep_pickup_datetime"].dt.day_of_week
    data["month"] = data["tpep_pickup_datetime"].dt.month

    # 3. Add the lag features
    data = add_lag_features(data)
    logger.info("Lag features added")

    # 4. Remove the rows with a missing value
    #    (the first slots of every region have no complete lags)
    rows_before = len(data)
    data = data.dropna()
    rows_removed = rows_before - len(data)
    expected_removed = number_of_regions * NUMBER_OF_LAGS
    logger.info(f"Rows removed because of missing values: {rows_removed} (expected {expected_removed})")
    if rows_removed != expected_removed:
        raise ValueError(f"Removed {rows_removed} rows, but expected {expected_removed}")

    # 5. Split by time: the model learns from the first months and is tested on the last month
    train_data = data[data["month"].isin(TRAIN_MONTHS)]
    test_data = data[data["month"].isin(TEST_MONTHS)]

    # Use the time as the row label and keep only the final columns
    train_data = train_data.set_index("tpep_pickup_datetime")[FINAL_COLUMNS]
    test_data = test_data.set_index("tpep_pickup_datetime")[FINAL_COLUMNS]

    # 6. Check 1: every row must be in exactly one of the two tables
    logger.info(f"Train rows: {len(train_data):,}")
    logger.info(f"Test rows: {len(test_data):,}")
    if len(train_data) + len(test_data) != len(data):
        raise ValueError("Train rows and test rows do not add up to all rows")

    # 7. Check 2: the time ranges must not overlap
    logger.info(f"Train time range: {train_data.index.min()} to {train_data.index.max()}")
    logger.info(f"Test time range: {test_data.index.min()} to {test_data.index.max()}")

    # 8. Check 3: no missing values may be left
    logger.info(f"Missing values in train: {train_data.isna().sum().sum()}")
    logger.info(f"Missing values in test: {test_data.isna().sum().sum()}")

    # 9. Save the tables (the time is saved as the first column)
    train_data.to_csv(train_path)
    test_data.to_csv(test_path)
    logger.info(f"Saved {train_path}")
    logger.info(f"Saved {test_path}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()