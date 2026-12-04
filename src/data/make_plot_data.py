"""
make_plot_data.py

Makes the small table that the app uses to draw the map.

What this script does:
1. Takes a random sample of pickup locations from the cleaned data.
2. Gives every location of the sample a region number (scaler + k-means model).
3. Saves the sample to data/external/plot_data.csv.

The size of the sample and the random seed are in params.yaml.

Run it from the project folder with: python -m src.data.make_plot_data
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("make_plot_data")

# The location columns. This is the same order that was used to train the
# scaler and the k-means model, so it must not be changed.
LOCATION_COLUMNS = ["pickup_latitude", "pickup_longitude"]


def read_params(params_path):
    """Read the settings file (params.yaml) and return it as a dictionary."""
    with open(params_path, "r") as file:
        params = yaml.safe_load(file)
    return params


def main():
    # This file lives in <project>/src/data/, so we go up three levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    cleaned_data_path = root_path / "data" / "interim" / "df_without_outliers.csv"
    scaler_path = root_path / "models" / "scaler.joblib"
    kmeans_path = root_path / "models" / "mb_kmeans.joblib"
    params_path = root_path / "params.yaml"
    output_path = root_path / "data" / "external" / "plot_data.csv"

    # Make sure the output folder exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Read the settings
    params = read_params(params_path)["make_plot_data"]
    sample_size = params["sample_size"]
    random_state = params["random_state"]
    logger.info(f"Sample size: {sample_size:,}, random seed: {random_state}")

    # 2. Read the pickup locations and draw the random sample
    logger.info("Reading the cleaned pickup locations (this takes a minute) ...")
    locations = pd.read_csv(cleaned_data_path, usecols=LOCATION_COLUMNS)
    locations = locations[LOCATION_COLUMNS]
    logger.info(f"Read {len(locations):,} locations")

    sample = locations.sample(n=sample_size, random_state=random_state)
    sample = sample.reset_index(drop=True)

    # 3. Give every location of the sample a region number
    scaler = joblib.load(scaler_path)
    kmeans = joblib.load(kmeans_path)
    scaled_sample = scaler.transform(sample)
    sample["region"] = kmeans.predict(scaled_sample)

    # 4. Checks: all regions should be in the sample, and the points should be in New York City
    points_per_region = sample["region"].value_counts()
    logger.info(f"Regions in the sample: {len(points_per_region)} of {kmeans.n_clusters}")
    logger.info(f"Fewest points in a region: {points_per_region.min():,}")
    logger.info(f"Most points in a region: {points_per_region.max():,}")
    logger.info(
        f"Latitudes: {sample['pickup_latitude'].min():.3f} to {sample['pickup_latitude'].max():.3f}"
    )
    logger.info(
        f"Longitudes: {sample['pickup_longitude'].min():.3f} to {sample['pickup_longitude'].max():.3f}"
    )

    # 5. Save the table
    sample.to_csv(output_path, index=False)
    logger.info(f"Saved {len(sample):,} rows to {output_path}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()