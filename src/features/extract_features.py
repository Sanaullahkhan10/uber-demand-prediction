"""
extract_features.py

Second step of the pipeline: learn the regions of New York City.

What this script does (part 1):
1. Reads the pickup locations (latitude and longitude) from the cleaned data.
2. Scales the locations with a StandardScaler.
3. Groups the scaled locations into regions with MiniBatchKMeans.
4. Saves the scaler and the k-means model, so later steps (and the app)
   can give any new location the same region number.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("extract_features")

# The location columns. ALWAYS keep this order (latitude first, then longitude),
# because the scaler and the k-means model remember it.
LOCATION_COLUMNS = ["pickup_latitude", "pickup_longitude"]


def read_params(params_path):
    """Read the settings file (params.yaml) and return it as a dictionary."""
    with open(params_path, "r") as file:
        params = yaml.safe_load(file)
    return params


def main():
    # This file lives in <project>/src/features/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    cleaned_data_path = root_path / "data" / "interim" / "df_without_outliers.csv"
    models_folder = root_path / "models"
    params_path = root_path / "params.yaml"

    # Make sure the folder for the saved models exists
    models_folder.mkdir(parents=True, exist_ok=True)

    # 1. Read the k-means settings from params.yaml
    params = read_params(params_path)
    kmeans_params = params["extract_features"]["mini_batch_kmeans"]
    logger.info(f"K-means settings: {kmeans_params}")

    # 2. Read only the two location columns (the other columns are not needed here)
    logger.info("Reading pickup locations ...")
    locations = pd.read_csv(cleaned_data_path, usecols=LOCATION_COLUMNS)

    # Put the columns in our fixed order (latitude first, then longitude)
    locations = locations[LOCATION_COLUMNS]
    logger.info(f"Read {len(locations):,} locations")

    # 3. Learn the scaling from the data, then scale every location
    logger.info("Fitting the scaler ...")
    scaler = StandardScaler()
    scaler.fit(locations)
    scaled_locations = scaler.transform(locations)

    # 4. Learn the regions. MiniBatchKMeans looks at small random pieces of the
    #    data at every step, so it stays fast even with millions of rows.
    logger.info("Fitting MiniBatchKMeans (this can take a few minutes) ...")
    kmeans = MiniBatchKMeans(
        n_clusters=kmeans_params["n_clusters"],
        n_init=kmeans_params["n_init"],
        random_state=kmeans_params["random_state"],
    )
    kmeans.fit(scaled_locations)
    logger.info("K-means training finished")

    # 5. Sanity check 1: how many pickups fell into each region?
    region_sizes = pd.Series(kmeans.labels_).value_counts()
    logger.info(f"Number of regions found: {len(region_sizes)}")
    logger.info(f"Smallest region: {region_sizes.min():,} pickups")
    logger.info(f"Largest region: {region_sizes.max():,} pickups")

    # 6. Sanity check 2: where are the region centers in real latitude and longitude?
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    logger.info(
        f"Center latitudes are between {centers[:, 0].min():.3f} and {centers[:, 0].max():.3f}"
    )
    logger.info(
        f"Center longitudes are between {centers[:, 1].min():.3f} and {centers[:, 1].max():.3f}"
    )

    # 7. fit() also stored a region number for every training row inside the model
    #    (the attribute labels_). That makes the saved file about 133 MB, and the app
    #    never needs it. The model only needs the region centers to give a region to
    #    a new location, so we delete labels_ before saving.
    del kmeans.labels_

    # 8. Save both objects, so we can load and reuse them later
    scaler_path = models_folder / "scaler.joblib"
    kmeans_path = models_folder / "mb_kmeans.joblib"
    joblib.dump(scaler, scaler_path)
    joblib.dump(kmeans, kmeans_path)
    logger.info(f"Scaler saved to {scaler_path}")
    logger.info(f"K-means model saved to {kmeans_path}")

    # 9. Check the size of the saved files (they should be small)
    scaler_size_kb = scaler_path.stat().st_size / 1024
    kmeans_size_kb = kmeans_path.stat().st_size / 1024
    logger.info(f"Scaler file size: {scaler_size_kb:.1f} KB")
    logger.info(f"K-means file size: {kmeans_size_kb:.1f} KB")

    # 10. Final check: load the saved files again and give a region to a few locations.
    #     This proves the saved model still works after we deleted labels_.
    loaded_scaler = joblib.load(scaler_path)
    loaded_kmeans = joblib.load(kmeans_path)
    sample_locations = locations.head(5)
    sample_scaled = loaded_scaler.transform(sample_locations)
    sample_regions = loaded_kmeans.predict(sample_scaled)
    logger.info(f"Regions of the first 5 locations: {sample_regions.tolist()}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()
