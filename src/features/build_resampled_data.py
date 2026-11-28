"""
build_resampled_data.py

Second step of the pipeline, part 2: count the pickups of every region
in every 15-minute time slot.

What this script does:
1. Loads the scaler and the k-means model that extract_features.py saved.
2. Gives every pickup in the cleaned data a region number.
3. Cuts the time into 15-minute slots and counts the pickups of every
   region in every slot. Slots without any pickup get the number 0.
4. Checks the result and saves it to data/processed/resampled_data.csv.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("build_resampled_data")

# The location columns. This is the same order that was used to train the
# scaler and the k-means model, so it must not be changed.
LOCATION_COLUMNS = ["pickup_latitude", "pickup_longitude"]

# The length of one time slot
SLOT_LENGTH = "15min"


def give_region_to_pickups(pickups, scaler, kmeans):
    """Return one region number for every pickup (in the same order as the rows)."""

    # Take the two location columns
    locations = pickups[LOCATION_COLUMNS]

    # Scale the locations in exactly the same way as during training
    scaled_locations = scaler.transform(locations)

    # Ask the k-means model which region center is the closest to every location
    region_numbers = kmeans.predict(scaled_locations)

    return region_numbers


def count_pickups_per_slot(pickups, number_of_regions):
    """
    Count the pickups of every region in every time slot.

    The input table needs the columns "region" and "time_slot".
    The result has one row for every region and every slot, including the
    slots where nothing happened (they get the number 0).
    """

    # Make a list of ALL slots from the first one to the last one, without gaps
    first_slot = pickups["time_slot"].min()
    last_slot = pickups["time_slot"].max()
    all_slots = pd.date_range(start=first_slot, end=last_slot, freq=SLOT_LENGTH)
    logger.info(f"Number of time slots: {len(all_slots):,}")

    region_tables = []

    for region_number in range(number_of_regions):
        # Take only the pickups of this region
        region_pickups = pickups[pickups["region"] == region_number]

        # Count how many pickups fall into each slot.
        # Slots without any pickup are missing in this count.
        counts = region_pickups["time_slot"].value_counts()

        # Add the missing slots and give them the number 0
        counts = counts.reindex(all_slots, fill_value=0)

        # Build a small table for this region
        region_table = pd.DataFrame(
            {
                "tpep_pickup_datetime": all_slots,
                "region": region_number,
                "total_pickups": counts.to_numpy(),
            }
        )
        region_tables.append(region_table)

    # Put the tables of all regions below each other (region 0 first, then 1, ...)
    resampled_data = pd.concat(region_tables, ignore_index=True)
    return resampled_data


def main():
    # This file lives in <project>/src/features/, so we go up two levels to find the project folder
    root_path = Path(__file__).resolve().parent.parent.parent
    cleaned_data_path = root_path / "data" / "interim" / "df_without_outliers.csv"
    scaler_path = root_path / "models" / "scaler.joblib"
    kmeans_path = root_path / "models" / "mb_kmeans.joblib"
    output_path = root_path / "data" / "processed" / "resampled_data.csv"

    # Make sure the output folder exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load the scaler and the k-means model saved by extract_features.py
    scaler = joblib.load(scaler_path)
    kmeans = joblib.load(kmeans_path)
    number_of_regions = kmeans.n_clusters
    logger.info(f"Loaded the scaler and the k-means model ({number_of_regions} regions)")

    # 2. Read the cleaned pickups
    logger.info("Reading the cleaned pickups (this takes a minute or two) ...")
    pickups = pd.read_csv(cleaned_data_path, parse_dates=["tpep_pickup_datetime"])
    logger.info(f"Read {len(pickups):,} pickups")

    # 3. Give every pickup a region number
    logger.info("Giving a region to every pickup ...")
    pickups["region"] = give_region_to_pickups(pickups, scaler, kmeans)
    logger.info(f"Regions used: {pickups['region'].nunique()} of {number_of_regions}")

    # 4. Round every pickup time down to the start of its 15-minute slot
    #    (for example 08:59:21 becomes 08:45:00)
    pickups["time_slot"] = pickups["tpep_pickup_datetime"].dt.floor(SLOT_LENGTH)

    # 5. Count the pickups per region and slot
    logger.info("Counting the pickups per region and slot ...")
    resampled_data = count_pickups_per_slot(pickups, number_of_regions)
    logger.info(f"Rows in the table: {len(resampled_data):,}")

    # 6. Check 1: no pickup may be lost or counted twice
    total_counted = resampled_data["total_pickups"].sum()
    logger.info(f"Total pickups counted: {total_counted:,}")
    if total_counted != len(pickups):
        raise ValueError(
            f"Counted {total_counted:,} pickups, but the cleaned data has {len(pickups):,}"
        )

    # 7. Check 2: how many slots had no pickup at all?
    empty_rows = (resampled_data["total_pickups"] == 0).sum()
    logger.info(f"Rows with 0 pickups: {empty_rows:,} of {len(resampled_data):,}")

    # 8. Check 3: how many pickups did the smallest and the largest region get?
    region_totals = resampled_data.groupby("region")["total_pickups"].sum()
    logger.info(f"Smallest region: {region_totals.min():,} pickups")
    logger.info(f"Largest region: {region_totals.max():,} pickups")

    # 9. Save the table
    resampled_data.to_csv(output_path, index=False)
    logger.info(f"Saved to {output_path}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()