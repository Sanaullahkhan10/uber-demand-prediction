"""
app.py

The web app (made with Streamlit).

You choose a date and a time in March 2016. The app shows the predicted
number of pickups for the NEXT 15 minutes, next to the real number of
pickups from the test data:
- for all 30 regions of New York City, or
- only for the 9 regions that are closest to a random "current location".

The model comes from the MLflow model registry on DagsHub: the app always
loads the version that has the alias "production".

Start it from the project folder with: streamlit run app.py
"""

import colorsys
import datetime as dt
import random

import joblib
import mlflow
import pandas as pd
import streamlit as st
from mlflow import MlflowClient

from src.tracking import (
    PRODUCTION_ALIAS,
    REGISTERED_MODEL_NAME,
    ROOT_PATH,
    connect_to_mlflow,
)

# The files the app needs
TEST_DATA_PATH = ROOT_PATH / "data" / "processed" / "test.csv"
PLOT_DATA_PATH = ROOT_PATH / "data" / "external" / "plot_data.csv"
ENCODER_PATH = ROOT_PATH / "models" / "encoder.joblib"
SCALER_PATH = ROOT_PATH / "models" / "scaler.joblib"
KMEANS_PATH = ROOT_PATH / "models" / "mb_kmeans.joblib"

# The column with the real number of pickups
TARGET_COLUMN = "total_pickups"

# The location columns (the same order that was used to train the scaler and k-means)
LOCATION_COLUMNS = ["pickup_latitude", "pickup_longitude"]

# The length of one time slot
SLOT_LENGTH = dt.timedelta(minutes=15)

# How many regions the "neighborhood" map shows
NUMBER_OF_NEAR_REGIONS = 9

# The two kinds of map
MAP_TYPE_ALL = "Complete NYC Map"
MAP_TYPE_NEAR = "Only for Neighborhood Regions"


# ----------------------------------------------------------------------
# Loading (Streamlit runs this whole file again after every click, so the
# heavy things are loaded only once and then remembered with the cache)
# ----------------------------------------------------------------------

@st.cache_resource
def load_production_model():
    """Load the production model from the MLflow model registry. Returns the model and its version."""
    connect_to_mlflow()
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{PRODUCTION_ALIAS}")

    # Ask the registry which version has the alias "production"
    registered_model = MlflowClient().get_registered_model(REGISTERED_MODEL_NAME)
    model_version = registered_model.aliases.get(PRODUCTION_ALIAS)

    return model, model_version


@st.cache_resource
def load_saved_object(path):
    """Load an object (encoder, scaler or k-means model) that was saved with joblib."""
    return joblib.load(path)


@st.cache_data
def load_table(path):
    """Read a csv table. If it has a pickup time column, that column becomes the row label."""
    table = pd.read_csv(path)
    if "tpep_pickup_datetime" in table.columns:
        table["tpep_pickup_datetime"] = pd.to_datetime(table["tpep_pickup_datetime"])
        table = table.set_index("tpep_pickup_datetime")
    return table


# ----------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------

def make_region_colors(number_of_regions):
    """
    Make one different color (as hex text like #FF0000) for every region.

    The colors are spread around the color wheel, and every second color
    is a little darker, so neighbors are easier to tell apart.
    """
    colors = []
    for region_number in range(number_of_regions):
        hue = region_number / number_of_regions
        if region_number % 2 == 0:
            brightness = 0.95
        else:
            brightness = 0.70
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, brightness)
        hex_color = "#{:02X}{:02X}{:02X}".format(int(red * 255), int(green * 255), int(blue * 255))
        colors.append(hex_color)
    return colors


def find_nearest_regions(distances, how_many):
    """
    Return the numbers of the regions with the smallest distances.

    distances[i] is the distance from our location to the center of region i.
    """
    pairs = []
    for region_number in range(len(distances)):
        pairs.append((distances[region_number], region_number))

    # Sort by distance (the smallest distance first)
    pairs.sort()

    nearest = []
    for distance, region_number in pairs[:how_many]:
        nearest.append(region_number)

    # Show the regions in the order of their numbers
    nearest.sort()
    return nearest


# ----------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------

st.title("Uber Demand in New York City 🚕🌆")

# Load the model, the encoder and the data. If the registry cannot be reached, say so.
try:
    model, model_version = load_production_model()
except Exception as error:
    st.error(f"The production model could not be loaded from the MLflow registry: {error}")
    st.stop()

encoder = load_saved_object(str(ENCODER_PATH))
scaler = load_saved_object(str(SCALER_PATH))
kmeans = load_saved_object(str(KMEANS_PATH))
test_data = load_table(str(TEST_DATA_PATH))
plot_data = load_table(str(PLOT_DATA_PATH))
region_colors = make_region_colors(kmeans.n_clusters)

st.caption(f"Model in production: version {model_version} (loaded from the MLflow model registry)")

# The side bar: the kind of map
st.sidebar.title("Options")
map_type = st.sidebar.radio(
    "Select the type of map",
    options=[MAP_TYPE_ALL, MAP_TYPE_NEAR],
    index=1,
)

# Choose the date (only March 2016 has test data)
st.subheader("Date")
date = st.date_input(
    "Select the date",
    value=None,
    min_value=dt.date(2016, 3, 1),
    max_value=dt.date(2016, 3, 31),
)

# Choose the time of the day
st.subheader("Time")
time = st.time_input("Select the time", value=None)

# Wait until both are chosen
if date is None or time is None:
    st.info("Select a date and a time to see the predicted demand for the next 15 minutes.")
    st.stop()

# The prediction is for the slot that starts 15 minutes after the chosen time
chosen_moment = dt.datetime.combine(date, time)
next_slot = pd.Timestamp(chosen_moment + SLOT_LENGTH).floor("15min")
st.write("**Predicted demand for the 15 minutes starting at:**", next_slot)

# The test data ends on 31 March at 23:45, so the last possible slot is 23:45
if next_slot not in test_data.index:
    st.warning("There is no data for this time. Please select an earlier time.")
    st.stop()

# Take the rows of this time slot (one row for every region) and sort them by region
slot_rows = test_data.loc[[next_slot]].sort_values("region")

# Predict all regions: encode the inputs (all columns except the real answer) and ask the model
inputs = slot_rows.drop(columns=[TARGET_COLUMN])
predictions = model.predict(encoder.transform(inputs))

# Remember the predicted and the real number for every region
predicted_by_region = {}
real_by_region = {}
for position in range(len(slot_rows)):
    region_number = int(slot_rows["region"].iloc[position])
    predicted_by_region[region_number] = int(round(float(predictions[position])))
    real_by_region[region_number] = int(slot_rows[TARGET_COLUMN].iloc[position])

# ----------------------------------------------------------------------
# "Your location": a random point, it stays the same until we pick another one
# ----------------------------------------------------------------------

st.subheader("Location")
pick_new_location = st.button("Pick another random location")
if pick_new_location or "location_number" not in st.session_state:
    st.session_state["location_number"] = random.randrange(len(plot_data))

location = plot_data.iloc[[st.session_state["location_number"]]]
location_region = int(location["region"].iloc[0])
st.write(f"Latitude: {location['pickup_latitude'].iloc[0]:.5f}")
st.write(f"Longitude: {location['pickup_longitude'].iloc[0]:.5f}")
st.write(f"Region of your location: **{location_region}**")

# The distance from the location to the center of every region (in scaled units)
scaled_location = scaler.transform(location[LOCATION_COLUMNS])
distances = kmeans.transform(scaled_location)[0]

# ----------------------------------------------------------------------
# The map
# ----------------------------------------------------------------------

if map_type == MAP_TYPE_ALL:
    regions_to_show = list(range(kmeans.n_clusters))
else:
    regions_to_show = find_nearest_regions(distances, NUMBER_OF_NEAR_REGIONS)

# Keep only the points of the regions we show and give every point the color of its region
points = plot_data[plot_data["region"].isin(regions_to_show)].copy()
color_list = []
for region_number in points["region"]:
    color_list.append(region_colors[region_number])
points["color"] = color_list

st.subheader("Map")
st.map(points, latitude="pickup_latitude", longitude="pickup_longitude", color="color", size=40)

# ----------------------------------------------------------------------
# The legend: the color, the predicted and the real number for every region
# ----------------------------------------------------------------------

st.subheader("Predicted demand")
for region_number in regions_to_show:
    color = region_colors[region_number]

    label = f"Region {region_number}"
    if region_number == location_region:
        label = label + " (your region)"

    text = (
        f"{label}: predicted {predicted_by_region[region_number]}, "
        f"real {real_by_region[region_number]}"
    )

    # A small colored box in front of the text (the text is made by our own code, not typed by a user)
    st.markdown(
        f'<div style="display: flex; align-items: center; margin-bottom: 4px;">'
        f'<div style="background-color: {color}; width: 20px; height: 10px; margin-right: 10px;"></div>'
        f"{text}</div>",
        unsafe_allow_html=True,
    )