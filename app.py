"""
app.py

The web app (made with Streamlit).

You choose a date and a time in March 2016. The app shows the predicted
number of pickups for every region of New York City in the NEXT 15 minutes,
next to the real number of pickups from the test data.

The model comes from the MLflow model registry on DagsHub: the app always
loads the version that has the alias "production".

Start it from the project folder with: streamlit run app.py
"""

import datetime as dt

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
ENCODER_PATH = ROOT_PATH / "models" / "encoder.joblib"

# The column with the real number of pickups
TARGET_COLUMN = "total_pickups"

# The length of one time slot
SLOT_LENGTH = dt.timedelta(minutes=15)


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
def load_encoder():
    """Load the encoder that turns region and day into 0/1 columns."""
    return joblib.load(ENCODER_PATH)


@st.cache_data
def load_test_data():
    """Read the test table (March 2016). The time is the row label."""
    table = pd.read_csv(TEST_DATA_PATH, parse_dates=["tpep_pickup_datetime"])
    return table.set_index("tpep_pickup_datetime")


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

encoder = load_encoder()
test_data = load_test_data()

st.caption(f"Model in production: version {model_version} (loaded from the MLflow model registry)")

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

# Predict: encode the inputs (all columns except the real answer) and ask the model
inputs = slot_rows.drop(columns=[TARGET_COLUMN])
predictions = model.predict(encoder.transform(inputs))

# Show the result as a table
result = pd.DataFrame(
    {
        "region": slot_rows["region"].to_numpy(),
        "predicted_pickups": predictions.round().astype(int),
        "real_pickups": slot_rows[TARGET_COLUMN].to_numpy(),
    }
)
st.subheader("Predicted demand for every region")
st.dataframe(result, hide_index=True)