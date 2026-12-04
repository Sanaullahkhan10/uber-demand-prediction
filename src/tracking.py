"""
tracking.py

Shared MLflow settings and the connection to DagsHub.

Every script that talks to MLflow (evaluation, registering the model,
promoting the model, the tests and the app) uses this file, so the
connection code exists only once.
"""

import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

# The folder of the project (this file lives in <project>/src/)
ROOT_PATH = Path(__file__).resolve().parent.parent

# The name of our model in the MLflow model registry
REGISTERED_MODEL_NAME = "uber_demand_prediction_model"

# The labels (aliases) that we put on versions of the registered model
STAGING_ALIAS = "staging"
PRODUCTION_ALIAS = "production"


def connect_to_mlflow():
    """
    Point MLflow to our DagsHub repository and return the address.

    The settings come from the private .env file (see .env.example).
    When the code runs somewhere else (for example on GitHub Actions),
    the same settings can be given as normal environment variables.
    """

    # Read the .env file (if there is no .env file, nothing happens)
    load_dotenv(ROOT_PATH / ".env")

    # Make sure all settings are there
    needed_settings = ["DAGSHUB_REPO_OWNER", "DAGSHUB_REPO_NAME", "DAGSHUB_USER_TOKEN"]
    for setting_name in needed_settings:
        if not os.environ.get(setting_name):
            raise ValueError(
                f"The setting {setting_name} is missing. Put it in the .env file (see .env.example)."
            )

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