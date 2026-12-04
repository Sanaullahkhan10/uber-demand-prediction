"""
register_model.py

Sixth step of the pipeline: put the model that evaluate.py logged into the
MLflow model registry on DagsHub.

What this script does:
1. Reads run_information.json (saved by evaluate.py) to find the logged model.
2. Registers the model in the registry. Every registration creates a new
   version (1, 2, 3, ...) of the registered model.
3. Puts the alias "staging" on the new version. An alias is a label that can
   be moved from one version to another. "staging" means: this is the new
   model, it still has to be tested.
4. Reads the alias back to check that it points to the new version.

Run it from the project folder with: python -m src.models.register_model
"""

import json
import logging

import mlflow
from mlflow import MlflowClient

from src.tracking import (
    REGISTERED_MODEL_NAME,
    ROOT_PATH,
    STAGING_ALIAS,
    connect_to_mlflow,
)

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("register_model")


def read_run_information(path):
    """Read the file that evaluate.py saved and return it as a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Run the evaluate step first (dvc repro).")

    with open(path, "r") as file:
        run_information = json.load(file)

    return run_information


def main():
    # 1. Find out which model was logged last
    run_information_path = ROOT_PATH / "run_information.json"
    run_information = read_run_information(run_information_path)
    model_uri = run_information["model_uri"]
    logger.info(f"Model to register: {model_uri}")

    # 2. Connect to DagsHub
    tracking_address = connect_to_mlflow()
    logger.info(f"MLflow address: {tracking_address}")

    # 3. Register the model. If the registered model does not exist yet, MLflow creates it.
    model_version = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    version_number = model_version.version
    logger.info(f"Registered {REGISTERED_MODEL_NAME} as version {version_number}")

    # 4. Put the alias "staging" on this version
    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=STAGING_ALIAS,
        version=version_number,
    )
    logger.info(f"The alias '{STAGING_ALIAS}' was put on version {version_number}")

    # 5. Check: read the alias back and compare
    staged_version = client.get_model_version_by_alias(name=REGISTERED_MODEL_NAME, alias=STAGING_ALIAS)
    logger.info(f"Check: the alias '{STAGING_ALIAS}' points to version {staged_version.version}")
    if str(staged_version.version) != str(version_number):
        raise ValueError(
            f"The alias points to version {staged_version.version}, but we registered version {version_number}"
        )


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()