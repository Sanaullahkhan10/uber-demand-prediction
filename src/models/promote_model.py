"""
promote_model.py

Seventh step (it runs after the tests have passed): promote the model.

What this script does:
1. Finds the version of the registered model that has the alias "staging".
2. Puts the alias "production" on that version. An alias can only point to
   one version, so "production" moves away from the old version
   automatically. The app always loads the version with the alias "production".
3. Reads the alias back to check that it points to the right version.

The alias "staging" stays on the version, so it is safe to run this script
again: it just puts "production" on the same version again.

Run it from the project folder with: python -m src.models.promote_model
"""

import logging

from mlflow import MlflowClient

from src.tracking import (
    PRODUCTION_ALIAS,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    connect_to_mlflow,
)

# Print progress messages with a time stamp while the script is running
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("promote_model")


def find_version_by_alias(client, alias):
    """Return the model version that has this alias, or None if no version has it."""

    # The registered model knows all its aliases: a dictionary like {"staging": "1"}
    registered_model = client.get_registered_model(REGISTERED_MODEL_NAME)
    version_number = registered_model.aliases.get(alias)

    if version_number is None:
        return None

    return client.get_model_version(name=REGISTERED_MODEL_NAME, version=version_number)


def main():
    # 1. Connect to DagsHub
    tracking_address = connect_to_mlflow()
    logger.info(f"MLflow address: {tracking_address}")
    client = MlflowClient()

    # 2. Find the version that waits in staging
    staging_version = find_version_by_alias(client, STAGING_ALIAS)
    if staging_version is None:
        raise ValueError(
            f"No version has the alias '{STAGING_ALIAS}'. Register a model first (register_model.py)."
        )
    logger.info(f"Version with the alias '{STAGING_ALIAS}': {staging_version.version}")

    # 3. Look at the current production version (only to write it in the log)
    old_production_version = find_version_by_alias(client, PRODUCTION_ALIAS)
    if old_production_version is None:
        logger.info(f"No version has the alias '{PRODUCTION_ALIAS}' yet")
    else:
        logger.info(f"Version with the alias '{PRODUCTION_ALIAS}' until now: {old_production_version.version}")

    # 4. Put the alias "production" on the staging version
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=PRODUCTION_ALIAS,
        version=staging_version.version,
    )
    logger.info(f"The alias '{PRODUCTION_ALIAS}' was put on version {staging_version.version}")

    # 5. Check: read the alias back and compare
    new_production_version = find_version_by_alias(client, PRODUCTION_ALIAS)
    if new_production_version is None or str(new_production_version.version) != str(staging_version.version):
        raise ValueError("The alias 'production' does not point to the promoted version")
    logger.info(f"Check passed: the model in production is version {new_production_version.version}")


# This runs main() only when we start this file directly
if __name__ == "__main__":
    main()