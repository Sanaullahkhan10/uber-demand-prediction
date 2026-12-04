"""
conftest.py

Shared helpers for all tests (pytest reads this file automatically).
"""

import mlflow
import pytest

from src.tracking import REGISTERED_MODEL_NAME, STAGING_ALIAS, connect_to_mlflow


@pytest.fixture(scope="session")
def staging_model():
    """
    The model that waits in staging, loaded from the MLflow model registry.

    scope="session" means: the model is loaded only once and shared by all
    tests (loading takes a few seconds).
    """
    connect_to_mlflow()
    model_address = f"models:/{REGISTERED_MODEL_NAME}@{STAGING_ALIAS}"
    return mlflow.sklearn.load_model(model_address)