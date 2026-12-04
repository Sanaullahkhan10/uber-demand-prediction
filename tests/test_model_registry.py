"""
test_model_registry.py

Checks that the model in staging can be loaded from the MLflow model registry.
"""


def test_staging_model_loads_from_registry(staging_model):
    # The fixture staging_model (see conftest.py) loads the model from the registry
    assert staging_model is not None, "The staging model could not be loaded from the registry"

    # A usable model must be able to predict
    assert hasattr(staging_model, "predict"), "The loaded object is not a model (it has no predict method)"