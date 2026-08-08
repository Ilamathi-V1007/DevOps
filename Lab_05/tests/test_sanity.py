"""Lightweight sanity checks that run before the training pipeline in CI.
These don't train anything — they just catch config/data-loading regressions early."""
import yaml
from sklearn.datasets import load_breast_cancer


def test_params_yaml_loads():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    assert "prepare" in params
    assert "train" in params
    assert "evaluate" in params
    assert "min_accuracy" in params["evaluate"]


def test_min_accuracy_is_valid_threshold():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    threshold = params["evaluate"]["min_accuracy"]
    assert 0.0 <= threshold <= 1.0


def test_dataset_loads_and_has_expected_shape():
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    assert "target" in df.columns
    assert df.shape[0] > 0
    assert df.isnull().sum().sum() == 0


def test_train_params_are_sane():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    assert params["n_estimators"] > 0
    assert params["max_depth"] > 0
