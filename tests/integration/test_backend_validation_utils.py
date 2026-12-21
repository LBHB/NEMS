import numpy as np
import pytest

from scripts.validation.backend_validation import _prediction_to_array


def test_prediction_to_array_passthrough_ndarray():
    prediction = np.array([[1.0], [2.0], [3.0]])
    result = _prediction_to_array(prediction)
    assert np.array_equal(result, prediction)


def test_prediction_to_array_prefers_output_key():
    fallback = np.array([[0.1], [0.2]])
    preferred = np.array([[0.3], [0.4]])
    prediction = {"foo": fallback, "output": preferred}
    result = _prediction_to_array(prediction)
    assert np.array_equal(result, preferred)


def test_prediction_to_array_single_dict_entry():
    only = np.array([[0.8], [0.9]])
    prediction = {"custom": only}
    result = _prediction_to_array(prediction)
    assert np.array_equal(result, only)


def test_prediction_to_array_raises_for_ambiguous_multi_output():
    prediction = {"a": np.array([[1.0]]), "b": np.array([[2.0]])}
    with pytest.raises(ValueError, match="Prediction dict has multiple keys"):
        _prediction_to_array(prediction)
