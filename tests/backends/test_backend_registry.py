import pytest
import importlib.util

from nems.backends import get_backend
from scripts.validation.backend_validation import _backend_available


def test_get_backend_torch_registered():
    backend_class = get_backend("torch")
    assert backend_class.__name__ == "TorchBackend"


def test_torch_backend_reports_availability_consistent_with_import():
    backend_class = get_backend("torch")
    available, reason = backend_class.is_available()
    has_torch = importlib.util.find_spec("torch") is not None
    assert available is has_torch
    if has_torch:
        assert reason == ""
    else:
        assert "import failed" in reason.lower()


def test_backend_validation_torch_availability_consistent_with_import():
    available, reason = _backend_available("torch")
    has_torch = importlib.util.find_spec("torch") is not None
    assert available is has_torch
    if has_torch:
        assert reason == ""
    else:
        assert "import failed" in reason.lower()


def test_get_backend_unknown_raises():
    with pytest.raises(NotImplementedError):
        get_backend("definitely_not_real")
