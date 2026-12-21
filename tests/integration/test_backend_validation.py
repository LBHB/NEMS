import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validation" / "backend_validation.py"
RECORDING_URI = os.getenv("NEMS_DB_RECORDING_URI")


@pytest.mark.skipif(not RECORDING_URI, reason="Set NEMS_DB_RECORDING_URI to run nems_db integration validation.")
def test_tf_backend_smoke_validation():
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--mode",
        "smoke",
        "--backend",
        "tf",
        "--recording-uri",
        RECORDING_URI,
        "--max-timebins",
        "2500",
        "--min-correlation",
        "0.0",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


@pytest.mark.skipif(
    os.getenv("NEMS_ENABLE_TORCH_PARITY_TEST", "0") != "1",
    reason="Set NEMS_ENABLE_TORCH_PARITY_TEST=1 to enforce TF vs Torch parity gate.",
)
@pytest.mark.skipif(not RECORDING_URI, reason="Set NEMS_DB_RECORDING_URI to run nems_db integration validation.")
def test_tf_torch_parity_validation():
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--mode",
        "parity",
        "--backends",
        "tf,torch",
        "--recording-uri",
        RECORDING_URI,
        "--max-timebins",
        "2500",
        "--min-correlation",
        "0.0",
        "--max-correlation-delta",
        "0.20",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
