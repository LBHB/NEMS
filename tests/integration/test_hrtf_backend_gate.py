import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validation" / "hrtf_backend_gate.py"


@pytest.mark.skipif(
    os.getenv("NEMS_ENABLE_HRTF_PARITY_TEST", "0") != "1",
    reason="Set NEMS_ENABLE_HRTF_PARITY_TEST=1 to run HRTF TF vs torch parity gate.",
)
def test_hrtf_backend_parity_gate():
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--backends",
        "tf,torch",
        "--n-timebins",
        "1200",
        "--total-neurons",
        "4",
        "--rank",
        "6",
        "--hidden-units",
        "24,16,8",
        "--min-correlation",
        "-0.25",
        "--max-correlation-delta",
        "0.35",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
