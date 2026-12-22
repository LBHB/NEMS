# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""Tools for optimizing NEMS Models with PyTorch."""

import torch

# cuDNN convolutions use TensorFloat-32 by default on Ampere+ GPUs (~1e-3
# relative precision), so predictions drift from numpy's float32 evaluate().
# The TF backend disables TF32 for the same reason. Matmul TF32 is already off
# by default in torch.
torch.backends.cudnn.allow_tf32 = False

from .backend import TorchBackend
from .layer_tools import NemsTorchLayer
# [AGENT EDIT END]
