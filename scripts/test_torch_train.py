#!/usr/bin/env python
"""Test PyTorch training directly."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'

import numpy as np
import logging
import torch
logging.basicConfig(level=logging.DEBUG, format='%(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from nems.tools.recording import load_recording
from nems.models import Model
from nems.layers import WeightChannels, FiniteImpulseResponse, RectifiedLinear
from nems.backends.torch import TorchBackend

def _load_ferret_arrays(recording_uri, stim_key='stim', resp_key='resp', cell_index=0):
    """Load ferret data - same as validation script."""
    rec = load_recording(recording_uri)
    
    stim_signal = rec[stim_key].rasterize().as_continuous()
    resp_signal = rec[resp_key].rasterize().as_continuous()
    
    # Select single cell
    resp_signal = resp_signal[[cell_index], :]
    
    # Normalize
    stim_full = np.log1p(np.clip(stim_signal, a_min=0.0, a_max=None))
    resp_mean = float(np.mean(resp_signal))
    resp_std = float(np.std(resp_signal))
    if resp_std < 1e-6:
        resp_std = 1.0
    resp_full = (resp_signal - resp_mean) / resp_std
    
    # Split 50/50 on time axis
    split_idx = stim_full.shape[1] // 2
    stim_train = stim_full[:, :split_idx].T  # (time, channels)
    resp_train = resp_full[:, :split_idx].T
    stim_test = stim_full[:, split_idx:].T
    resp_test = resp_full[:, split_idx:].T
    
    return stim_train, resp_train, stim_test, resp_test

# Load data
logger.info("Loading ferret data...")
recording_uri = os.getenv("NEMS_DB_RECORDING_URI")
x_train, y_train, x_test, y_test = _load_ferret_arrays(recording_uri)

# Build model
logger.info("Building model...")
model = Model(name="test_model")
model.add_layers(
    WeightChannels(shape=(x_train.shape[1], 10)),
    FiniteImpulseResponse(shape=(20, 10)),
    RectifiedLinear(shape=(1,), no_shift=False, no_offset=False),
)

# Create data wrapper
class DummyData:
    def __init__(self, x, y):
        self.inputs = {'stim': x}
        self.targets = {'resp': y}
        self.data_format = 'array'

data = DummyData(x_train, y_train)

# Build backend
logger.info("Building PyTorch backend...")
torch_backend = TorchBackend(model, data)
torch_model_dict = torch_backend._build(data)

# Manually train for a few steps
logger.info("\n=== Manual Training Test ===")
torch = torch_model_dict['torch']
model_torch = torch_model_dict['torch_model']
device = torch_model_dict['device']
dtype = torch_model_dict['dtype']

x = torch.tensor(x_train, dtype=dtype, device=device).unsqueeze(0)  # Add batch dim
y = torch.tensor(y_train, dtype=dtype, device=device).unsqueeze(0)

logger.info(f"Input shape: {x.shape}, Target shape: {y.shape}")

optimizer = torch.optim.Adam(model_torch.parameters(), lr=1e-3)

for epoch in range(20):
    optimizer.zero_grad()
    pred = model_torch(x)
    loss = torch.mean((pred - y) ** 2)
    loss.backward()
    
    # Check gradients
    total_grad_norm = 0
    for p in model_torch.parameters():
        if p.grad is not None:
            total_grad_norm += (p.grad ** 2).sum().item()
    total_grad_norm = np.sqrt(total_grad_norm)
    
    optimizer.step()
    
    if epoch % 5 == 0:
        logger.info(f"Epoch {epoch}: loss={loss.item():.6f}, grad_norm={total_grad_norm:.6f}")

logger.info("\nTraining complete. Checking final parameters...")
for name, param in model_torch.named_parameters():
    if param.grad is not None:
        logger.info(f"{name}: param_min={param.min().item():.6f}, param_max={param.max().item():.6f}, grad_norm={(param.grad**2).sum().sqrt().item():.6e}")
