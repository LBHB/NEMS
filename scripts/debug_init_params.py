#!/usr/bin/env python
"""Debug: Compare initial parameter values between TF and Torch."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'

import numpy as np
import logging
import torch
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from nems.tools.recording import load_recording
from nems.models import Model
from nems.layers import WeightChannels, FiniteImpulseResponse, RectifiedLinear
from nems.backends.tf import TensorFlowBackend
from nems.backends.torch import TorchBackend

def _load_ferret_arrays(recording_uri, stim_key='stim', resp_key='resp', split_idx=4000):
    """Load ferret data using proper epoch-based splitting."""
    rec = load_recording(recording_uri)
    
    # Extract signals
    stim_cont = rec[stim_key].rasterize().as_continuous()
    resp_cont = rec[resp_key].rasterize().as_continuous()
    
    # Get full data
    x_full = stim_cont.T  # (time, channels)
    y_full = resp_cont.T  # (time, channels)
    
    # Normalize on full dataset
    x_mean, x_std = x_full.mean(axis=0), x_full.std(axis=0)
    y_mean, y_std = y_full.mean(axis=0), y_full.std(axis=0)
    
    x_norm = (x_full - x_mean) / (x_std + 1e-8)
    y_norm = (y_full - y_mean) / (y_std + 1e-8)
    
    # Split based on index
    x_train, x_test = x_norm[:split_idx], x_norm[split_idx:]
    y_train, y_test = y_norm[:split_idx], y_norm[split_idx:]
    
    return x_train, y_train, x_test, y_test

# Parameters
rank = 10
fir_taps = 20
recording_uri = os.getenv("NEMS_DB_RECORDING_URI", "/auto/data/nems_db/recordings/338/CLT041c_c6cec16ea49389fffff3880d5742bfc3a3cf4924.tgz")

# Load data
logger.info("Loading ferret data...")
x_train, y_train, x_test, y_test = _load_ferret_arrays(recording_uri)

logger.info(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")

# Build model
logger.info("Building model...")
model = Model(name="test_model")
model.add_layers(
    WeightChannels(shape=(x_train.shape[1], rank)),
    FiniteImpulseResponse(shape=(fir_taps, rank)),
    RectifiedLinear(shape=(1,), no_shift=False, no_offset=False),
)

logger.info("\n=== NEMS Layer Parameters (Initial) ===")
for layer in model.layers:
    logger.info(f"\n{layer.__class__.__name__}:")
    for pname, param in layer.parameters.items():
        vals = param.values
        logger.info(f"  {pname}: shape={vals.shape}, min={vals.min():.6f}, max={vals.max():.6f}, mean={vals.mean():.6f}, std={vals.std():.6f}")

# Create dummy data wrapper
class DummyData:
    def __init__(self, x, y):
        self.inputs = {'stim': x}
        self.targets = {'resp': y}
        self.data_format = 'array'

data = DummyData(x_train, y_train)

# Build torch backend and check initial parameters
logger.info("\n=== Building PyTorch Backend ===")
try:
    torch_backend = TorchBackend(model, data)
    torch_model_dict = torch_backend._build(data)
    
    logger.info("\n=== PyTorch Torch Layer Parameters ===")
    for i, (nems_layer, torch_layer) in enumerate(zip(torch_model_dict['nems_layers'], torch_model_dict['torch_layers'])):
        logger.info(f"\nLayer {i}: {nems_layer.__class__.__name__}")
        logger.info(f"  Torch module: {torch_layer.__class__.__name__}")
        
        for pname, param in torch_layer.named_parameters():
            vals = param.detach().cpu().numpy()
            logger.info(f"    {pname}: shape={vals.shape}, min={vals.min():.6f}, max={vals.max():.6f}, mean={vals.mean():.6f}, std={vals.std():.6f}")
except Exception as e:
    logger.exception(f"Failed to build torch backend: {e}")

# Also build TF backend to compare
logger.info("\n=== Building TensorFlow Backend ===")
try:
    tf_backend = TensorFlowBackend(model, data)
    tf_model_dict = tf_backend._build(data, verbose=0)
    logger.info("TensorFlow backend built successfully")
except Exception as e:
    logger.exception(f"Failed to build TF backend: {e}")

# Test forward pass
logger.info("\n=== Testing Forward Passes ===")
x_test_batch = x_test[:100].astype(np.float32)  # First 100 samples
logger.info(f"Test input shape: {x_test_batch.shape}")
logger.info(f"Test input: min={x_test_batch.min():.6f}, max={x_test_batch.max():.6f}, mean={x_test_batch.mean():.6f}")

try:
    # PyTorch forward
    torch_pred = torch_backend._forward(x_test_batch)
    if hasattr(torch_pred, 'detach'):
        torch_pred_np = torch_pred.detach().cpu().numpy()
    else:
        torch_pred_np = np.asarray(torch_pred)
    
    logger.info(f"\nPyTorch prediction: shape={torch_pred_np.shape}, min={torch_pred_np.min():.6f}, max={torch_pred_np.max():.6f}, mean={torch_pred_np.mean():.6f}")
    logger.info(f"  Contains NaN: {np.isnan(torch_pred_np).any()}")
    logger.info(f"  Contains Inf: {np.isinf(torch_pred_np).any()}")
    
except Exception as e:
    logger.exception(f"PyTorch forward pass failed: {e}")

# Also trace through layer by layer
logger.info("\n=== Layer-by-layer PyTorch Forward ===")
try:
    x = torch.tensor(x_test_batch, dtype=torch.float32)
    logger.info(f"Input to layer 0: shape={x.shape}, min={x.min():.6f}, max={x.max():.6f}, mean={x.mean():.6f}")
    
    for i, torch_layer in enumerate(torch_model_dict['torch_layers']):
        x = torch_layer(x)
        x_np = x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
        logger.info(f"After layer {i}: shape={x_np.shape}, min={x_np.min():.6f}, max={x_np.max():.6f}, mean={x_np.mean():.6f}, contains_nan={np.isnan(x_np).any()}")
        
except Exception as e:
    logger.exception(f"Layer-by-layer forward failed: {e}")
