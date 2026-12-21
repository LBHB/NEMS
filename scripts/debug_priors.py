#!/usr/bin/env python
"""Debug script to check if priors are assigned correctly from NEMS to torch."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'

import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from nems.models import Model
from nems.layers import WeightChannels, FiniteImpulseResponse, RectifiedLinear

def main():
    # Parameters
    rank = 10
    fir_taps = 20
    n_inputs = 36
    
    # Build model
    logger.info("Building model...")
    wc = WeightChannels(shape=(n_inputs, rank))
    fir = FiniteImpulseResponse(fir_taps, rank)
    relu = RectifiedLinear(shape=(1,), no_shift=False, no_offset=False)
    
    model = Model(name="test_model")
    model.add_layers(wc, fir, relu)
    
    logger.info("\n=== NEMS Layer Parameters (Before Priors) ===")
    for layer in model.layers:
        logger.info(f"\nLayer: {layer.__class__.__name__}")
        for pname, param in layer.parameters.items():
            values = param.values
            logger.info(f"  {pname}: shape={values.shape}, mean={values.mean():.4f}, std={values.std():.4f}, frozen={param.is_frozen}")
    
    # Apply priors - IMPORTANT: check if TensorFlow backend applies priors differently
    logger.info("\n\nApplying priors...")
    model.set_priors(options='wc.c:g,fir.c:g,relu.g:g')
    
    logger.info("\n=== NEMS Layer Parameters (After Priors) ===")
    for layer in model.layers:
        logger.info(f"\nLayer: {layer.__class__.__name__}")
        for pname, param in layer.parameters.items():
            values = param.values
            logger.info(f"  {pname}: shape={values.shape}, mean={values.mean():.4f}, std={values.std():.4f}, frozen={param.is_frozen}")
            if param.prior:
                logger.info(f"    prior: {param.prior}")

if __name__ == '__main__':
    main()
