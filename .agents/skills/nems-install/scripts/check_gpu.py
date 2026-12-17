# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: GPU sanity check for the nems-install skill | date: 2026-12-02]
"""Check that NEMS imports and that TensorFlow can run on the GPU.

Usage:  python check_gpu.py
Exit code 0 = GPU usable, 1 = TF installed but no usable GPU, 2 = TF not installed.
"""
import importlib.metadata as md
import sys

import nems  # import first: preloads pip CUDA libs that TF's RUNPATH misses
print(f"nems     {nems.__file__}")

import numpy as np
print(f"numpy    {np.__version__}")

try:
    import tensorflow as tf
except ImportError:
    print("tensorflow not installed (CPU/scipy backend only). Install with pip install -e NEMS[dev,tf]")
    sys.exit(2)
print(f"tf       {tf.__version__}  built with CUDA: {tf.test.is_built_with_cuda()}")

for pkg in ("nvidia-cudnn-cu12", "nvidia-cusolver-cu12", "nvidia-cublas-cu12"):
    try:
        print(f"{pkg:22s} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg:22s} not installed")

gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs     {gpus}")
if not gpus:
    print("No GPU visible. See the troubleshooting table in SKILL.md.")
    sys.exit(1)

for g in gpus:
    d = tf.config.experimental.get_device_details(g)
    print(f"  {g.name}: {d.get('device_name')} compute capability {d.get('compute_capability')}")

# small conv1d forward + gradient: exercises cuDNN, which is what NEMS FIR/conv layers use
try:
    with tf.device("/GPU:0"):
        x = tf.random.normal((4, 200, 18))
        w = tf.Variable(tf.random.normal((15, 18, 8)))
        with tf.GradientTape() as tape:
            y = tf.reduce_sum(tf.nn.conv1d(x, w, stride=1, padding="VALID") ** 2)
        g = tape.gradient(y, w)
    print(f"conv1d on {y.device}: OK (grad norm {float(tf.norm(g)):.3g})")
except Exception as e:  # noqa: BLE001
    print(f"conv1d on GPU FAILED: {e}")
    sys.exit(1)
sys.exit(0)
# [AGENT EDIT END]
