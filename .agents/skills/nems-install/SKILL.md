---
name: nems-install
description: Install NEMS (PyNEMS) from source into a conda or venv environment, with or without TensorFlow, and verify that TensorFlow can use the GPU (CUDA/cuDNN pip wheels, libcusolver, LD_LIBRARY_PATH, old Pascal GPUs). Use when setting up NEMS, when `import nems` or `import tensorflow` fails, or when TF fits run on CPU even though the machine has an NVIDIA GPU.
---
<!-- [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: stub install skill | date: 2026-12-02] -->

# Installing NEMS

> **Stub.** Covers the common path. Full install notes (Windows/VSCode, PyPI) are in `README.md`.

## 1. Environment

Python 3.12 is the tested version (3.9-3.12 work). NumPy `>= 1.24.4`, including
NumPy 2.x, is supported.

```bash
git clone https://github.com/LBHB/NEMS.git
conda create -n nems python=3.12 ipython && conda activate nems
# or: python3.12 -m venv nems-env && source nems-env/bin/activate
```

## 2. Install

| Need | Command |
|---|---|
| CPU only (scipy backend) | `pip install -e NEMS[dev]` |
| TensorFlow + GPU (Linux) | `pip install -e NEMS[dev,tf]` |
| PyTorch (GPU on Linux) | `pip install -e NEMS[dev,torch]` |

`[tf]` installs `tensorflow[and-cuda]`, which pulls CUDA and cuDNN in as pip wheels
(`nvidia-*-cu12`). No system CUDA toolkit is needed, only a recent NVIDIA driver (`nvidia-smi`).
TensorFlow is optional. NEMS imports it only when `backend='tf'` is used. The same goes for PyTorch
and `backend='torch'`.

## 3. Verify

```bash
pytest NEMS                               # CPU test suite
python NEMS/.agents/skills/nems-install/scripts/check_gpu.py   # GPU check (see below)
```

Run checks from outside any directory that contains a stray `nems/` folder. A local `nems/`
directory on the path shadows the installed package.

## 4. GPU troubleshooting

`check_gpu.py` prints the TF version, visible GPUs, the cuDNN wheel version, and runs a tiny
conv1d on the GPU. Typical failures:

| Symptom | Cause | Fix |
|---|---|---|
| `list_physical_devices('GPU')` returns `[]`, log says "Cannot dlopen some GPU libraries" | TF's wheel RUNPATH misses a pip CUDA lib (TF 2.21: `libcusolver.so.11`) | `import nems` **before** `import tensorflow`. `nems/__init__.py` calls `nems.tools.cuda_libs.preload_cuda_libs()`, which dlopens the missing lib. Otherwise add `site-packages/nvidia/*/lib` to `LD_LIBRARY_PATH` (README §3b conda activate hook) |
| Works in an activated shell but not in PyCharm/VSCode/cron/cluster jobs | activate hook skipped when `envs/<env>/bin/python` is run directly | rely on the preload above, or set `LD_LIBRARY_PATH` in the tool's env settings (`os.environ` from inside Python is too late) |
| GPU found, but every conv fails: "No algorithm worked!" | Pascal GPU (GTX 10xx, compute capability 6.x) and cuDNN > 9.10 (no sm_6x kernels) | `pip install nvidia-cudnn-cu12==9.10.2.21` and pin it (pip constraints file). Keep the NVIDIA driver on the 580 branch, the last with Pascal support |
| "Driver/library version mismatch" from `nvidia-smi` | driver updated without reboot | reboot or reload the driver (admin task) |
| Fit results differ slightly between TF and numpy evaluate | TF32 matmul on Ampere+ | already disabled in `nems/backends/tf/__init__.py` |

To see which library TF could not load:

```bash
TF_CPP_MAX_VLOG_LEVEL=1 python -c "import tensorflow as tf; tf.config.list_physical_devices('GPU')" 2>&1 | grep "Could not load"
```

## TODO (expand this stub)
- macOS / Apple silicon (`tensorflow-metal`?) and Windows (WSL2) notes
- uv-based install (`uv.lock` exists in the repo)
- Matplotlib backend setup for interactive tutorial figures (README "Visualization")
