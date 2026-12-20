# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: switch from the deprecated nems.tools.mapping CNN to ACNet | date: 2026-12-20]
"""
NEMS demo 14: Manifold Projection

Project a sound into the "manifold" of auditory cortex: the shared layer of a
population encoding model fit to many A1/PEG neurons, just before the
neuron-specific readout. The projection is a cortical representation of the
sound that does not depend on any one neuron.

The model is ACNet (`nems.models.load_acnet`), a residual CNN fit to ~3000
ferret auditory cortex units. `get_embeddings` takes a wav file path or a
(waveform, fs) pair, makes the matching gammatone spectrogram (level-normalized
to 65 dB SPL, the level of the training sounds) and returns the (T, 200)
embedding at 100 Hz. Tutorial 17 covers more of the ACNet API (precomputed
spectrograms, versions, plotting details).

This tutorial used to use `nems.tools.mapping` (a smaller population CNN
downloaded from S3, 120-dim projection). That module is deprecated but still
works, for reproducing older results:

    from nems.tools import mapping
    modelspec = mapping.load_mapping_model(name='CNN-32')
    projection = mapping.project(modelspec, w=w, fs=fs, verbose=False)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import nems
from nems.models import load_acnet
from nems.tools.demo_data.file_management import datapath

FIGDIR = os.environ.get('NEMS_TUTORIAL_FIGDIR')  # if set, save the figure there instead of showing it

# Demo sound (downloaded with the other demo files)
wav_path = datapath / 'woman_speaking.wav'
if not wav_path.is_file():
    nems.download_demo()

# ACNet with its released weights (v1.0; also 'v2.0', 'v2.1')
model = load_acnet()

# silence_lead=True starts the model from its steady-state response to silence,
# avoiding an edge transient in the first ~300 ms.
emb = model.get_embeddings(str(wav_path), silence_lead=True)      # (T, 200)
gtg = model._to_gtg(str(wav_path))                                 # the spectrogram it saw
print(f'spectrogram {gtg.shape}, embedding {emb.shape} at {model.fs_gtg:.0f} Hz')

# Plot, with embedding dimensions sorted by activity
order = np.argsort(-(emb ** 2).sum(axis=0))
dur = gtg.shape[0] / model.fs_gtg
fig, ax = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True, gridspec_kw={'height_ratios': [1, 2]})
ax[0].imshow(gtg.T, origin='lower', aspect='auto', cmap='gray_r', extent=(0, dur, 0, gtg.shape[1]))
ax[0].set(ylabel='channel\n(low to high freq)', title='woman_speaking.wav: gammatone spectrogram')
ax[1].imshow(emb[:, order].T, origin='lower', aspect='auto', cmap='gray_r', extent=(0, dur, 0, emb.shape[1]))
ax[1].set(ylabel='ACNet dimension\n(sorted by activity)', xlabel='time (s)', title='ACNet manifold projection')
fig.tight_layout()

if FIGDIR:
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, '14_manifold_projection.png'), dpi=150)
    print(f'figure saved in {FIGDIR}')
else:
    plt.show()
# [AGENT EDIT END]
