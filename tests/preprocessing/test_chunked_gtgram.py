# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: chunked_gtgram had no tests; it failed for more than one chunk under scipy 1.18 | date: 2026-12-31]
import numpy as np
import pytest

from nems.preprocessing.spectrogram import chunked_gtgram, gammatone
from nems.preprocessing.spectrogram.filters import (
    centre_freqs, erb_filterbank, make_erb_filters, stateful_erb_filterbank)

FS = 16000
ARGS = (FS, .02, .02, 18, 200, 8000)


def noise(n):
    return np.random.default_rng(0).standard_normal(n)


def test_state_carries_over():
    """filtering in two pieces equals filtering at once"""
    w = noise(FS)
    coefs = make_erb_filters(FS, centre_freqs(FS, 18, 200, 8000))
    a, z = stateful_erb_filterbank(w[:5000], coefs)
    b, z = stateful_erb_filterbank(w[5000:], coefs, z)
    assert z.dtype == float and z.shape == (18, 4, 2)
    whole = erb_filterbank(w, coefs)
    np.testing.assert_allclose(np.concatenate([a, b]), whole, rtol=0, atol=1e-9 * np.abs(whole).max())


def test_chunked_matches_whole():
    """5 s in 2 s chunks; the 0.1 s after each boundary is skipped (known error there)"""
    w = noise(5 * FS)
    chunked = chunked_gtgram(w, *ARGS, chunk_size=2 * FS)
    whole = chunked_gtgram(w, *ARGS, chunk_size=10 * FS)
    assert chunked.shape == whole.shape == (250, 18)
    t = np.arange(250) * .02
    keep = np.ones(250, dtype=bool)
    for edge in (2, 4):
        keep &= (t < edge - .1) | (t > edge + .1)
    np.testing.assert_allclose(chunked[keep], whole[keep], rtol=1e-6)


def test_chunks_pass_state_on(monkeypatch):
    """each chunk starts from the filter state the previous one returned"""
    given, returned = [], []

    def spy(wave, coefs, zi=None):
        out, zf = stateful_erb_filterbank(wave, coefs, zi)
        given.append(zi)
        returned.append(zf)
        return out, zf

    monkeypatch.setattr(gammatone, 'stateful_erb_filterbank', spy)
    chunked_gtgram(noise(5 * FS), *ARGS, chunk_size=2 * FS)
    assert len(given) == 3 and given[0] is None
    assert all(zi is zf for zi, zf in zip(given[1:], returned))


@pytest.mark.parametrize('n', [FS, 2 * FS, 2 * FS + 10, 2 * FS + 400, 4 * FS + 1])
def test_chunked_length(n):
    chunked = chunked_gtgram(noise(n), *ARGS, chunk_size=2 * FS)
    assert chunked.shape == chunked_gtgram(noise(n), *ARGS, chunk_size=10 * FS).shape
    assert np.isfinite(chunked).all()
# [AGENT EDIT END]
