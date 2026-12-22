# [AGENT EDIT START | agent: claude-opus-5-6 | user: svd | reason: PyTorch backend | date: 2026-12-21]
"""Cost functions for TorchBackend, matching `nems.backends.tf.cost`.

All costs take (response, prediction) with shape (batch, time, channels) and
return a scalar tensor. Bins where the response is NaN are ignored. NaN
predictions where the response is valid are not masked, so that the fit loop can
detect them. Masked bins are zeroed instead of removed, so shapes stay static.
"""

import torch

from nems.tools.lookup import FindCallable


def _mask(response, prediction):
    """Zero both arrays where response isn't finite. Returns r, p, mask."""
    mask = torch.isfinite(response)
    zero = torch.zeros((), dtype=prediction.dtype, device=prediction.device)
    return torch.where(mask, response, zero), torch.where(mask, prediction, zero), mask


def loss_se(response, prediction):
    """Squared error, normalized by the mean squared response."""
    r, p, mask = _mask(response, prediction)
    n = mask.sum()
    return ((r - p).square().sum() / n) / (1e-6 + r.square().sum() / n)


def poisson(response, prediction):
    """Poisson loss."""
    r, p, mask = _mask(response, prediction)
    p = torch.relu(p)
    loss = torch.where(mask, p - r * torch.log(p + 1e-6), torch.zeros_like(p))
    return loss.sum() / mask.sum()


def binary_crossentropy(response, prediction):
    """Binary cross-entropy for predictions between 0 and 1."""
    r, p, mask = _mask(response, prediction)
    eps = 1e-7  # Keras epsilon
    p = p.clamp(eps, 1 - eps)
    loss = -(r * torch.log(p) + (1 - r) * torch.log(1 - p))
    return torch.where(mask, loss, torch.zeros_like(p)).sum() / mask.sum()


def nmse(response, prediction, per_cell=False):
    """Normalized root mean squared error over 10 segments of the time axis.

    Returns
    -------
    mE, sE : mean and standard error across segments, with shape (n_cells,) if
        `per_cell`, otherwise (1,).
    """
    n_time, n_cells = prediction.shape[1], prediction.shape[2]
    if n_time < 10:
        raise ValueError(
            "nmse needs >= 10 time bins (axis 1) to form 10 jackknife segments; "
            f"got {n_time}. For (samples, 1, channels) data use a per-sample cost "
            "such as 'squared_error' or 'binary_crossentropy'.")
    n_per = n_time // 10
    r, p, mask = _mask(response[:, :n_per*10], prediction[:, :n_per*10])

    def segment_sum(x):
        x = x.reshape(-1, 10, n_per, n_cells).sum(dim=(0, 2))  # (10, n_cells)
        return x if per_cell else x.sum(dim=1, keepdim=True)

    n = segment_sum(mask.to(p.dtype))
    valid = n > 0
    n = n.clamp(min=1)
    numers = segment_sum((r - p).square()) / n
    denoms = segment_sum(r.square()) / n
    ratio = numers / torch.where(denoms == 0, torch.ones_like(denoms), denoms)
    # sqrt has infinite slope at 0 (NaN gradient for a perfect or all-zero
    # segment). Keep 0 there, with no gradient.
    zero = ratio == 0
    nmses = torch.where(zero, torch.zeros_like(ratio),
                        torch.where(zero, torch.ones_like(ratio), ratio).sqrt())

    n_valid = valid.sum(dim=0).clamp(min=1)
    mE = torch.where(valid, nmses, torch.zeros_like(nmses)).sum(dim=0) / n_valid
    dev = torch.where(valid, nmses - mE, torch.zeros_like(nmses))
    var = dev.square().sum(dim=0) / n_valid
    return mE, var.clamp(min=1e-20).sqrt() / 10 ** 0.5


def loss_nmse(response, prediction):
    """Normalized mean squared error loss."""
    return nmse(response, prediction)[0].mean()


def loss_nmse_shrinkage(response, prediction, shrink_factor=0.5):
    """Per-cell NMSE, shrunk toward 1 according to its standard error."""
    mE, sE = nmse(response, prediction, per_cell=True)
    m = 1 - mE
    smd = (m.abs() / sE) / shrink_factor
    smd = (1 - smd.clamp(min=1e-10) ** -2).clamp(min=0)
    # NaN compares False, so NaN errors pass through unchanged.
    return torch.where(mE < 1, 1 - m * smd, mE).mean()


cost_nicknames = {'squared_error': loss_se, 'nmse': loss_nmse,
                  'nmse_shrinkage': loss_nmse_shrinkage,
                  'poisson': poisson,
                  'binary_crossentropy': binary_crossentropy}
get_cost = FindCallable({**globals(), **cost_nicknames}, header='Cost')
# [AGENT EDIT END]
