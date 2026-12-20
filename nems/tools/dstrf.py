"""
Functions for computing and analyzing dSTRFs from NEMS model fits
"""

import numpy as np
import logging
import warnings

log = logging.getLogger(__name__)

# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: pc_var output: fraction of total dSTRF variance per component | date: 2026-12-20]
def compute_dpcs(dstrf, pc_count=3, norm_mag=False, snr_threshold=5, first_lin=False,
                 as_dict=False, flip_sign=True, method='pca', return_var=False):
# [AGENT EDIT END]
    """
    Perform PCA on 4D dstrf matrix, separately for each output channel
    dstrf matrix is [output X time X input channel X time lag]
    :param dstrf: dict, np.array
        dict: {input1: dstrf_input1, input2: dstrf_input2, ...} supports multiple inputs
        np.array: [outchan X sample X freq X lag] dstrf matrix for a single input
    :param pc_count:  int
       number of PCs to return for each output channel
    :param norm_mag: bool
       if True, pc_mag returned as fraction variance, otherwise raw varaince
    :param snr_threshold: float
       excloude outlier dstrf samples with high variance: variance(sample)/average_variance > snr_threshold
    :param as_dict: bool
       if True, return results as a dict rather than tuple
    :param return_var: bool
       if True (and as_dict is False), return (pcs, pc_mag, pc_var)
    :return: depends on input format:
        as_dict==True: dict with keys pcs, pc_mag, pc_var, projection, mean
        as_dict==False: tuple: (pcs, pc_mag), or (pcs, pc_mag, pc_var) if return_var
      pc_mag (pc, unit): sqrt(explained variance), or sqrt(explained variance ratio) if norm_mag
        (first_lin: plain variance fraction if norm_mag; method='fa': relative weight)
      pc_var (pc, unit): fraction of the unit's total dSTRF variance (around its mean dSTRF, over
        the samples used for the fit) along each component; for PCA this is the explained variance
        ratio. Same definition for every method (fa components are not orthogonal, so their
        fractions can overlap). NaN for degenerate units.
    """

    from sklearn.decomposition import PCA, FactorAnalysis

    if type(dstrf) is not dict:
        # convert to dict format for compatibility
        dstrf = {'input': dstrf}
        
    return_dict = {}
    for input_name, input_dstrf in dstrf.items():
        channel_count = input_dstrf.shape[0]
        s = list(input_dstrf.shape)
        s[1] = pc_count
        dmean = np.zeros([s[0]]+s[2:])
        pcs = np.zeros(s)
        pc_mag = np.zeros((pc_count, channel_count))
        pc_var = np.full((pc_count, channel_count), np.nan)  # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: pc_var output: fraction of total dSTRF variance per component | date: 2026-12-20]
        projection = np.zeros((channel_count, input_dstrf.shape[1], pc_count))

        for c in range(channel_count):
            features = np.reshape(input_dstrf[c, :, :, :], (input_dstrf.shape[1], s[2] * s[3]))
            feature_count0 = features.shape[0]

            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: degenerate units (all-zero / NaN dSTRFs, or zero variance) get NaN dPCs instead of crashing PCA | date: 2026-12-17]
            finite_rows = np.all(np.isfinite(features), axis=1)
            if snr_threshold is not None:
                with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    mean_features = features[finite_rows].mean(axis=0, keepdims=True)
                    noise = np.std(features - mean_features, axis=1) / np.std(mean_features)
                keep = finite_rows & (noise <= snr_threshold)
                fit_features = features[keep, :]
                feature_count = fit_features.shape[0]
                log.info(f"{c}: Computing dPCs with {feature_count}/{feature_count0} dSTRFs")
            else:
                fit_features = features[finite_rows, :]
                feature_count = fit_features.shape[0]

            total_var = fit_features.var(axis=0).sum() if feature_count > 1 else 0.0
            # relative test: identical dSTRFs leave round-off variance (~1e-32), not exactly 0
            energy = (fit_features ** 2).mean(axis=0).sum() if feature_count > 0 else 0.0
            if (feature_count < max(pc_count, 2)) or not np.isfinite(total_var) or \
                    (total_var <= 1e-10 * energy) or (energy <= 0):
                log.warning(f"{c}: degenerate dSTRFs ({feature_count}/{feature_count0} usable, "
                            f"total variance {total_var:.3g}); dPCs set to NaN")
                with np.errstate(invalid='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    dmean[c] = np.reshape(features[finite_rows].mean(axis=0) if finite_rows.any()
                                          else np.full(s[2] * s[3], np.nan), [s[2], s[3]])
                pcs[c] = np.nan
                pc_mag[:, c] = np.nan
                projection[c] = np.nan
                continue
            # [AGENT EDIT END]

            if first_lin:
                m = fit_features.mean(axis=0, keepdims=True)
                m = m / np.sqrt((m**2).sum())
                mproj = fit_features @ m.T
                mproj_variance = mproj.var(ddof=1)
                fit_features1 = fit_features - mproj @ m

                mproj_all = features @ m.T
                features1 = features - mproj_all @ m

                #f,ax=plt.subplots(3,5)
                #for i in range(5):
                #    mm=np.max(np.abs(fit_features[i,:]))
                #    ax[0,i].imshow(np.reshape(fit_features[i,:],(s[2],s[3])), vmin=-mm, vmax=mm)
                #    ax[1,i].imshow(np.reshape(m*mproj[i],(s[2],s[3])), vmin=-mm, vmax=mm)
                #    ax[2,i].imshow(np.reshape(fit_features[i,:]-m*mproj[i],(s[2],s[3])), vmin=-mm, vmax=mm)
                pca = PCA(n_components=pc_count-1)
                try:
                    pca = pca.fit(fit_features1)
                except:
                    log.info(f"Error on pca.fit: {fit_features.shape} -> {fit_features1.shape}")
                transformed_pca = np.concatenate([mproj_all, pca.transform(features1)], axis=1)
                components = np.concatenate([m,pca.components_], axis=0)

                variance = np.concatenate([[mproj_variance], pca.explained_variance_])
                if norm_mag:
                    variance = variance/variance.sum()
                else:
                    # Do we really want sqrt??
                    variance = variance ** 0.5
            else:
                if feature_count==0:
                    print('Zero features?')

                if method == 'pca':
                    p = PCA(n_components=pc_count)
                    p = p.fit(fit_features)
                    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: non-finite dSTRF rows get NaN projections | date: 2026-12-17]
                    transformed_pca = np.full((features.shape[0], pc_count), np.nan)
                    transformed_pca[finite_rows] = p.transform(features[finite_rows])
                    # [AGENT EDIT END]
                    components = p.components_
                    if norm_mag:
                        variance = np.sqrt(p.explained_variance_ratio_)
                    else:
                        variance = np.sqrt(p.explained_variance_)

                elif method == 'fa':
                    p = FactorAnalysis(n_components=pc_count)
                    p = p.fit(fit_features)
                    transformed_pca = p.transform(features)

                    # evar = p.explained_variance_ratio_
                    pcoefs = p.components_
                    evar = (pcoefs ** 2).mean(axis=1)
                    #evar = 1 / (evar + (evar == 0) * 10000)
                    evar = evar / evar.sum()

                    ii = np.argsort(-evar)
                    variance = evar[ii]
                    components = p.components_[ii]
                    components = components / components.std(axis=1, keepdims=True)
                    transformed_pca = transformed_pca[:, ii]

                    #log.info(f"Sorted dim variance: {variance}")

            dmean[c] = np.reshape(features.mean(axis=0), [s[2], s[3]])
            pcs[c, :, :, :] = np.reshape(components, [pc_count, s[2], s[3]])
            pc_mag[:, c] = variance[:pc_count]
            # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: pc_var output: fraction of total dSTRF variance per component | date: 2026-12-20]
            cn = components / np.linalg.norm(components, axis=1, keepdims=True)
            fc = fit_features - fit_features.mean(axis=0, keepdims=True)
            pc_var[:, c] = ((fc @ cn.T) ** 2).mean(axis=0)[:pc_count] / total_var
            # [AGENT EDIT END]
            #print(projection.shape, transformed_pca.shape)
            projection[c, :, :] = transformed_pca

            if flip_sign:
                # if pc is net negative, flip sign so that mean is positive
                for oi in range(pc_count):
                    if pcs[c, oi].sum()<0:
                        #log.info(f"Flipping sign of c={c}, pc={oi}, projection oi=dim2, shape={transformed_pca.shape}")
                        pcs[c, oi] = -pcs[c,oi]
                        projection[c, :, oi] = -projection[c, :, oi]
        return_dict[input_name] = {'pcs': pcs, 'pc_mag': pc_mag, 'pc_var': pc_var,  # [AGENT EDIT | agent: claude-opus-5-5 | user: svd | reason: pc_var output | date: 2026-12-20]
                                   'projection': projection, 'mean': dmean}

    if as_dict:
        return return_dict
    # [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: return_var adds pc_var to the tuple | date: 2026-12-20]
    elif return_var:
        return return_dict['input']['pcs'], return_dict['input']['pc_mag'], return_dict['input']['pc_var']
    # [AGENT EDIT END]
    else:
        return return_dict['input']['pcs'], return_dict['input']['pc_mag']


# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: move dpc_project, dpc_sign_by_resp, histmean2d from nems_db; stand-alone SSRF compute/plot | date: 2026-12-18]
def dpc_project(dpcs, X):
    """Project a stimulus onto dPC kernels.

    Causal, zero-padded convolution (the same as an FIR layer), done as one
    (T x chans) @ (chans x n*pc) matrix multiply per lag for all units at once.

    :param dpcs: np.array, (n, pc, chans, lags) or (pc, chans, lags) for one unit.
        Lag order as returned by `compute_dpcs`: last lag index = lag 0.
    :param X: np.array, (T, chans) stimulus, the input the dPCs were computed on
    :return: (n, pc, T), or (pc, T) for 3-D dpcs
    """
    dpcs = np.asarray(dpcs)
    one = dpcs.ndim == 3
    if one:
        dpcs = dpcs[np.newaxis]
    n, p, c, L = dpcs.shape
    # per-lag weights as contiguous (chans, n*pc) blocks: a strided view drops numpy off BLAS (~50x slower)
    W = np.ascontiguousarray(np.moveaxis(dpcs.reshape(n * p, c, L), 2, 0).transpose(0, 2, 1),
                             dtype=np.float64)  # (L, c, n*p)
    X = np.ascontiguousarray(X, dtype=np.float64)
    T = X.shape[0]
    Y = np.zeros((T, n * p))
    for k in range(min(L, T)):
        Y[k:] += X[:T - k] @ W[L - 1 - k]
    Y = np.ascontiguousarray(Y.T).reshape(n, p, T)
    return Y[0] if one else Y


def dpc_sign_by_resp(dpcs, X, resp, chunk=4):
    """Flip each dPC so that the stimulus projected onto it correlates positively with the response.

    PCA signs are arbitrary. After this, positive dPC weights mean "more of this
    stimulus pattern, more response".

    :param dpcs: (n, pc, chans, lags), last lag index = lag 0
    :param X: stimulus (T, chans), the input the dPCs were computed on
    :param resp: response (T, n), columns matching dpcs' first axis (eg the
        response or the model prediction for those units); NaN bins are skipped
    :param chunk: units projected at a time (limits memory)
    :return: (dpcs with signs applied (copy), corr (n, pc) after the flip)
    """
    dpcs = np.array(dpcs, copy=True)
    resp = np.asarray(resp)
    if resp.ndim == 1:
        resp = resp[:, np.newaxis]
    n, p = dpcs.shape[:2]
    corr = np.full((n, p), np.nan)
    for i0 in range(0, n, chunk):
        Y = dpc_project(dpcs[i0:i0 + chunk], X)                              # (chunk, pc, T)
        for j in range(Y.shape[0]):
            r_ = resp[:, i0 + j]
            ok = np.isfinite(r_)
            if ok.sum() < 3 or np.std(r_[ok]) == 0:
                continue
            for k in range(p):
                y = Y[j, k, ok]
                if np.std(y) == 0:
                    continue
                c = np.corrcoef(y, r_[ok])[0, 1]
                if c < 0:
                    dpcs[i0 + j, k] = -dpcs[i0 + j, k]
                    c = -c
                corr[i0 + j, k] = c
    return dpcs, corr


def histmean2d(a, b, d, bins=10, ax=None, spont=None, ex_pct=0.05,
               cmap='viridis', vmin=None, vmax=None, zerolines=True,
               minN=1, flipZ=True, Z=None, add_colorbar=False, av=None, bv=None,
               show_plot=True, overlap_fraction=1.0):
    """Mean of d in a 2-D grid of bins over (a, b), eg the response as a function
    of the stimulus projected onto two dPCs.

    :param a, b: (T,) coordinates (eg two dPC projections)
    :param d: (T,) value averaged in each bin (eg response or prediction)
    :param bins: number of bins along each axis
    :param ex_pct: bin range is the [ex_pct, 100 - ex_pct] percentile of a and b (in percent)
    :param spont: subtracted from every bin; None = the value of the bin nearest (0, 0)
    :param minN: bins with fewer than minN samples are NaN
    :param overlap_fraction: each bin averages over a window (1 + overlap_fraction) bins
        wide, centered on the bin (0 = non-overlapping bins)
    :param Z: precomputed (bins, bins) map: skip the averaging and only plot
    :param av, bv: bin edges (bins + 1,), override the percentile range
    :param show_plot: draw the map in ax (new figure if ax is None)
    :return: ac, bc (bin centers), Z (bins_b, bins_a) mean d - spont, N (samples per bin)
    """
    keep = np.isfinite(a) & np.isfinite(b)
    if av is None:
        ab = np.percentile(a[keep], [ex_pct, 100 - ex_pct])
        av = np.linspace(ab[0], ab[1], bins + 1)
    if bv is None:
        bb = np.percentile(b[keep], [ex_pct, 100 - ex_pct])
        bv = np.linspace(bb[0], bb[1], bins + 1)
    ac = (av[:-1] + av[1:]) / 2
    bc = (bv[:-1] + bv[1:]) / 2

    mmv = np.zeros((bins, bins)) * np.nan
    N = np.zeros((bins, bins))
    if Z is None:
        a_width = av[1] - av[0]
        b_width = bv[1] - bv[0]
        a_overlap = a_width * overlap_fraction
        b_overlap = b_width * overlap_fraction

        for i_, a_center in enumerate(ac):
            for j_, b_center in enumerate(bc):
                if overlap_fraction > 0:
                    # overlapping windows centered on bin centers
                    a_half_window = (a_width + a_overlap) / 2
                    b_half_window = (b_width + b_overlap) / 2
                    a_min, a_max = a_center - a_half_window, a_center + a_half_window
                    b_min, b_max = b_center - b_half_window, b_center + b_half_window
                else:
                    a_min, a_max = av[i_], av[i_ + 1]
                    b_min, b_max = bv[j_], bv[j_ + 1]
                v_ = (a >= a_min) & (a < a_max) & (b >= b_min) & (b < b_max) & np.isfinite(d)
                if v_.sum() > 0:
                    mmv[j_, i_] = np.nanmean(d[v_])
                    N[j_, i_] = v_.sum()

        if spont is None:
            # value of the bin nearest (0, 0)
            zi = np.argmin(np.abs(ac))
            zj = np.argmin(np.abs(bc))
            spont = mmv[zj, zi]
        mmv -= spont
        mmv[N < minN] = np.nan
        Z = mmv

    if show_plot:
        import matplotlib.pyplot as plt
        if ax is None:
            f, ax = plt.subplots()
        if (vmin is None) or (vmax is None):
            vmin, vmax = np.percentile(Z[np.isfinite(Z)], [2, 98])
        Z_ = np.flipud(Z) if flipZ else Z
        astep = (av[1] - av[0]) / 2
        bstep = (bv[1] - bv[0]) / 2
        im = ax.imshow(Z_, extent=[av[0] - astep, av[-1] + astep, bv[0] - bstep, bv[-1] + bstep],
                       interpolation='none', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        if add_colorbar:
            plt.colorbar(im, ax=ax)
        if zerolines:
            ax.axhline(0, ls='--', lw=0.5, color='gray')
            ax.axvline(0, ls='--', lw=0.5, color='gray')

    return ac, bc, Z, N


def compute_ssrf(X, y, dpcs, pairs=((0, 1), (0, 2)), bins=20, ex_pct=0.025, minN=2,
                 spont=None, mask=None, overlap_fraction=1.0):
    """Subspace receptive field (SSRF) of one unit: its mean response (or model
    prediction) as a function of the stimulus projected onto pairs of its dPCs.

    Stand-alone: needs only the stimulus, the response/prediction and the dPCs,
    not the model.

    :param X: (T, chans) stimulus, the input the dPCs were computed on
    :param y: (T,) response or prediction of the unit, aligned with X
    :param dpcs: (pc, chans, lags) dPCs of the unit, last lag index = lag 0
        (eg `compute_dpcs(...)[0][unit]`)
    :param pairs: dPC index pairs (x axis, y axis), 0-based
    :param bins, ex_pct, minN, overlap_fraction: passed to `histmean2d`
    :param spont: subtracted from every map; None = the mean y in the bin nearest
        (0, 0) of the first pair, used for all pairs so the maps share a baseline
    :param mask: (T,) bool, time bins to include (default all bins where y is finite)
    :return: dict with keys
        'pairs', 'ac', 'bc', 'Z', 'N' (one entry per pair; Z is (bins, bins), rows = y-axis dPC),
        'proj' (pc, T) the stimulus projected onto each dPC, 'y', 'spont'
    """
    dpcs = np.asarray(dpcs)
    if dpcs.ndim != 3:
        raise ValueError(f"dpcs must be (pc, chans, lags) for one unit, got shape {dpcs.shape}")
    y = np.asarray(y, dtype=float).ravel()
    if X.shape[0] != len(y):
        raise ValueError(f"X has {X.shape[0]} time bins, y has {len(y)}")
    need = max(max(p) for p in pairs) + 1
    if need > dpcs.shape[0]:
        raise ValueError(f"pairs need {need} dPCs, dpcs has {dpcs.shape[0]}")

    proj = dpc_project(dpcs[:need], X)                       # (pc, T)
    y_ = y.copy()
    if mask is not None:
        y_[~np.asarray(mask, dtype=bool)] = np.nan
    out = {'pairs': [tuple(p) for p in pairs], 'ac': [], 'bc': [], 'Z': [], 'N': [], 'proj': proj, 'y': y_}
    for p1, p2 in pairs:
        ac, bc, Z, N = histmean2d(proj[p1], proj[p2], y_, bins=bins, spont=0, ex_pct=ex_pct,
                                  minN=minN, show_plot=False, overlap_fraction=overlap_fraction)
        for k, v in zip(['ac', 'bc', 'Z', 'N'], [ac, bc, Z, N]):
            out[k].append(v)
    if spont is None:
        ac, bc, Z = out['ac'][0], out['bc'][0], out['Z'][0]
        spont = Z[np.argmin(np.abs(bc)), np.argmin(np.abs(ac))]
        if not np.isfinite(spont):
            spont = np.nanmean(y_)
    out['Z'] = [Z - spont for Z in out['Z']]
    out['spont'] = spont
    return out


def plot_ssrf(ssrf=None, X=None, y=None, dpcs=None, ax=None, cmap='Greens', vmin=None, vmax=None,
              clim_pct=(5, 95), zerolines=True, labels=True, add_colorbar=False, **kwargs):
    """Plot a unit's SSRF maps, one panel per dPC pair.

    Pass either `ssrf` (from `compute_ssrf`) or X, y, dpcs (and any `compute_ssrf`
    options as kwargs). All panels share one color scale: vmin/vmax, or the
    clim_pct percentiles of all the maps.

    :param ax: list of axes, one per pair (default: a new 1 x n_pairs figure)
    :return: (axes, ssrf)
    """
    import matplotlib.pyplot as plt
    if ssrf is None:
        if X is None or y is None or dpcs is None:
            raise ValueError("pass ssrf, or X, y and dpcs")
        ssrf = compute_ssrf(X, y, dpcs, **kwargs)
    pairs = ssrf['pairs']
    if ax is None:
        f, ax = plt.subplots(1, len(pairs), figsize=(2.2 * len(pairs), 2.0), squeeze=False)
        ax = ax[0]
    ax = np.atleast_1d(ax)
    if (vmin is None) or (vmax is None):
        zz = np.concatenate([Z[np.isfinite(Z)] for Z in ssrf['Z']])
        lo, hi = np.percentile(zz, clim_pct) if len(zz) else (0, 1)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    proj = ssrf['proj']
    for a, (p1, p2), ac, bc, Z in zip(ax, pairs, ssrf['ac'], ssrf['bc'], ssrf['Z']):
        # bin edges from the centers, so the map is drawn where it was computed
        av = np.concatenate([ac - (ac[1] - ac[0]) / 2, [ac[-1] + (ac[1] - ac[0]) / 2]])
        bv = np.concatenate([bc - (bc[1] - bc[0]) / 2, [bc[-1] + (bc[1] - bc[0]) / 2]])
        histmean2d(proj[p1], proj[p2], ssrf['y'], bins=len(ac), av=av, bv=bv, Z=Z, ax=a, cmap=cmap,
                   vmin=vmin, vmax=vmax, zerolines=zerolines, add_colorbar=add_colorbar)
        if labels:
            a.set_xlabel(f'dPC{p1 + 1}')
            a.set_ylabel(f'dPC{p2 + 1}')
    return ax, ssrf
# [AGENT EDIT END]


# [AGENT EDIT START | agent: claude-opus-5-5 | user: svd | reason: move nl_marginal, tsi_color, dpc_marginals from nems_db (nems_lbhb.analysis.dstrf); array-based dpc_marginals | date: 2026-12-20]
TSI_COLORS = ('#377eb8', '#ff7f00', '#4daf4a')   # inverted U, monotonic, U-shaped


def nl_marginal(xx, yy, smoothwin=7, ex_pct=0.05, bins=25):
    """1-D binned mean of yy as a function of xx, and its tuning symmetry index (TSI).

    :param xx: (T,) eg the stimulus projected onto one dPC
    :param yy: (T,) response or prediction; NaN samples are skipped
    :param smoothwin: hanning smoothing window (bins) applied to the binned means (< 3: none)
    :param ex_pct: bin range is the [ex_pct, 100 - ex_pct] percentile of xx (in percent)
    :param bins: number of equal-width bins
    :return: (x, y, tsi): bin means of xx (bins,), smoothed bin means of yy (bins,), and
        TSI = 1 - |sum(dy)| / sum(|dy|), signed: ~0 monotonic, > 0 U-shaped (both ends of xx
        excite), < 0 inverted U (peaked in the middle)
    """
    from nems.preprocessing.filters import smooth
    ab = np.percentile(xx, [ex_pct, 100 - ex_pct])
    bb = np.linspace(ab[0], ab[1], bins + 1)
    result = np.zeros((2, bins))
    xx, yy = np.asarray(xx, dtype=float), np.asarray(yy, dtype=float)
    idx = np.digitize(xx, bb) - 1                    # bin i <=> bb[i] <= x < bb[i+1]
    ok = (idx >= 0) & (idx < bins) & np.isfinite(yy) & np.isfinite(xx)
    n_ = np.bincount(idx[ok], minlength=bins)
    nz = n_ > 0
    result[0, nz] = np.bincount(idx[ok], weights=xx[ok], minlength=bins)[nz] / n_[nz]
    result[1, nz] = np.bincount(idx[ok], weights=yy[ok], minlength=bins)[nz] / n_[nz]
    x_ = result[0]
    y_ = smooth(result[1], window_len=smoothwin)
    dy = np.diff(y_)
    dx = (x_[:-1] + x_[1:]) / 2
    asym = 1 - np.abs(np.sum(dy)) / np.sum(np.abs(dy))
    if (dy > 0).sum() == 0:
        asym = -asym
    elif (dy < 0).sum() == 0:
        asym = asym
    elif (np.mean(dx[dy > 0]) - np.mean(dx[dy < 0])) < 0:
        asym = -asym
    return x_, y_, asym


def tsi_color(tsi, bd=0.33, colors=TSI_COLORS):
    """Color for a tuning symmetry index: colors[0] if tsi < -bd (inverted U),
    colors[1] if |tsi| <= bd (monotonic), colors[2] if tsi > bd (U-shaped)."""
    return colors[0 if tsi < -bd else (1 if tsi < bd else 2)]


def dpc_marginals(dpcs, X, resp, out_channels=None, pc_count=3, ex_pct=0.025, bins=25, smoothwin=7,
                  stride=1, flip_sign=True, flip_lags=4, exclude_silence=True, norm_x=True):
    """1-D marginal tuning of each unit's response along each of its dPCs, with tuning symmetry indexes.

    Projects X onto each unit's first pc_count dPCs (`dpc_project`), then for each dPC bins the projection
    and averages the response in each bin (`nl_marginal`, which also gives the TSI: ~0 monotonic,
    > 0 U-shaped (both signs excite), < 0 inverted U).

    :param dpcs: (n, pc, chans, lags), last lag index = lag 0 (eg `compute_dpcs(...)[0]`). A single shared
        subspace for all units: pass it repeated, eg np.repeat(d[:1], n, axis=0)
    :param X: stimulus, (T * stride, chans), the input the dPCs were computed on
    :param resp: response or prediction, (T, n), column j matching dpcs[j] (eg Y[:, units]); or a list of
        such arrays (eg [pred, resp]), in which case x / y / tsi are lists with one entry per array
    :param out_channels: indices into dpcs / resp columns to compute (default all)
    :param stride: stim samples per resp sample (the projection is downsampled by stride)
    :param flip_sign: orient each dPC (and its projection). True / 'kernel': mean of its last flip_lags lags
        (shortest latency) positive; 'resp': response (first of resp) increases with the projection
        (corr > 0); False: as given. TSI is unchanged by the flip
    :param exclude_silence: drop samples where sum(X) is at its minimum (eg silence in a spectrogram)
    :param norm_x: return bin centers in SD units of the projection (TSI is scale-free)
    :return: dict with x (n_out, pc, bins), y (n_out, pc, bins) [or lists], tsi (n_out, pc) [or list],
        sign (n_out, pc) (+1/-1 applied), sd (n_out, pc) projection SD, out_channels
    """
    dpcs = np.asarray(dpcs)
    if out_channels is None:
        out_channels = np.arange(dpcs.shape[0])
    out_channels = list(out_channels)
    resps = resp if isinstance(resp, (list, tuple)) else [resp]
    Y = dpc_project(dpcs[out_channels][:, :pc_count], X)                     # (n_out, pc, T*stride)
    if stride > 1:
        Y = Y[:, :, ::stride]
        X = X[::stride]
    keep = np.ones(Y.shape[-1], dtype=bool)
    if exclude_silence:
        sm = X.sum(axis=1)
        keep = sm > sm.min()
    n, pcc = len(out_channels), Y.shape[1]
    sign, sd = np.ones((n, pcc)), np.zeros((n, pcc))
    xs = [np.zeros((n, pcc, bins)) for _ in resps]
    ys = [np.zeros((n, pcc, bins)) for _ in resps]
    ts = [np.zeros((n, pcc)) for _ in resps]
    for j, oc in enumerate(out_channels):
        for i in range(pcc):
            if flip_sign == 'resp':
                r0 = np.asarray(resps[0])[:len(keep)][keep, oc]
                ok = np.isfinite(r0)
                if np.corrcoef(Y[j, i, keep][ok], r0[ok])[0, 1] < 0:
                    sign[j, i] = -1
            elif flip_sign and dpcs[oc, i][:, -flip_lags:].mean() < 0:
                sign[j, i] = -1
            xx = Y[j, i, keep] * sign[j, i]
            sd[j, i] = xx.std()
            for k, r in enumerate(resps):
                x_, y_, ts[k][j, i] = nl_marginal(xx, np.asarray(r)[:len(keep)][keep, oc], smoothwin=smoothwin,
                                                  ex_pct=ex_pct, bins=bins)
                xs[k][j, i] = x_ / sd[j, i] if (norm_x and sd[j, i] > 0) else x_
                ys[k][j, i] = y_
    one = not isinstance(resp, (list, tuple))
    return dict(x=xs[0] if one else xs, y=ys[0] if one else ys, tsi=ts[0] if one else ts, sign=sign, sd=sd,
                out_channels=out_channels)
# [AGENT EDIT END]
