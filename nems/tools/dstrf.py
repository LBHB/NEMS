"""
Functions for computing and analyzing dSTRFs from NEMS model fits
"""

import numpy as np
import logging
import warnings

log = logging.getLogger(__name__)

def compute_dpcs(dstrf, pc_count=3, norm_mag=False, snr_threshold=5, first_lin=False,
                 as_dict=False, flip_sign=True, method='pca'):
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
    :return: depends on input format:
        as_dict==True: dict with keys pcs, pc_mag, projection
        as_dict==False: tuple: (pcs, pc_mag)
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
            #print(projection.shape, transformed_pca.shape)
            projection[c, :, :] = transformed_pca

            if flip_sign:
                # if pc is net negative, flip sign so that mean is positive
                for oi in range(pc_count):
                    if pcs[c, oi].sum()<0:
                        #log.info(f"Flipping sign of c={c}, pc={oi}, projection oi=dim2, shape={transformed_pca.shape}")
                        pcs[c, oi] = -pcs[c,oi]
                        projection[c, :, oi] = -projection[c, :, oi]
        return_dict[input_name] = {'pcs': pcs, 'pc_mag': pc_mag, 'projection': projection, 'mean': dmean}

    if as_dict:
        return return_dict
    else:
        return return_dict['input']['pcs'], return_dict['input']['pc_mag']


def dpc_project(dpcs, X):
    pass
