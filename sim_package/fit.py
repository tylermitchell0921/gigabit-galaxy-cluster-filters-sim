"""fit.py - recover a galaxy's redshift from its filter counts.
Method: try every redshift on a grid. At each one, the expected counts are
    model = a * continuum_counts(z) - d * feature_counts(z)
with a = brightness and d = feature depth. a and d are solved exactly (weighted least squares); the redshift with the
lowest chi-squared wins. Extends the idea of Kate's fit_z_template (second_pass) to noisy data and a generic template.
"""
import numpy as np
from sim_package.filters import C_KMS
from sim_package.flux import e_rate_local

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
Z_GRID_NSIGMA = 3.0           # prior: a cluster member lies within +-3 sigma of the cluster mean
Z_GRID_STEP = 2e-5            # redshift step, about 5 km/s at z = 0.3
# ===================== END OF USER INPUTS =====================


def z_grid(zbar, sigma_z):
    """Trial redshifts: zbar +- Z_GRID_NSIGMA * sigma_z."""
    half = Z_GRID_NSIGMA * sigma_z
    return np.arange(zbar - half, zbar + half + Z_GRID_STEP, Z_GRID_STEP)


def template_counts(template, lam_nm, filters, zg):
    """Counts per second of the template's continuum and feature through every filter, at every trial redshift.
    Returns (continuum_counts, feature_counts), each of shape (n_z, n_filters)."""
    cont = np.array([np.interp(lam_nm, template["wave"] * (1 + z), template["continuum"]) for z in zg])
    feat = np.array([np.interp(lam_nm, template["wave"] * (1 + z), template["feature"]) for z in zg])
    return e_rate_local(lam_nm, cont, filters), e_rate_local(lam_nm, feat, filters)


def fit_counts(counts, sigma, cont_counts, feat_counts, zg, tol_z):
    """Fit the redshift for many noise draws of one galaxy.

    counts      : measured electrons, shape (n_draws, n_filters)
    sigma       : 1-sigma noise of each filter, shape (n_filters,)
    cont_counts, feat_counts : from template_counts, shape (n_z, n_filters)
    zg          : the trial redshifts
    tol_z       : redshift difference that counts as "a different answer" (for the ambiguity test)
    Returns a dict of arrays of length n_draws:
      z          best-fit redshift
      z_err      1-sigma redshift error (half-width of the region where chi2 is within 1 of the minimum)
      depth_snr  feature depth divided by its uncertainty (the detection significance)
      dchi2_alt  how much worse the best fit more than tol_z away is (small = ambiguous)
      edge       True if the best fit sits on the end of the grid (line not found)
    """
    counts = np.atleast_2d(counts)
    w = 1.0 / sigma**2
    # Weighted least squares for the two unknowns (a, d) at every trial redshift, written out for speed: the 2x2 normal matrix
    # N = [[n11, n12], [n12, n22]] is inverted by its formula and the sums over filters are matrix products. (FAST_FIT)
    c, f = cont_counts, -feat_counts                                  # the two model columns, each (n_z, n_filters)
    cw, fw = c * w, f * w
    n11, n12, n22 = (cw * c).sum(axis=1), (cw * f).sum(axis=1), (fw * f).sum(axis=1)
    det = n11 * n22 - n12**2
    ok = det > 1e-12 * n11 * n22                                      # False where the two columns are (nearly) the same shape
    safe = np.where(ok, det, 1.0)
    i11, i12, i22 = n22 / safe, -n12 / safe, n11 / safe               # the inverse of N
    if not ok.all():                                                  # there, use the pseudo-inverse as before
        P = np.linalg.pinv(np.stack([np.stack([n11, n12], axis=-1), np.stack([n12, n22], axis=-1)], axis=-2)[~ok])
        i11[~ok], i12[~ok], i22[~ok] = P[:, 0, 0], P[:, 0, 1], P[:, 1, 1]
    b0, b1 = counts @ cw.T, counts @ fw.T                             # (n_draws, n_z)
    a, d = i11 * b0 + i12 * b1, i12 * b0 + i22 * b1                   # best (a, d) for each draw at each z
    chi2 = (counts**2 * w).sum(axis=1)[:, None] - (b0 * a + b1 * d)

    n_draws = len(counts)
    best = chi2.argmin(axis=1)
    draws = np.arange(n_draws)
    depth_snr = d[draws, best] / np.sqrt(np.maximum(i22[best], 1e-300))

    z_err = np.empty(n_draws)
    dchi2_alt = np.empty(n_draws)
    for k in draws:
        c, j = chi2[k], best[k]
        lo = hi = j
        while lo > 0 and c[lo - 1] < c[j] + 1.0: lo -= 1              # walk out to where chi2 has risen by 1
        while hi < len(zg) - 1 and c[hi + 1] < c[j] + 1.0: hi += 1
        z_err[k] = max(Z_GRID_STEP, (zg[hi] - zg[lo]) / 2)
        far = np.abs(zg - zg[j]) > tol_z
        dchi2_alt[k] = c[far].min() - c[j] if far.any() else np.inf
    edge = (best <= 1) | (best >= len(zg) - 2)
    return dict(z=zg[best], z_err=z_err, depth_snr=depth_snr, dchi2_alt=dchi2_alt, edge=edge)