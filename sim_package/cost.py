"""cost.py - grade one filter set from the results of a pass. Lower is better.
Same form as Kate's objective() in second_pass: rms + 1000 * miss [km/s], with wrong velocities also counted as misses.
"""
import numpy as np

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
MISS_PENALTY_KMS = 1000.0     # Kate's objective(): each lost galaxy costs 1000 / N km/s
# ===================== END OF USER INPUTS =====================


def score(dv, measured, tol_kms):
    """dv       : fitted minus true velocity [km/s], shape (n_draws, n_galaxies)
    measured : True where the fit passed the acceptance rules, same shape
    tol_kms  : largest velocity error that still counts as correct (Barth: sigma_v / 3)

    hit   = measured and |dv| <= tol_kms
    wrong = measured but |dv| > tol_kms
    cost  = rms(dv of the hits) + 1000 * (galaxies that are not hits) / N, averaged over the noise draws
    """
    dv = np.atleast_2d(dv)
    measured = np.atleast_2d(measured)
    n_gal = dv.shape[1]
    hit = measured & (np.abs(dv) <= tol_kms)
    wrong = measured & ~hit
    rms = np.array([np.sqrt(np.mean(dv[k][hit[k]]**2)) if hit[k].any() else tol_kms for k in range(len(dv))])
    not_hit = (n_gal - hit.sum(axis=1)) / n_gal
    cost = rms + MISS_PENALTY_KMS * not_hit
    return dict(cost=float(cost.mean()), n_hit=float(hit.sum(axis=1).mean()), n_wrong=float(wrong.sum(axis=1).mean()),
                n_measured=float(measured.sum(axis=1).mean()), rms_kms=float(rms.mean()), p_hit=hit.mean(axis=0))