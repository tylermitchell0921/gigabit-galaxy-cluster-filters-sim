"""pipeline.py - one "pass": observe every galaxy through one filter set, add noise, fit the redshifts, score.
"""
import numpy as np
from sim_package import config
from sim_package.filters import C_KMS, local_grid, transmission
from sim_package.flux import e_rate_local, sky_e_rate
from sim_package.noise import SNR_filters
from sim_package.fit import z_grid, template_counts, fit_counts
from sim_package.cost import score

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
DETECT_SIGMA = 3.0            # Req 3.2: feature detected at 3 sigma or better
VERR_FRAC = 1.0 / 3.0         # accuracy goal (team, Dec 16): a velocity counts as correct within sigma_v / 3 (406 km/s for the Bullet).
                              # An error of sigma_v/3 inflates the measured velocity spread by about 5% (added in quadrature).
MAX_WRONG_FRACTION = 0.10     # reliability (team, Dec 16): at most 10% of measured galaxies may have a wrong velocity
AMBIGUITY_GRID = np.arange(0.0, 12.01, 0.25)   # candidate ambiguity thresholds tried by calibrate_ambiguity

# Noise cases. Each is a set of keyword arguments for noise.SNR_filters; anything missing uses the config value.
# Only one case for now: one readout for each filter's whole exposure (same as Gia-E), all values from config.py.
# Barth's 6-min frames (Nov 17) would add read noise once per frame; not modelled yet.
NOISE_CASES = {
    "as_coded": {},
}
# ===================== END OF USER INPUTS =====================


def prepare(edges_nm, templates, zbar, sigma_z, shape=None):
    """Everything about a filter set that does not depend on the galaxies or the noise. Do this once per filter set."""
    lam = local_grid(edges_nm)
    T = transmission(edges_nm, lam) if shape is None else transmission(edges_nm, lam, shape=shape)
    zg = z_grid(zbar, sigma_z)
    models = [template_counts(t, lam, T, zg) for t in templates]              # one (continuum, feature) pair per template
    return dict(edges_nm=np.asarray(edges_nm, float), lam=lam, T=T, zg=zg, models=models, zbar=zbar, sigma_z=sigma_z)


def observe(cluster, prep, t_filter_s, noise_case):
    """Expected electrons and 1-sigma noise for every galaxy in every filter. Returns (signal, noise), each (n_gal, n_filters)."""
    settings = dict(NOISE_CASES[noise_case])
    sky_mag = settings.pop("sky_mag", config.SKY_MAG)
    lam, T = prep["lam"], prep["T"]
    e_sky = sky_e_rate(lam, T, sky_mag)
    signal = np.empty((cluster.n, len(T)))
    noise = np.empty((cluster.n, len(T)))
    for i in range(cluster.n):
        wave_rest, flux = cluster.rest[i]
        e_rate = e_rate_local(lam, np.interp(lam, wave_rest * (1 + cluster.z[i]), flux), T)
        _, signal[i], noise[i] = SNR_filters(e_rate, e_sky, t_filter_s, **settings)
    return signal, noise


def run_pass(cluster, prep, half, t_total_h, noise_case, n_draws=20, seed=0, add_noise=True, ambiguity_dchi2=0.0):
    """One pass of every galaxy through one filter set.

    cluster     : the galaxies and their TRUE redshifts (real or simulated)
    prep        : from prepare(); holds the filter set and the cluster mean / spread the filters were designed for
    half        : which template each galaxy is fitted with (from build_templates)
    t_total_h   : total exposure time, shared equally by the filters [hours]
    add_noise   : False = one noise-free draw (the first pass: tests the geometry only)
    ambiguity_dchi2 : a fit is rejected if a different redshift (more than the accuracy goal away) fits nearly as well,
                  i.e. its chi-squared is worse by less than this. Not chosen by hand: calibrate_ambiguity sets it from
                  the reliability requirement. 0 = no ambiguity check.
    Returns a dict: dv [km/s] and measured, both (n_draws, n_galaxies), plus the score.
    """
    n_filters = len(prep["T"])
    signal, noise = observe(cluster, prep, t_total_h * 3600.0 / n_filters, noise_case)
    sigma_v = C_KMS * prep["sigma_z"] / (1 + prep["zbar"])
    tol_kms = VERR_FRAC * sigma_v
    tol_z = VERR_FRAC * prep["sigma_z"]
    n_draws = n_draws if add_noise else 1
    rng = np.random.default_rng(seed)

    z_fit = np.empty((n_draws, cluster.n)); z_err = np.empty_like(z_fit)
    depth_snr = np.empty_like(z_fit); dchi2_alt = np.empty_like(z_fit); edge = np.empty(z_fit.shape, bool)
    for i in range(cluster.n):
        counts = signal[i] + (noise[i] * rng.standard_normal((n_draws, n_filters)) if add_noise else 0.0)
        cont_counts, feat_counts = prep["models"][half[i]]
        r = fit_counts(counts, noise[i], cont_counts, feat_counts, prep["zg"], tol_z)
        z_fit[:, i], z_err[:, i], depth_snr[:, i], dchi2_alt[:, i], edge[:, i] = r["z"], r["z_err"], r["depth_snr"], r["dchi2_alt"], r["edge"]

    dv = C_KMS * (z_fit - cluster.z) / (1 + cluster.z)
    v_err = C_KMS * z_err / (1 + prep["zbar"])
    if add_noise:
        # detected (Req 3.2), inside the +-3 sigma range a member can have, and precise enough (accuracy goal)
        passes_checks = (depth_snr >= DETECT_SIGMA) & ~edge & (v_err <= tol_kms)
        measured = passes_checks & (dchi2_alt >= ambiguity_dchi2)
    else:
        passes_checks = measured = ~edge
    return dict(dv=dv, measured=measured, passes_checks=passes_checks, dchi2_alt=dchi2_alt, tol_kms=tol_kms, v_err=v_err,
                depth_snr=depth_snr, z_fit=z_fit, signal=signal, noise=noise, score=score(dv, measured, tol_kms))


def rescore(result, ambiguity_dchi2):
    """Score of a finished pass at a different ambiguity threshold (no need to rerun the pass)."""
    return score(result["dv"], result["passes_checks"] & (result["dchi2_alt"] >= ambiguity_dchi2), result["tol_kms"])


def wrong_fraction(results, ambiguity_dchi2):
    """Share of measured galaxies with a wrong velocity, pooled over a list of passes."""
    n_measured = n_wrong = 0
    for r in results:
        measured = r["passes_checks"] & (r["dchi2_alt"] >= ambiguity_dchi2)
        n_measured += measured.sum()
        n_wrong += (measured & (np.abs(r["dv"]) > r["tol_kms"])).sum()
    return n_wrong / n_measured if n_measured else 0.0


def calibrate_ambiguity(results, max_wrong=MAX_WRONG_FRACTION):
    """The loosest ambiguity threshold that keeps wrong velocities at or below max_wrong of the measured galaxies.
    Use passes of the TRAINING clusters, never the test cluster. If none qualifies, returns the strictest one tried."""
    for threshold in AMBIGUITY_GRID:
        if wrong_fraction(results, threshold) <= max_wrong:
            return float(threshold)
    return float(AMBIGUITY_GRID[-1])