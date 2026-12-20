"""extra_filters_test.py - do extra broad filters cut wrong velocities and false positives?
Run from the repo root, after run_bullet.py:   python3 -m Phase2_full_model.extra_filters_test      (a few minutes)

Starts from the chosen narrow filter set (outputs/chosen_filter_set.csv) and compares, at the same total exposure:
  narrow only          the chosen set as it is
  + 2 break filters    two broad filters either side of the 4000 A break, at the cluster redshift
                       (rest 385-395 nm and 400-410 nm: the D_n(4000) bands of Balogh et al. 1999)
  + 3 thirds           three broad filters that split the narrow set's own span in three
  + 3 on/off           one broad filter over the narrow set's span, and one FLANK_NM-wide filter on each side of it
  + 2 flanks           only the two side filters of the on/off case
The extra filters go into the same template fit as the narrow ones (more data points for the same model).
Every case uses the ambiguity threshold that run_bullet.py gave the chosen set, so the cases differ only in their filters.

Two kinds of error are counted:
  members      the 48 real Bullet galaxies: correct, and wrong (velocity reported but off by more than sigma_v / 3)
  interlopers  galaxies that are NOT in the cluster (SDSS spectra at other redshifts, Bullet-like brightness):
               any velocity reported for one of these is a false positive. run_bullet.py has no such objects.
GOF_VETO = True adds a goodness-of-fit veto (reject a fit whose chi-squared is too large for the model to be right).
FLANK_NM, GOF_P, BROAD_SHORT_H and the interloper redshift range are not set by a requirement or a published source."""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from sim_package import config, spectra
from sim_package.filters import LINE_REST_NM, C_KMS, GRID_STEP_NM, transmission
from sim_package.flux import e_rate_local, sky_e_rate
from sim_package.noise import SNR_filters
from sim_package.fit import z_grid, template_counts, fit_counts
from sim_package.cost import score
from sim_package.spectra import (load_bullet, load_sdss, with_redshifts, build_templates, brightness, select, scaled_to,
                                 gaussian_redshifts, is_emitter, mix_population)
from sim_package.pipeline import DETECT_SIGMA, VERR_FRAC
from Phase2_full_model.run_bullet import T_TOTAL_H, TRAIN_SEED, TRAIN_ON, N_DRAWS_FINAL, FINAL_SEED, EMITTER_FRACTION

OUT_DIR = os.path.join(config.REPO, "outputs")
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
BREAK_BANDS_REST_NM = ((385.0, 395.0), (400.0, 410.0))    # D_n(4000) bands, Balogh et al. 1999
FLANK_NM = 10.0                            # width of each flank filter in the on/off case (not set by a requirement or a source)
GOF_VETO = False                           # True: also reject fits whose chi-squared is too large (see GOF_P)
GOF_P = 0.99                               # the veto rejects fits above this percentile of chi-squared for a correct model (not set by a requirement or a source)
BROAD_SHORT_H = 1.0                        # in the "short" time split, each broad filter gets this long; the narrow ones share the rest
N_INTERLOPERS = 300
Z_INTERLOPER = (0.02, 0.35)                # interloper redshifts, uniform, excluding the cluster +- 4 sigma (limits set by SDSS coverage)
N_DRAWS_INTERLOPER = 20
# ===================== END OF USER INPUTS =====================
spectra.TEMPLATE_PAD_NM = 30.0             # this script only: templates must cover the broad filters at every trial redshift


def prepare(narrow_edges, bands, templates, zbar, sigma_z):
    """Like pipeline.prepare, for the narrow set plus any separate broad filters (bands = list of (lo, hi) in nm)."""
    lo = min([narrow_edges[0]] + [b[0] for b in bands]); hi = max([narrow_edges[-1]] + [b[1] for b in bands])
    pad = 1.5 * max([np.diff(narrow_edges).max()] + [b[1] - b[0] for b in bands])
    lam = np.arange(lo - pad, hi + pad, GRID_STEP_NM)
    T = np.vstack([transmission(narrow_edges, lam)] + [transmission(np.array(b), lam) for b in bands])
    zg = z_grid(zbar, sigma_z)
    return dict(lam=lam, T=T, zg=zg, zbar=zbar, sigma_z=sigma_z, n_narrow=len(narrow_edges) - 1,
                models=[template_counts(t, lam, T, zg) for t in templates])


def filter_times(prep, split):
    """Seconds per filter. "equal": every filter gets the same. "short": broad filters get BROAD_SHORT_H each."""
    n, n_narrow = len(prep["T"]), prep["n_narrow"]
    if split == "equal" or n == n_narrow:
        return np.full(n, T_TOTAL_H * 3600.0 / n)
    t = np.full(n, BROAD_SHORT_H * 3600.0)
    t[:n_narrow] = (T_TOTAL_H - BROAD_SHORT_H * (n - n_narrow)) * 3600.0 / n_narrow
    return t


def run(cluster, prep, half, times_s, n_draws, seed, gof=False):
    """Like pipeline.run_pass with per-filter times. With gof=True a fit must also pass the goodness-of-fit veto."""
    lam, T, zg = prep["lam"], prep["T"], prep["zg"]
    e_sky = sky_e_rate(lam, T)
    tol_kms = VERR_FRAC * C_KMS * prep["sigma_z"] / (1 + prep["zbar"]); tol_z = VERR_FRAC * prep["sigma_z"]
    chi2_max = chi2_dist.ppf(GOF_P, len(T) - 3)                       # 3 fitted numbers: brightness, depth, redshift
    rel_time = times_s / times_s.mean()
    rng = np.random.default_rng(seed)
    shape = (n_draws, cluster.n)
    z_fit = np.empty(shape); ok = np.empty(shape, bool); dchi2 = np.empty(shape)
    for i in range(cluster.n):
        wave, flux = cluster.rest[i]
        e_rate = e_rate_local(lam, np.interp(lam, wave * (1 + cluster.z[i]), flux), T)
        _, signal, noise = SNR_filters(e_rate, e_sky, times_s)
        counts = signal + noise * rng.standard_normal((n_draws, len(T)))
        cont, feat = prep["models"][half[i]]
        cont, feat = cont * rel_time, feat * rel_time                 # the model is in counts per second: scale it to each filter's time
        r = fit_counts(counts, noise, cont, feat, zg, tol_z)
        v_err = C_KMS * r["z_err"] / (1 + prep["zbar"])
        good = (r["depth_snr"] >= DETECT_SIGMA) & ~r["edge"] & (v_err <= tol_kms)
        if gof:                                                      # chi-squared of the best fit, re-solved at the best redshift
            j = np.searchsorted(zg, r["z"] - 1e-9).clip(0, len(zg) - 1)
            w = 1.0 / noise**2
            for k in range(n_draws):
                A = np.stack([cont[j[k]], -feat[j[k]]], axis=1)
                coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], counts[k] * np.sqrt(w), rcond=None)[0]
                good[k] &= (((counts[k] - A @ coef) ** 2) * w).sum() <= chi2_max
        z_fit[:, i], ok[:, i], dchi2[:, i] = r["z"], good, r["dchi2_alt"]
    dv = C_KMS * (z_fit - cluster.z) / (1 + cluster.z)
    return dict(dv=dv, passes_checks=ok, dchi2_alt=dchi2, tol_kms=tol_kms)


# Compare the chosen narrow set alone with the same set plus each layout of extra broad filters, on the Bullet members and on non-members.
def main():
    chosen = pd.read_csv(os.path.join(OUT_DIR, "chosen_filter_set.csv"))
    line = chosen["line"].iloc[0]
    edges = np.append(chosen["lower_edge_nm"].to_numpy(float), chosen["upper_edge_nm"].iloc[-1])
    with open(os.path.join(OUT_DIR, f"bullet_run_trained_on_{TRAIN_ON}.json")) as f:
        saved = [r for r in json.load(f)["results"] if r["line"] == line and r["real"] is not None
                 and len(r["edges_nm"]) == len(edges) and np.allclose(r["edges_nm"], edges, atol=0.01)]
    if not saved:
        raise RuntimeError("chosen_filter_set.csv does not match the saved run: rerun run_bullet.py")
    threshold = saved[0]["real"]["ambiguity_dchi2"]
    cluster = load_bullet()
    zbar, sigma_z = cluster.zbar, cluster.sigma_z
    span = edges[-1] - edges[0]
    flanks = [(edges[0] - FLANK_NM, edges[0]), (edges[-1], edges[-1] + FLANK_NM)]
    cases = {
        "narrow only": [],
        "+ 2 break filters": [(lo * (1 + zbar), hi * (1 + zbar)) for lo, hi in BREAK_BANDS_REST_NM],
        "+ 3 thirds": [(edges[0] + k * span / 3, edges[0] + (k + 1) * span / 3) for k in range(3)],
        "+ 3 on/off": [flanks[0], (edges[0], edges[-1]), flanks[1]],
        "+ 2 flanks": flanks,
    }
    print(f"{line}, {len(edges) - 1} narrow filters {edges[0]:.2f}-{edges[-1]:.2f} nm; {T_TOTAL_H:.0f} h total in every case; "
          f"ambiguity threshold {threshold:.2f} (from run_bullet.py){'; goodness-of-fit veto ON' if GOF_VETO else ''}")
    for name, bands in cases.items():
        if bands:
            print(f"  {name:18s}: " + ", ".join(f"{lo:.1f}-{hi:.1f} nm" for lo, hi in bands))

    # the same fitting templates as run_bullet.py
    rng = np.random.default_rng(TRAIN_SEED)
    fraction = float(is_emitter(cluster).mean()) if EMITTER_FRACTION is None else float(EMITTER_FRACTION)
    full_library = load_sdss()
    templates = build_templates(mix_population(full_library, fraction, rng), line)[0]
    test_half = np.arange(cluster.n) % 2
    target_brightness = brightness(cluster)

    # interlopers: galaxies of every type from the full SDSS file, Bullet-like brightness, at redshifts outside the cluster
    rng_i = np.random.default_rng(FINAL_SEED + 1)
    z_i = rng_i.uniform(*Z_INTERLOPER, size=4 * N_INTERLOPERS)
    z_i = z_i[np.abs(z_i - zbar) > 4 * sigma_z][:N_INTERLOPERS]
    index = rng_i.choice(full_library.n, size=len(z_i), replace=full_library.n < len(z_i))
    interlopers = with_redshifts(scaled_to(select(full_library, index), rng_i.choice(target_brightness, size=len(z_i))), z_i)
    inter_half = np.arange(len(z_i)) % 2
    print(f"interlopers: {len(z_i)} SDSS galaxies ({int(is_emitter(select(full_library, index)).sum())} emitters) at z {Z_INTERLOPER[0]}-{Z_INTERLOPER[1]}, "
          f"outside the cluster +- 4 sigma\n")

    rows = []
    for split in ("equal", "short"):
        for name, bands in cases.items():
            if split == "short" and not bands:
                continue
            prep = prepare(edges, bands, templates, zbar, sigma_z)
            times = filter_times(prep, split)
            real = run(cluster, prep, test_half, times, N_DRAWS_FINAL, seed=FINAL_SEED, gof=GOF_VETO)
            s = score(real["dv"], real["passes_checks"] & (real["dchi2_alt"] >= threshold), real["tol_kms"])
            fake = run(interlopers, prep, inter_half, times, N_DRAWS_INTERLOPER, seed=FINAL_SEED + 2, gof=GOF_VETO)
            false_pos = 100.0 * (fake["passes_checks"] & (fake["dchi2_alt"] >= threshold)).mean()
            rows.append(dict(time_split=split, case=name, n_filters=len(prep["T"]), narrow_h_each=times[0] / 3600.0,
                             broad_h_each=times[-1] / 3600.0 if bands else np.nan, correct=s["n_hit"], wrong=s["n_wrong"],
                             wrong_pct=100.0 * s["n_wrong"] / max(s["n_measured"], 1e-9), interlopers_reported_pct=false_pos))

    table = pd.DataFrame(rows)
    print(f"Members: the {cluster.n} real Bullet galaxies ({N_DRAWS_FINAL} noise draws). Interlopers: % of non-members given a velocity.")
    for split, title in (("equal", "Every filter gets the same time"), ("short", f"Broad filters get {BROAD_SHORT_H:.0f} h each; narrow filters share the rest")):
        print(f"\n{title}:")
        print(f"  {'case':18s} {'filters':>7s} {'h per narrow':>12s} | {'members correct':>15s} {'members wrong':>13s} | {'interlopers given a velocity':>28s}")
        for _, r in table[table.time_split == split].iterrows():
            print(f"  {r.case:18s} {r.n_filters:7d} {r.narrow_h_each:12.1f} | {r.correct:15.1f} {r.wrong_pct:12.1f}% | {r.interlopers_reported_pct:27.1f}%")
    path = os.path.join(OUT_DIR, "extra_filters_test.csv")
    table.to_csv(path, index=False)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
