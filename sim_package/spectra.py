"""spectra.py - load the cluster member spectra and build the templates used by the fit.
Reads Kate's saved Bullet dataset directly (pandas + pyarrow; no ppxf needed).
"""
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sim_package import config
from sim_package.filters import LINE_REST_NM, C_KMS
from sim_package.lines import split_line, CONTINUUM_WINDOWS_NM

BULLET_DIR = os.path.join(config.REPO, "bullet_data", "bullet_dataset")
MUSE_TO_SI = 1e-13            # MUSE flux unit 1e-20 erg/s/cm^2/A  ->  W/m^2 per metre of wavelength
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
TRAINING_FILE = "sdss_training.npz"       # the training spectra in data/ that load_sdss() reads by default. Files in the same format:
                                          #   sdss_training.npz           SDSS field galaxies at the Bullet's redshift (data_scripts/export_sdss.py)
                                          #   desi_training.npz           DESI field galaxies at the Bullet's redshift (export_desi.py)
                                          #   desi_clusters_training.npz  DESI galaxies inside a random sample of rich clusters (export_desi_clusters.py)
# ===================== END OF USER INPUTS =====================
SDSS_PATH = os.path.join(config.REPO, "data", TRAINING_FILE)
SDSS_TO_SI = 1e-10            # SDSS flux unit 1e-17 erg/s/cm^2/A  ->  W/m^2 per metre of wavelength
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
BRIGHTNESS_WINDOW_NM = (480.0, 600.0)   # rest-frame window used to compare galaxy brightnesses (covered by MUSE and SDSS)
EMITTER_EW_NM = 0.3           # a galaxy is an "emitter" if Halpha (+[N II]) is in emission by more than 3 A equivalent width.
                              # 3 A is the usual line between retired and line-emitting galaxies (Cid Fernandes et al. 2011, from memory: check before citing)
TEMPLATE_PAD_NM = 25.0        # templates cover the line +- this much, rest frame
TEMPLATE_STEP_NM = 0.02       # template sampling, rest frame
TEMPLATE_MIN_REST_NM = 361.0  # templates do not reach bluer than this: 1 nm inside the blue end of the SDSS training grid (export_sdss.py REST_GRID_NM, 360 nm).
                              # Only OII is affected (its template covers 361 nm upward instead of line - 25 nm).
# ===================== END OF USER INPUTS =====================


@dataclass
class Cluster:
    """Member galaxies of one cluster. rest[i] = (rest-frame wavelength [nm], f_lambda [W/m^2/m]) of galaxy i."""
    ids: list
    z: np.ndarray
    rest: list
    name: str = ""

    # Number of galaxies.
    @property
    def n(self): return len(self.ids)

    # Mean redshift of the galaxies.
    @property
    def zbar(self): return float(np.mean(self.z))

    # Spread (standard deviation) of the galaxies' redshifts.
    @property
    def sigma_z(self): return float(np.std(self.z, ddof=1))

    # The same spread as a velocity.
    @property
    def sigma_v(self): return C_KMS * self.sigma_z / (1.0 + self.zbar)       # km/s, cluster rest frame


def load_bullet(path=BULLET_DIR, z_col="z_fit"):
    """Kate's Bullet MUSE dataset -> Cluster. Keeps the fit_ok galaxies; uses the fitted model spectrum (flux_model)."""
    objects = pd.read_parquet(os.path.join(path, "objects.parquet"))
    spectra = pd.read_parquet(os.path.join(path, "spectra.parquet"))
    objects = objects[objects["fit_ok"]].reset_index(drop=True)
    rest = []
    for label, z in zip(objects["id_label"], objects[z_col]):
        s = spectra[spectra["id_label"] == label]
        wave_nm = s["wavelength_obs_vac"].to_numpy(float) / 10.0             # Angstrom -> nm
        flux = s["flux_model"].to_numpy(float)
        good = np.isfinite(flux)                                             # the model has gaps where MUSE data are masked
        rest.append((wave_nm[good] / (1.0 + z), flux[good] * MUSE_TO_SI))
    return Cluster(list(objects["id_label"]), objects[z_col].to_numpy(float), rest, "Bullet (MUSE)")


def with_redshifts(cluster, z_new, name=""):
    """The same galaxies (same spectra, same brightness) placed at other redshifts."""
    return Cluster(cluster.ids, np.asarray(z_new, float), cluster.rest, name)


def load_sdss(path=SDSS_PATH):
    """SDSS training spectra (from data_scripts/export_sdss.py) -> Cluster. Field galaxies of every type; use mix_population()
    to match a cluster's fraction of emitters.
    z is each galaxy's own SDSS redshift; place them at cluster redshifts with with_redshifts()."""
    data = np.load(path)
    grid = data["rest_nm"].astype(float)
    rest = []
    for flux in data["flux"]:
        good = np.isfinite(flux)
        rest.append((grid[good], flux[good].astype(float) * SDSS_TO_SI))
    return Cluster([str(i) for i in data["ids"]], data["z"].astype(float), rest, "SDSS field galaxies")


def brightness(cluster):
    """Mean f_lambda of each galaxy in BRIGHTNESS_WINDOW_NM (rest frame). A stand-in for a catalogue magnitude."""
    lo, hi = BRIGHTNESS_WINDOW_NM
    return np.array([np.mean(flux[(wave > lo) & (wave < hi)]) for wave, flux in cluster.rest])


def select(cluster, index, name=""):
    """A sub-sample of a cluster (index = list of galaxy positions; repeats allowed)."""
    index = np.asarray(index)
    return Cluster([cluster.ids[i] for i in index], cluster.z[index], [cluster.rest[i] for i in index], name or cluster.name)


def scaled_to(cluster, target_brightness):
    """The same spectra, each rescaled so its brightness() equals the matching target value."""
    factor = np.asarray(target_brightness, float) / brightness(cluster)
    return Cluster(cluster.ids, cluster.z, [(wave, flux * f) for (wave, flux), f in zip(cluster.rest, factor)], cluster.name)


def gaussian_redshifts(n, zbar, sigma_z, rng):
    """n redshifts that follow N(zbar, sigma_z) exactly: evenly spaced Gaussian quantiles (Michael's
    distribute_spectra_gaussian_z in second_pass_while.py), handed out in random order."""
    from scipy.special import ndtri
    scores = ndtri((np.arange(n) + 0.5) / n)
    scores = (scores - scores.mean()) / scores.std(ddof=1)
    return zbar + sigma_z * rng.permutation(scores)


def feature_ew(cluster, line):
    """Equivalent width of the feature in each galaxy [nm, rest frame; > 0 = absorption]. NaN if the line is not covered."""
    (b0, _), (_, r1) = CONTINUUM_WINDOWS_NM[line]
    ew = np.full(cluster.n, np.nan)
    for i, (wave, flux) in enumerate(cluster.rest):
        if wave.min() > b0 or wave.max() < r1:
            continue
        near = (wave > b0 - 1) & (wave < r1 + 1)
        continuum, feature = split_line(wave[near], flux[near], line)
        ew[i] = np.sum(feature / continuum * np.gradient(wave[near]))
    return ew


def is_emitter(cluster):
    """True for each galaxy whose Halpha region is in emission by more than EMITTER_EW_NM. Measured from the spectrum itself,
    so SDSS, MUSE or any other spectra are classified the same way. Galaxies without Halpha coverage count as non-emitters."""
    ew = feature_ew(cluster, "Halpha")
    return np.isfinite(ew) & (ew < -EMITTER_EW_NM)


def mix_population(library, emitter_fraction, rng):
    """The largest sub-sample of the library in which the fraction of emitters equals emitter_fraction (0 to 1), in random order.
    This is how a spectral library is matched to a particular cluster's galaxy population."""
    if not 0.0 <= emitter_fraction <= 1.0:
        raise ValueError("emitter_fraction must be between 0 and 1")
    emit = is_emitter(library)
    i_emit, i_pass = rng.permutation(np.flatnonzero(emit)), rng.permutation(np.flatnonzero(~emit))
    if emitter_fraction == 0.0:
        n_emit, n_pass = 0, len(i_pass)
    elif emitter_fraction == 1.0:
        n_emit, n_pass = len(i_emit), 0
    else:
        n_total = min(len(i_emit) / emitter_fraction, len(i_pass) / (1.0 - emitter_fraction))
        n_emit, n_pass = int(round(n_total * emitter_fraction)), int(round(n_total * (1.0 - emitter_fraction)))
    if n_emit + n_pass < 4:
        raise ValueError(f"library has too few galaxies for an emitter fraction of {emitter_fraction} "
                         f"({len(i_emit)} emitters, {len(i_pass)} non-emitters)")
    index = rng.permutation(np.concatenate([i_emit[:n_emit], i_pass[:n_pass]]))
    return select(library, index, f"{library.name}, {n_emit} emitters + {n_pass} non-emitters")


def build_templates(cluster, line):
    """Two generic templates for one line, so that no galaxy is fitted with a template that contains itself.

    Galaxy i belongs to half[i] (0 or 1). templates[h] is the median of the OTHER half's spectra, each scaled to
    median 1, already split into continuum and feature. Returns (templates, half).
    """
    grid = np.arange(max(LINE_REST_NM[line] - TEMPLATE_PAD_NM, TEMPLATE_MIN_REST_NM), LINE_REST_NM[line] + TEMPLATE_PAD_NM, TEMPLATE_STEP_NM)
    half = np.arange(cluster.n) % 2
    templates = []
    for h in (0, 1):
        stack = []
        for i in range(cluster.n):
            wave, flux = cluster.rest[i]
            if half[i] == h or wave.min() > grid[0] or wave.max() < grid[-1]:
                continue                                                     # own half, or spectrum does not cover the line
            y = np.interp(grid, wave, flux)
            stack.append(y / np.median(y))
        if not stack:
            raise ValueError(f"{cluster.name} has no spectrum covering {line} ({grid[0]:.0f} to {grid[-1]:.0f} nm rest): this line cannot be used with these spectra")
        median = np.median(stack, axis=0)
        continuum, feature = split_line(grid, median, line)
        templates.append(dict(wave=grid, continuum=continuum, feature=feature, n_used=len(stack)))
    return templates, half


if __name__ == "__main__":                                                   # run: python3 -m sim_package.spectra
    cl = load_bullet()
    print(f"{cl.name}: {cl.n} galaxies, mean z {cl.zbar:.4f}, sigma_z {cl.sigma_z:.5f}, sigma_v {cl.sigma_v:.0f} km/s")
    for line in LINE_REST_NM:
        templates, half = build_templates(cl, line)
        t = templates[0]
        depth = t["feature"].max() if abs(t["feature"].max()) > abs(t["feature"].min()) else t["feature"].min()
        print(f"  {line:7s} templates from {templates[0]['n_used']} and {templates[1]['n_used']} galaxies; "
              f"deepest point of the feature = {depth:+.2f} (template median = 1)")