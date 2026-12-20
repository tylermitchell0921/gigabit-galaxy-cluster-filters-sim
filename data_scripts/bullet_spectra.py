"""Noise-free model spectra of MUSE Bullet Cluster galaxies for GigaBIT validation.

This module downloads (and caches) the public MUSE Bullet Cluster catalog and 1D
spectra, fits each galaxy with pPXF (stellar population templates + emission
lines), and returns an easy-to-use dataset holding the data, the fitted
parameters, and a noise-free model that can be evaluated on any wavelength grid.

See ``docs/bullet_spectra_plan.md`` for the design and the reasoning behind it.

Conventions used everywhere in this module
------------------------------------------
* Wavelengths are in Angstrom, **observed frame, vacuum**, unless a name ends in
  ``_air`` (MUSE delivers air wavelengths; they are kept for provenance only).
  Rest wavelengths are vacuum.
* Flux densities are F_lambda in ``FLUX_UNIT`` = 1e-20 erg s-1 cm-2 A-1. The MUSE
  files carry no BUNIT; the unit is inferred from HST F814W photometry.
  Line fluxes are in ``LINE_FLUX_UNIT`` = 1e-20 erg s-1 cm-2.
* Velocities are in km/s. ``sigma`` always means a Gaussian standard deviation.
* ``z_catalog`` is the published redshift (never modified). ``z_fit`` is ours.

Typical use
-----------
>>> from bullet_spectra import build_dataset, TARGET_P_IDS
>>> ds = build_dataset(TARGET_P_IDS)                   # doctest: +SKIP
>>> ds.objects[["id_label", "z_catalog", "z_fit", "quality_flag"]]  # doctest: +SKIP
>>> spec = ds.spectrum("P52", grid=w_grid)             # doctest: +SKIP
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import curve_fit
from scipy.special import erf

from get_muse_bullet import (  # reuse the existing retrieval constants
    BASE_URL,
    CATALOG_URL,
    DEFAULT_VARIANT,
    SPECTRA_URL,
    TARGET_P_IDS,
    VARIANTS,
)

__all__ = [
    "BulletDataset", "FitConfig", "SERIOUS_FLAGS", "assemble_dataset", "FitResult", "ModelParams", "MuseSpectrum", "TemplateLibrary",
    "TARGET_P_IDS", "air_to_vacuum", "build_dataset", "evaluate_model", "fetch_catalog",
    "fetch_line_catalog", "fetch_spectrum", "fit_spectrum", "load_dataset", "mask_bad_pixels",
    "muse_lsf_fwhm", "normalize_id", "plot_fit", "refit_lines_local", "save_dataset",
    "select_by_redshift", "select_targets", "sky_line_strength", "vacuum_to_air",
]

__version__ = "0.2.0"

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
C_KMS: float = 299792.458
FLUX_UNIT = "1e-20 erg s-1 cm-2 Angstrom-1"
LINE_FLUX_UNIT = "1e-20 erg s-1 cm-2"
LINE_CATALOG_URL = BASE_URL + "BULLET_v1.0_lines.fits"
TEMPLATE_URL = "https://raw.githubusercontent.com/micappe/ppxf_data/main/spectra_{name}_9.0.npz"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "muse_bullet"

#: Rest-frame vacuum wavelengths [A] of the emission lines that can be fitted.
REST_WAVELENGTHS_VAC: dict[str, float] = {
    "OII_3726": 3727.092,
    "OII_3729": 3729.875,
    "Hbeta": 4862.683,
    "OIII_4959": 4960.295,
    "OIII_5007": 5008.240,
    "NII_6548": 6549.860,
    "Halpha": 6564.614,
    "NII_6583": 6585.270,
    "SII_6716": 6718.290,
    "SII_6731": 6732.670,
}

#: Emission lines fitted as one template with a fixed flux ratio: name -> (partner, flux ratio
#: partner/name). [NII] 6548:6583 = 1:3 (as requested); [OIII] 4959:5007 = 1:2.98 (atomic physics).
_DOUBLETS: dict[str, tuple[str, float]] = {
    "NII_6583": ("NII_6548", 1.0 / 3.0),
    "OIII_5007": ("OIII_4959", 1.0 / 2.98),
}

#: Absorption features: (centre, band, blue pseudo-continuum, red pseudo-continuum), rest vacuum [A].
#: Windows are Lick-style (Worthey+1994 / Trager+1998 for Hbeta, Mgb, NaD, G4300), converted to
#: vacuum, and simple custom windows for Ca H, Ca K and Halpha. They are used to measure rest-frame
#: equivalent widths on the stellar model, so exact definitions only matter for comparisons.
ABSORPTION_FEATURES_VAC: dict[str, tuple[float, tuple[float, float], tuple[float, float],
                                         tuple[float, float]]] = {
    "CaK": (3934.78, (3926.0, 3944.0), (3906.0, 3922.0), (3946.5, 3958.0)),
    "CaH": (3969.59, (3961.0, 3979.0), (3946.5, 3958.0), (3982.0, 3998.0)),
    "Gband": (4305.6, (4282.6, 4317.6), (4267.6, 4283.8), (4320.1, 4336.3)),
    "Hbeta": (4862.68, (4849.2, 4878.0), (4829.2, 4849.2), (4878.0, 4893.0)),
    "Mgb": (5176.0, (5161.6, 5194.1), (5144.1, 5162.8), (5192.8, 5207.8)),
    "NaD": (5894.6, (5878.5, 5911.0), (5862.3, 5877.3), (5923.8, 5949.8)),
    "Halpha": (6564.61, (6554.0, 6575.0), (6510.0, 6540.0), (6600.0, 6630.0)),
}

#: Our line names -> (pyplatefit LINE, FAMILY) in BULLET_v1.0_lines.fits, for cross-checks.
_CATALOG_LINE_NAMES: dict[str, tuple[str, str]] = {
    "Halpha": ("HALPHA", "balmer"), "Hbeta": ("HBETA", "balmer"),
    "NII_6548": ("NII6550", "forbidden"), "NII_6583": ("NII6585", "forbidden"),
    "SII_6716": ("SII6718", "forbidden"), "SII_6731": ("SII6733", "forbidden"),
    "OIII_4959": ("OIII4960", "forbidden"), "OIII_5007": ("OIII5008", "forbidden"),
    "OII_3726": ("OII3727", "forbidden"), "OII_3729": ("OII3729", "forbidden"),
}

#: Telluric absorption bands [A, observed, AIR]. The MUSE Bullet spectra are NOT telluric-corrected
#: (the O2 A-band at 7600 A is clearly visible), so these are excluded from the fit.
TELLURIC_BANDS_AIR: tuple[tuple[float, float], ...] = (
    (6862.0, 6956.0),   # O2 B-band
    (7160.0, 7340.0),   # H2O
    (7588.0, 7705.0),   # O2 A-band
    (8130.0, 8360.0),   # H2O
    (8940.0, 9400.0),   # H2O
)

_IDFROM_BY_PREFIX = {"P": "PRIOR", "M": "MUSELET", "X": "EXTERN"}
_PREFIX_BY_IDFROM = {v: k for k, v in _IDFROM_BY_PREFIX.items()}

#: Quality-flag bits (``quality_flag`` is the bitwise OR of 2**bit).
FLAG_BITS: dict[str, int] = {
    "FIT_FAILED": 0, "HIGH_CHI2": 1, "LOW_SNR": 2, "Z_WANDERED": 3, "HA_NOT_DETECTED": 4,
    "HA_ON_SKY": 5, "NII_ON_SKY": 6, "STAGE2_DISAGREES": 7, "LOW_ZCONF": 8,
    "TOO_MANY_MASKED": 9, "NO_CATALOG_Z": 10, "GAS_SIGMA_AT_MIN": 11, "OII_RATIO_UNPHYSICAL": 12,
    "GAS_SIGMA_AT_MAX": 13,
}

#: Flags that mean the fit itself should not be trusted (the others are informational).
SERIOUS_FLAGS: frozenset[str] = frozenset({"FIT_FAILED", "HIGH_CHI2", "LOW_SNR", "Z_WANDERED",
                                           "TOO_MANY_MASKED"})

#: Lower bound [km/s] on the intrinsic gas dispersion in both fit stages. A detected line that
#: ends up here is narrower than MUSE can resolve, so it is likely a noise spike.
GAS_SIGMA_MIN_KMS: float = 1.0

#: Physical range of F([OII]3729)/F([OII]3726), from the high- to the low-density limit.
OII_RATIO_RANGE: tuple[float, float] = (0.35, 1.5)

TargetId = int | str


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class FitConfig:
    """Settings for :func:`fit_spectrum`.

    Attributes
    ----------
    templates : str
        pPXF SSP library: ``"xsl"`` (default, sigma_inst ~13 km/s) or ``"emiles"``.
    fit_range_rest : tuple of float
        Rest-frame vacuum wavelength range [A] that is fitted.
    mdegree : int
        Degree of the multiplicative Legendre polynomial (absorbs flux-calibration shape).
    velscale_kms : float
        Pixel size [km/s] of the log-rebinned galaxy spectrum (default = MUSE pixel at H-alpha).
    velscale_ratio : int
        Template oversampling relative to the galaxy pixels.
    metal_range : tuple of float
        [M/H] range of the SSP templates.
    lines : tuple of str
        Emission lines fitted (keys of ``REST_WAVELENGTHS_VAC``).
    absorption_features : tuple of str
        Absorption features reported (keys of ``ABSORPTION_FEATURES_VAC``).
    vel_bound_kms : float
        Velocity search range around the starting redshift [km/s].
    gas_star_max_dv_kms : float
        Maximum |V_gas - V_stars| [km/s]; stops the gas component drifting onto template
        mismatch when there is little or no emission.
    multistart_trigger_kms : float
        If the first fit lands further than this from the starting redshift, the fit is
        restarted from ``multistart_kms`` and the lowest-chi2 solution kept.
    multistart_kms : tuple of float
        Starting velocities [km/s] for the restart grid.
    balmer_decrement_min : float or None
        Enforce F(H-alpha)/F(H-beta) >= this value (Case B = 2.86; dust only increases it).
        Stops H-beta "emission" from filling stellar-template mismatch. ``None`` disables it.
    clip_sigma : float
        Pixels deviating by more than this many (rescaled) sigma after pass 1 are clipped.
    mask_sky_threshold : float or None
        If set, hard-mask pixels whose sky-line strength exceeds this value. ``None`` (default)
        relies on the inverse-variance weights, which already contain the sky noise.
    sky_flag_threshold : float
        Sky-line strength above which a line is flagged as overlapping a sky line.
    detect_snr : float
        Minimum flux S/N and amplitude-to-noise (local noise) for a line to count as detected.
    max_gas_sigma_kms : float
        Upper bound on the intrinsic gas dispersion [km/s]; broader "lines" would only absorb
        continuum mismatch in these galaxies. Lines that end at this bound stay in the lines
        table (flag ``GAS_SIGMA_AT_MAX``) but are left out of the model and of ``z_fit_gas``.
    model_undetected_lines : bool
        If False (default) undetected emission lines are left out of the noise-free model
        (their measured flux and upper limit stay in the lines table).
    high_chi2_error_scale : float
        ``HIGH_CHI2`` is set when sqrt(reduced chi2) exceeds this. Bright galaxies (S/N > 60)
        typically reach ~2 from template mismatch alone, so the default is 3.
    stage2_half_window : float
        Half-width [A, observed] of the local H-alpha + [NII] refit window.
    n_mc : int
        Monte-Carlo realisations for the redshift error (0 = formal error x error_scale).
    """

    templates: str = "xsl"
    fit_range_rest: tuple[float, float] = (3600.0, 7150.0)
    mdegree: int = 8
    velscale_kms: float = C_KMS * np.log1p(1.25 / 8500.0)
    velscale_ratio: int = 4
    metal_range: tuple[float, float] = (-1.5, 0.5)
    lines: tuple[str, ...] = ("Halpha", "NII_6548", "NII_6583", "SII_6716", "SII_6731",
                              "Hbeta", "OIII_4959", "OIII_5007", "OII_3726", "OII_3729")
    absorption_features: tuple[str, ...] = ("Halpha", "Hbeta", "NaD", "Mgb", "CaH", "CaK", "Gband")
    vel_bound_kms: float = 1000.0
    gas_star_max_dv_kms: float = 300.0
    multistart_trigger_kms: float = 300.0
    multistart_kms: tuple[float, ...] = (-750.0, -500.0, -250.0, 250.0, 500.0, 750.0)
    balmer_decrement_min: float | None = 2.86
    clip_sigma: float = 5.0
    mask_sky_threshold: float | None = None
    sky_flag_threshold: float = 3.0
    detect_snr: float = 3.0
    max_gas_sigma_kms: float = 250.0
    model_undetected_lines: bool = False
    high_chi2_error_scale: float = 3.0
    stage2_half_window: float = 60.0
    n_mc: int = 0

    def describe(self) -> str:
        """Short method label stored in ``objects.fit_method``."""
        return f"ppxf+{self.templates}/mdeg{self.mdegree}+stage2"


# ----------------------------------------------------------------------------
# Wavelength and instrument helpers
# ----------------------------------------------------------------------------
def vacuum_to_air(wave_vac: np.ndarray | float) -> np.ndarray:
    """Convert vacuum to air wavelengths (Morton 2000, IAU standard; as used by SDSS).

    Parameters
    ----------
    wave_vac : array_like
        Vacuum wavelength [A], valid above 2000 A.

    Returns
    -------
    ndarray
        Air wavelength [A].
    """
    wave_vac = np.asarray(wave_vac, dtype=float)
    s2 = (1e4 / wave_vac) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wave_vac / n


def air_to_vacuum(wave_air: np.ndarray | float) -> np.ndarray:
    """Convert air to vacuum wavelengths (inverse of :func:`vacuum_to_air`, Piskunov/VALD).

    Parameters
    ----------
    wave_air : array_like
        Air wavelength [A], valid above 2000 A.

    Returns
    -------
    ndarray
        Vacuum wavelength [A]. Round trip with :func:`vacuum_to_air` is better than 1e-4 A.
    """
    wave_air = np.asarray(wave_air, dtype=float)
    s2 = (1e4 / wave_air) ** 2
    n = (1.0 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s2)
         + 0.0001599740894897 / (38.92568793293 - s2))
    return wave_air * n


def muse_lsf_fwhm(wave_air: np.ndarray | float) -> np.ndarray:
    """MUSE line-spread-function FWHM (Bacon et al. 2017, UDF, eq. 8).

    Parameters
    ----------
    wave_air : array_like
        Observed air wavelength [A]; clipped to the MUSE range 4650-9350 A.

    Returns
    -------
    ndarray
        FWHM [A] (about 2.47 A at 8500 A, i.e. sigma ~ 37 km/s).
    """
    lam = np.clip(np.asarray(wave_air, dtype=float), 4650.0, 9350.0)
    return 5.866e-8 * lam**2 - 9.187e-4 * lam + 6.040


def _fwhm_to_sigma(fwhm: np.ndarray | float) -> np.ndarray:
    return np.asarray(fwhm) / np.sqrt(8.0 * np.log(2.0))


def _pixel_edges(wave: np.ndarray) -> np.ndarray:
    mid = 0.5 * (wave[1:] + wave[:-1])
    return np.concatenate([[wave[0] - (mid[0] - wave[0])], mid, [wave[-1] + (wave[-1] - mid[-1])]])


def _gaussian_line(wave: np.ndarray, centre: float, sigma: float, flux: float) -> np.ndarray:
    """Pixel-integrated Gaussian line as a flux density [flux / A] on grid ``wave`` [A]."""
    if not (np.isfinite(centre) and np.isfinite(sigma) and sigma > 0 and np.isfinite(flux)):
        return np.zeros_like(wave)
    edges = _pixel_edges(wave)
    cdf = 0.5 * (1.0 + erf((edges - centre) / (np.sqrt(2.0) * sigma)))
    return flux * np.diff(cdf) / np.diff(edges)


# ----------------------------------------------------------------------------
# Downloads and catalog
# ----------------------------------------------------------------------------
def _download(url: str, dest: Path, *, refresh: bool = False, timeout: float = 60.0,
              retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` once (atomic write); return the local path.

    Raises
    ------
    requests.HTTPError
        For a 4xx answer (e.g. a spectrum that does not exist); not retried.
    """
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, timeout=timeout, stream=True) as resp:
                resp.raise_for_status()
                fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
                with os.fdopen(fd, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            os.replace(tmp, dest)
            logger.debug("downloaded %s -> %s", url, dest)
            return dest
        except requests.HTTPError as err:
            if err.response is not None and 400 <= err.response.status_code < 500:
                raise
            last_error = err
        except requests.RequestException as err:
            last_error = err
        logger.warning("download attempt %d/%d failed for %s: %s", attempt, retries, url, last_error)
    raise RuntimeError(f"could not download {url}") from last_error


def normalize_id(target: TargetId) -> str:
    """Return the canonical catalog label of a target.

    Parameters
    ----------
    target : int or str
        A bare integer means a PRIOR source (52 -> ``"P52"``); strings such as ``"p52"``,
        ``"M1"`` or ``"X3"`` are accepted.

    Returns
    -------
    str
        Label such as ``"P52"``.
    """
    if isinstance(target, (int, np.integer)):
        return f"P{int(target)}"
    match = re.fullmatch(r"\s*([PMXpmx])\s*(\d+)\s*", str(target))
    if not match:
        raise ValueError(f"not a valid target id: {target!r} (expected e.g. 52, 'P52', 'M1', 'X3')")
    return f"{match.group(1).upper()}{int(match.group(2))}"


def _read_fits_table(path: Path) -> pd.DataFrame:
    table = Table.read(path)
    df = table.to_pandas()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.decode().strip() if isinstance(v, bytes) else
                                  (v.strip() if isinstance(v, str) else v))
    return df


def fetch_catalog(cache_dir: Path = DEFAULT_CACHE_DIR, refresh: bool = False) -> pd.DataFrame:
    """Download (once) and read the Bullet redshift catalog ``BULLET_v1.0.fits``.

    Parameters
    ----------
    cache_dir : Path
        Download cache directory.
    refresh : bool
        Re-download even if cached.

    Returns
    -------
    DataFrame
        All catalog columns, ``idfrom`` stripped, plus ``id_label`` (e.g. ``"P52"``).
        Redshifts are dimensionless (vacuum-based), RA/DEC in degrees.
    """
    path = _download(CATALOG_URL, Path(cache_dir) / "BULLET_v1.0.fits", refresh=refresh)
    df = _read_fits_table(path)
    df["id_label"] = [f"{_PREFIX_BY_IDFROM.get(src, '?')}{int(i)}" for src, i in zip(df["idfrom"], df["iden"])]
    return df


def fetch_line_catalog(cache_dir: Path = DEFAULT_CACHE_DIR, refresh: bool = False) -> pd.DataFrame:
    """Download (once) and read the pyplatefit line table ``BULLET_v1.0_lines.fits``.

    Returns
    -------
    DataFrame
        One row per object, line and family; ``FLUX`` in ``LINE_FLUX_UNIT``, ``LBDA_REST``
        vacuum, ``LBDA_OBS`` air [A]. Adds ``id_label``.
    """
    path = _download(LINE_CATALOG_URL, Path(cache_dir) / "BULLET_v1.0_lines.fits", refresh=refresh)
    df = _read_fits_table(path)
    df["id_label"] = [f"{_PREFIX_BY_IDFROM.get(src, '?')}{int(i)}" for src, i in zip(df["idfrom"], df["iden"])]
    return df


def _catalog_z_floor(catalog: pd.DataFrame) -> dict[int, float]:
    """Robust scatter (1.4826 MAD) of z - closest per-family z, for each zconf class."""
    floors: dict[int, float] = {}
    dz = _closest_family(catalog)[1]
    for zconf, grp in pd.Series(dz).groupby(catalog["zconf"].to_numpy()):
        vals = grp.dropna().to_numpy()
        if vals.size >= 3:
            floors[int(zconf)] = float(1.4826 * np.median(np.abs(vals - np.median(vals))))
    return floors


def _closest_family(catalog: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each row: name, (z - z_family), and error of the family z closest to ``z``."""
    families = ["zabs", "zbalmer", "zforbid", "zlya"]
    z = catalog["z"].to_numpy(float)
    zf = np.column_stack([catalog[f].to_numpy(float) for f in families])
    ze = np.column_stack([catalog[f + "_err"].to_numpy(float) for f in families])
    diff = np.abs(zf - z[:, None])
    diff[~np.isfinite(diff)] = np.inf
    best = np.argmin(diff, axis=1)
    has = np.isfinite(diff[np.arange(len(z)), best])
    names = np.where(has, np.array(families)[best], "")
    dz = np.where(has, z - zf[np.arange(len(z)), best], np.nan)
    err = np.where(has, ze[np.arange(len(z)), best], np.nan)
    return names, dz, err


def _catalog_rows_to_targets(catalog: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    floors = _catalog_z_floor(catalog)
    fam, _, fam_err = _closest_family(rows)
    floor = np.array([floors.get(int(c), np.nan) for c in rows["zconf"]])
    use_floor = np.isfinite(floor) & ~(fam_err >= floor)  # floor wins if larger or fam_err missing
    z_err = np.where(use_floor, floor, fam_err)
    source = np.where(use_floor, "zconf_floor",
                      np.where(np.isfinite(fam_err), np.char.add(fam.astype(str), "_err"), "none"))
    out = pd.DataFrame({
        "id_label": rows["id_label"].to_numpy(),
        "p_id": [int(i) if src == "PRIOR" else pd.NA for src, i in zip(rows["idfrom"], rows["iden"])],
        "iden": rows["iden"].to_numpy(int),
        "idfrom": rows["idfrom"].to_numpy(),
        "ra": rows["RA"].to_numpy(float),
        "dec": rows["DEC"].to_numpy(float),
        "z_catalog": rows["z"].to_numpy(float),
        "z_catalog_err": z_err,
        "z_catalog_err_source": source,
        "zconf": rows["zconf"].to_numpy(int),
        "mag_f814w": rows["MAG_AUTO_HST_F814W"].to_numpy(float),
    })
    for fam_name in ("zabs", "zbalmer", "zforbid"):
        out[fam_name] = rows[fam_name].to_numpy(float)
        out[fam_name + "_err"] = rows[fam_name + "_err"].to_numpy(float)
    out["p_id"] = out["p_id"].astype("Int64")
    return out.reset_index(drop=True)


def select_targets(catalog: pd.DataFrame, ids: Sequence[TargetId]) -> pd.DataFrame:
    """Select catalog objects by id, in input order.

    Parameters
    ----------
    catalog : DataFrame
        Output of :func:`fetch_catalog`.
    ids : sequence of int or str
        Target ids (see :func:`normalize_id`).

    Returns
    -------
    DataFrame
        One row per found target: ``id_label, p_id, iden, idfrom, ra, dec [deg], z_catalog,
        z_catalog_err, z_catalog_err_source, zconf, mag_f814w [AB], zabs/zbalmer/zforbid (+_err)``.
        IDs absent from the catalog are dropped and listed in a WARNING.
    """
    labels = [normalize_id(i) for i in ids]
    indexed = catalog.set_index("id_label", drop=False)
    missing = [lab for lab in labels if lab not in indexed.index]
    if missing:
        logger.warning("%d of %d requested ids are not in the catalog: %s",
                       len(missing), len(labels), ", ".join(missing))
    found = [lab for lab in dict.fromkeys(labels) if lab in indexed.index]
    return _catalog_rows_to_targets(catalog, indexed.loc[found].reset_index(drop=True))


def select_by_redshift(catalog: pd.DataFrame, z_min: float = 0.27, z_max: float = 0.33,
                       min_zconf: int = 1,
                       idfrom: Sequence[str] = ("PRIOR", "MUSELET", "EXTERN")) -> pd.DataFrame:
    """Select every catalog object with ``z_min <= z <= z_max`` (same columns as select_targets)."""
    sel = (catalog["z"].between(z_min, z_max) & (catalog["zconf"] >= min_zconf)
           & catalog["idfrom"].isin(list(idfrom)))
    return _catalog_rows_to_targets(catalog, catalog[sel].reset_index(drop=True))


# ----------------------------------------------------------------------------
# Spectra
# ----------------------------------------------------------------------------
@dataclass
class MuseSpectrum:
    """One extracted MUSE 1D spectrum.

    Attributes
    ----------
    id_label : str
        Catalog label, e.g. ``"P52"``.
    variant : str
        Extraction variant (``"weight_skysub"`` by default).
    wave_air : ndarray
        Observed air wavelength [A], as delivered (linear, 1.25 A pixels).
    wave_vac : ndarray
        Observed vacuum wavelength [A].
    flux : ndarray
        F_lambda [FLUX_UNIT].
    var : ndarray
        Pipeline variance [FLUX_UNIT**2] (includes sky photon noise).
    source_url : str
        Where the file came from.
    """

    id_label: str
    variant: str
    wave_air: np.ndarray
    wave_vac: np.ndarray
    flux: np.ndarray
    var: np.ndarray
    source_url: str = ""

    @property
    def err(self) -> np.ndarray:
        """1-sigma uncertainty [FLUX_UNIT] (inf where the variance is invalid)."""
        with np.errstate(invalid="ignore"):
            return np.where(self.var > 0, np.sqrt(self.var), np.inf)

    @property
    def ivar(self) -> np.ndarray:
        """Inverse variance [FLUX_UNIT**-2] (0 where invalid)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((self.var > 0) & np.isfinite(self.var), 1.0 / self.var, 0.0)


def parse_muse_fits(path: Path, id_label: str = "", variant: str = "",
                    source_url: str = "") -> MuseSpectrum:
    """Read an MPDAF 1D spectrum (HDU ``DATA`` = flux, ``STAT`` = variance, linear WCS).

    Same parsing as ``get_muse_bullet.get_spectrum``, working on a local file.
    """
    with fits.open(path) as hdul:
        hdr = hdul["DATA"].header
        flux = hdul["DATA"].data.astype(float)
        var = hdul["STAT"].data.astype(float)
    ctype = str(hdr.get("CTYPE1", "AWAV")).strip()
    wave = hdr["CRVAL1"] + (np.arange(hdr["NAXIS1"]) - (hdr["CRPIX1"] - 1)) * hdr["CDELT1"]
    if ctype == "AWAV":
        wave_air, wave_vac = wave, air_to_vacuum(wave)
    else:  # 'WAVE' = vacuum in FITS WCS
        logger.warning("%s: CTYPE1=%s, treating wavelengths as vacuum", path, ctype)
        wave_air, wave_vac = vacuum_to_air(wave), wave
    return MuseSpectrum(id_label, variant, wave_air, wave_vac, flux, var, source_url)


def fetch_spectrum(target: TargetId, variant: str = DEFAULT_VARIANT,
                   cache_dir: Path = DEFAULT_CACHE_DIR, refresh: bool = False) -> MuseSpectrum:
    """Download (once) and read one spectrum.

    Parameters
    ----------
    target : int or str
        Target id (see :func:`normalize_id`).
    variant : str
        One of ``get_muse_bullet.VARIANTS``.

    Raises
    ------
    requests.HTTPError
        If the file does not exist on the server.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    label = normalize_id(target)
    name = f"spec_{label}_{variant}.fits"
    url = SPECTRA_URL + name
    path = _download(url, Path(cache_dir) / "spectra" / name, refresh=refresh)
    return parse_muse_fits(path, label, variant, url)


def mask_bad_pixels(spec: MuseSpectrum, edge_pix: int = 5, telluric: bool = True) -> np.ndarray:
    """Hard mask (True = bad).

    Masks non-finite flux, non-positive or non-finite variance, ``edge_pix`` pixels at each
    end and, if ``telluric``, the uncorrected telluric bands ``TELLURIC_BANDS_AIR``.
    """
    bad = ~np.isfinite(spec.flux) | ~np.isfinite(spec.var) | (spec.var <= 0)
    if telluric:
        for lo, hi in TELLURIC_BANDS_AIR:
            bad |= (spec.wave_air >= lo) & (spec.wave_air <= hi)
    if edge_pix > 0:
        bad[:edge_pix] = True
        bad[-edge_pix:] = True
    return bad


def sky_line_strength(spec: MuseSpectrum, window_pix: int = 41) -> np.ndarray:
    """Variance excess ``var / running_median(var)``: ~1 off sky lines, up to ~20 on OH lines.

    The MUSE variance includes the sky photon noise, so its excess over the local median
    traces where sky lines were subtracted.
    """
    from scipy.ndimage import median_filter

    var = np.where(np.isfinite(spec.var) & (spec.var > 0), spec.var, np.nan)
    filled = pd.Series(var).interpolate(limit_direction="both").to_numpy()
    return filled / median_filter(filled, size=window_pix, mode="nearest")


# ----------------------------------------------------------------------------
# Templates
# ----------------------------------------------------------------------------
class TemplateLibrary:
    """SSP templates for pPXF, loaded once and prepared on demand.

    ``lam`` is in rest-frame VACUUM Angstrom (converted from the air wavelengths in the files).

    Parameters
    ----------
    name : str
        ``"xsl"`` or ``"emiles"`` (any ``spectra_<name>_9.0.npz`` from the pPXF data repo).
    cache_dir : Path
        Download cache; the file lands in ``cache_dir/templates``.
    lam_range : tuple of float
        Rest wavelength range [A] kept (must exceed the fit range by the velocity range).
    metal_range : tuple of float
        [M/H] range kept.
    max_age_gyr : float
        Oldest template kept [Gyr] (age of the Universe at z ~ 0.28 is ~10.4 Gyr).
    """

    def __init__(self, name: str = "xsl", cache_dir: Path = DEFAULT_CACHE_DIR,
                 lam_range: tuple[float, float] = (3500.0, 7400.0),
                 metal_range: tuple[float, float] = (-1.5, 0.5), max_age_gyr: float = 10.5) -> None:
        self.name = name
        path = _download(TEMPLATE_URL.format(name=name),
                         Path(cache_dir) / "templates" / f"spectra_{name}_9.0.npz")
        data = np.load(path)
        # The pPXF SSP files (XSL, E-MILES) tabulate AIR wavelengths; everything in this module is
        # vacuum. Convert once, here, before any selection, rebinning or fitting.
        lam = air_to_vacuum(data["lam"])
        keep_lam = (lam >= lam_range[0]) & (lam <= lam_range[1])
        ages, metals = data["ages"], data["metals"]
        keep_age = ages <= max_age_gyr
        keep_met = (metals >= metal_range[0]) & (metals <= metal_range[1])
        spectra = data["templates"][keep_lam][:, keep_age][:, :, keep_met]
        fwhm = np.broadcast_to(data["fwhm"], lam.shape)[keep_lam]
        self.lam = lam[keep_lam]
        self.fwhm = np.asarray(fwhm, dtype=float)
        self.spectra = spectra.reshape(spectra.shape[0], -1)
        self.spectra = self.spectra / np.median(self.spectra[self.spectra > 0])
        self.ages = np.repeat(ages[keep_age], keep_met.sum())
        self.metals = np.tile(metals[keep_met], keep_age.sum())
        self._log_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        logger.info("loaded %s templates: %d SSPs, %.0f-%.0f A", name, self.spectra.shape[1],
                    self.lam[0], self.lam[-1])

    def prepare(self, velscale: float, z_lsf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Log-rebinned templates at ``velscale`` [km/s].

        Returns
        -------
        ln_lam : ndarray
            ln(rest vacuum wavelength [A]).
        intrinsic : ndarray, shape (npix, ntemp)
            Templates at their native resolution.
        muse : ndarray, shape (npix, ntemp)
            Templates convolved to the MUSE LSF for a galaxy at redshift ``z_lsf``.
        fwhm_rest : ndarray
            Native template FWHM [A, rest] on ``ln_lam``.
        """
        from ppxf import ppxf_util

        key = (round(velscale, 6), round(z_lsf, 2))
        if key not in self._log_cache:
            z = key[1]
            fwhm_muse_rest = muse_lsf_fwhm(vacuum_to_air(self.lam * (1 + z))) / (1 + z)
            sig = _fwhm_to_sigma(np.sqrt(np.clip(fwhm_muse_rest**2 - self.fwhm**2, 0, None)))
            conv = ppxf_util.varsmooth(self.lam, self.spectra, sig)
            muse, ln_lam = ppxf_util.log_rebin(self.lam, conv, velscale=velscale)[:2]
            intrinsic = ppxf_util.log_rebin(self.lam, self.spectra, velscale=velscale)[0]
            self._log_cache[key] = (ln_lam, intrinsic, muse)
        ln_lam, intrinsic, muse = self._log_cache[key]
        return ln_lam, intrinsic, muse, np.interp(np.exp(ln_lam), self.lam, self.fwhm)


# ----------------------------------------------------------------------------
# Fit results
# ----------------------------------------------------------------------------
@dataclass
class ModelParams:
    """Everything :func:`evaluate_model` needs to regenerate the noise-free spectrum.

    The stellar spectra are stored on a rest-frame log grid, broadened by the stellar
    velocity dispersion but **not shifted**: observed vacuum wavelength =
    ``exp(stars_ln_lam_rest) * (1 + z_ref) * exp(v_star_kms / c)``.
    """

    id_label: str
    z_ref: float                    # redshift used to de-redshift the data (= z_init)
    v_star_kms: float
    sigma_star_kms: float
    stars_ln_lam_rest: np.ndarray   # ln(rest vacuum wavelength [A])
    stars_flux_intrinsic: np.ndarray  # [FLUX_UNIT], template resolution, no instrument LSF
    stars_flux_muse: np.ndarray     # [FLUX_UNIT], convolved with the MUSE LSF
    template_fwhm_rest: np.ndarray  # [A] native template resolution on stars_ln_lam_rest
    mpoly_ln_lam: np.ndarray        # ln(observed vacuum wavelength / (1 + z_ref)) of fitted pixels
    mpoly: np.ndarray               # multiplicative polynomial (applies to stars only)
    gas_names: np.ndarray           # line names
    gas_rest_vac: np.ndarray        # [A]
    gas_flux: np.ndarray            # [LINE_FLUX_UNIT]
    gas_v_kms: np.ndarray           # per line, relative to z_ref (H-alpha/[NII] from stage 2)
    gas_sigma_kms: np.ndarray       # per line, intrinsic (LSF removed)
    template_library: str = ""

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Flatten to a dict of arrays (for ``np.savez``)."""
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "ModelParams":
        kw = {}
        for f in fields(cls):
            val = arrays[f.name]
            kw[f.name] = val.item() if np.ndim(val) == 0 else val
        kw["id_label"] = str(kw["id_label"])
        kw["template_library"] = str(kw["template_library"])
        return cls(**kw)


@dataclass
class FitResult:
    """Result of :func:`fit_spectrum` for one galaxy (see the plan, section 4, for columns)."""

    id_label: str
    z_catalog: float
    z_init: float
    z_fit: float = np.nan
    z_fit_err: float = np.nan
    z_fit_gas: float = np.nan
    z_fit_gas_err: float = np.nan
    sigma_star_kms: float = np.nan
    sigma_star_err_kms: float = np.nan
    sigma_gas_intrinsic_kms: float = np.nan
    error_scale: float = np.nan
    reduced_chi2: float = np.nan
    snr: float = np.nan
    continuum_resid_rms_ha: float = np.nan
    n_masked: int = 0
    n_clipped: int = 0
    converged: bool = False
    quality_flag: int = 0
    flags: list[str] = field(default_factory=list)
    params: ModelParams | None = None
    lines: pd.DataFrame = field(default_factory=pd.DataFrame)
    mask: np.ndarray | None = None       # on the data grid, True = not used in the fit
    model_on_data: np.ndarray | None = None
    fit_method: str = ""
    ppxf: object | None = field(default=None, repr=False)  # raw pPXF object, for inspection only

    def add_flag(self, name: str) -> None:
        if name not in self.flags:
            self.flags.append(name)
            self.quality_flag |= 1 << FLAG_BITS[name]


# ----------------------------------------------------------------------------
# Model evaluation
# ----------------------------------------------------------------------------
def evaluate_model(params: ModelParams, wave: np.ndarray, *,
                   frame: Literal["vac", "air"] = "vac",
                   lsf: Literal["intrinsic", "muse"] | Callable[[np.ndarray], np.ndarray] = "intrinsic",
                   components: Literal["total", "stars", "gas"] = "total") -> np.ndarray:
    """Noise-free model spectrum on any observed-frame wavelength grid.

    Parameters
    ----------
    params : ModelParams
        From a :class:`FitResult` or a loaded dataset.
    wave : ndarray
        Observed wavelength [A], increasing.
    frame : {"vac", "air"}
        Whether ``wave`` is in vacuum (default) or air.
    lsf : {"intrinsic", "muse"} or callable
        ``"intrinsic"``: no instrumental broadening (stars keep the template resolution,
        ~13 km/s for XSL) - ready to convolve to GigaBIT's resolution. ``"muse"``: matches the
        data. A callable ``fwhm(wave_vac) -> FWHM [A]`` convolves to that LSF.
    components : {"total", "stars", "gas"}
        Which part of the model to return.

    Returns
    -------
    ndarray
        F_lambda [FLUX_UNIT]; NaN outside the fitted wavelength range.
    """
    from ppxf import ppxf_util

    wave = np.asarray(wave, dtype=float)
    wave_vac = air_to_vacuum(wave) if frame == "air" else wave
    one_plus = 1.0 + params.z_ref
    ln_rest = np.log(wave_vac / one_plus)
    inside = (ln_rest >= params.mpoly_ln_lam[0]) & (ln_rest <= params.mpoly_ln_lam[-1])
    out = np.zeros_like(wave_vac)

    if components in ("total", "stars"):
        lam_obs_stars = np.exp(params.stars_ln_lam_rest + params.v_star_kms / C_KMS) * one_plus
        if lsf == "muse":
            stars = params.stars_flux_muse
        elif lsf == "intrinsic":
            stars = params.stars_flux_intrinsic
        else:
            fwhm_req = np.asarray(lsf(lam_obs_stars), dtype=float)
            fwhm_tem = params.template_fwhm_rest * lam_obs_stars / np.exp(params.stars_ln_lam_rest)
            sig = _fwhm_to_sigma(np.sqrt(np.clip(fwhm_req**2 - fwhm_tem**2, 0, None)))
            stars = ppxf_util.varsmooth(lam_obs_stars, params.stars_flux_intrinsic, sig)
        mpoly = np.interp(ln_rest, params.mpoly_ln_lam, params.mpoly)
        out += np.interp(wave_vac, lam_obs_stars, stars) * mpoly

    if components in ("total", "gas"):
        for rest, flux, v, s_int in zip(params.gas_rest_vac, params.gas_flux, params.gas_v_kms,
                                        params.gas_sigma_kms):
            centre = rest * one_plus * np.exp(v / C_KMS)
            sig2 = (centre * s_int / C_KMS) ** 2
            if lsf == "muse":
                sig2 += _fwhm_to_sigma(muse_lsf_fwhm(vacuum_to_air(centre))) ** 2
            elif callable(lsf):
                sig2 += _fwhm_to_sigma(float(np.asarray(lsf(np.array([centre])))[0])) ** 2
            out += _gaussian_line(wave_vac, centre, np.sqrt(sig2), flux)

    out[~inside] = np.nan
    return out


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def _gas_templates(ln_lam_temp: np.ndarray, lam_range_rest: tuple[float, float],
                   lines: Sequence[str], fwhm_rest: Callable[[np.ndarray], np.ndarray]
                   ) -> tuple[np.ndarray, list[str], list[list[tuple[str, float]]]]:
    """Gaussian (LSF-convolved, pixel-integrated) gas templates; doublets as one template.

    Returns the template matrix, the template names, and for each template the
    ``(line name, fraction of the template flux)`` it contains.
    """
    from ppxf import ppxf_util

    wanted = [ln for ln in lines if lam_range_rest[0] < REST_WAVELENGTHS_VAC[ln] < lam_range_rest[1]]
    partners = {p for main, (p, _) in _DOUBLETS.items() if main in wanted}
    columns, names, content = [], [], []
    for name in wanted:
        if name in partners:
            continue
        if name in _DOUBLETS and _DOUBLETS[name][0] in wanted:
            partner, ratio = _DOUBLETS[name]
            waves = np.array([REST_WAVELENGTHS_VAC[name], REST_WAVELENGTHS_VAC[partner]])
            lsf = ppxf_util.gaussian(ln_lam_temp, waves, fwhm_rest, pixel=True)
            columns.append(lsf[:, 0] + ratio * lsf[:, 1])
            content.append([(name, 1.0 / (1.0 + ratio)), (partner, ratio / (1.0 + ratio))])
        else:
            lsf = ppxf_util.gaussian(ln_lam_temp, np.array([REST_WAVELENGTHS_VAC[name]]), fwhm_rest, pixel=True)
            columns.append(lsf[:, 0])
            content.append([(name, 1.0)])
        names.append(name)
    return np.column_stack(columns), names, content


def _run_ppxf(templates, galaxy, noise, velscale, good, lam_gal, lam_temp, component, gas_component,
              gas_names, config, start):
    from ppxf.ppxf import ppxf

    constr_templ = None
    if config.balmer_decrement_min and {"Halpha", "Hbeta"} <= set(gas_names):
        # gas templates are normalised to unit sum, so flux_j ~ weight_j * lambda_j
        n_star = int((~gas_component).sum())
        a = np.zeros((1, templates.shape[1]))
        a[0, n_star + gas_names.index("Hbeta")] = REST_WAVELENGTHS_VAC["Hbeta"]
        a[0, n_star + gas_names.index("Halpha")] = -REST_WAVELENGTHS_VAC["Halpha"] / config.balmer_decrement_min
        constr_templ = {"A_ineq": a, "b_ineq": np.zeros(1)}

    vb = config.vel_bound_kms
    bounds = [[[-vb, vb], [5.0, 800.0]], [[-vb, vb], [GAS_SIGMA_MIN_KMS, config.max_gas_sigma_kms]]]
    dv_pix = config.gas_star_max_dv_kms / velscale  # pPXF constraints are in pixel units
    constr = {"A_ineq": [[-1, 0, 1, 0], [1, 0, -1, 0]], "b_ineq": [dv_pix, dv_pix]}
    return ppxf(templates, galaxy, noise, velscale, start, moments=[2, 2], degree=-1,
                mdegree=config.mdegree, lam=lam_gal, lam_temp=lam_temp, component=component,
                gas_component=gas_component, gas_names=gas_names, mask=good,
                velscale_ratio=config.velscale_ratio, bounds=bounds, constr_kinem=constr,
                constr_templ=constr_templ, quiet=True, plot=False)


def fit_spectrum(spec: MuseSpectrum, z_init: float, *, z_catalog: float | None = None,
                 zconf: int | None = None, config: FitConfig = FitConfig(),
                 templates: TemplateLibrary | None = None) -> FitResult:
    """Fit one spectrum: pPXF stars + gas (stage 1), then a local H-alpha refit (stage 2).

    Parameters
    ----------
    spec : MuseSpectrum
        Data.
    z_init : float
        Starting redshift (normally ``z_catalog``); the redshift is left free within
        ``config.vel_bound_kms``.
    z_catalog : float, optional
        Published redshift, used only for ``line_wavelength_expected`` and ``dz``.
        Defaults to ``z_init``; pass ``np.nan`` when there is none.
    zconf : int, optional
        Catalog redshift confidence (sets ``LOW_ZCONF`` when 1).
    config : FitConfig
        Fit settings.
    templates : TemplateLibrary, optional
        Pre-loaded library (loaded from the cache if omitted).

    Returns
    -------
    FitResult
        Never raises for a bad spectrum: failures are returned with the ``FIT_FAILED`` flag.
    """
    from ppxf import ppxf_util

    z_catalog = z_init if z_catalog is None else z_catalog
    res = FitResult(id_label=spec.id_label, z_catalog=float(z_catalog), z_init=float(z_init),
                    fit_method=config.describe())
    if not np.isfinite(z_catalog):
        res.add_flag("NO_CATALOG_Z")
    if zconf is not None and zconf <= 1:
        res.add_flag("LOW_ZCONF")

    bad = mask_bad_pixels(spec)
    sky = sky_line_strength(spec)
    if config.mask_sky_threshold is not None:
        bad |= sky > config.mask_sky_threshold
    win = (spec.wave_vac > 8200) & (spec.wave_vac < 8900) & ~bad
    res.snr = float(np.nanmedian(spec.flux[win] / spec.err[win])) if win.any() else np.nan
    if not res.snr >= 5:
        res.add_flag("LOW_SNR")

    try:
        templates = templates or TemplateLibrary(config.templates, metal_range=config.metal_range)
        _stage1(spec, bad, sky, res, config, templates, ppxf_util)
    except Exception as err:  # noqa: BLE001 - one bad galaxy must not stop a batch
        logger.error("%s: fit failed: %s: %s", spec.id_label, type(err).__name__, err)
        res.add_flag("FIT_FAILED")
        res.mask = bad
        return res
    try:
        refit_lines_local(spec, res, config=config)
    except Exception as err:  # noqa: BLE001
        logger.warning("%s: stage-2 refit failed (%s); keeping stage-1 values", spec.id_label, err)
    if not res.lines.empty:
        _pair_doublet_detections(res.lines)
    if res.params is not None and not res.lines.empty:
        # Lines at the upper width bound are kept in the tables but never modelled.
        em = res.lines[res.lines["kind"] == "emission"].set_index("line_name")
        drop = _at_sigma_max(em["line_sigma_intrinsic_kms"], config.max_gas_sigma_kms)
        if not config.model_undetected_lines:
            drop |= ~em["detected"].astype(bool)
        for j, name in enumerate(res.params.gas_names):
            if name in em.index and drop[name]:
                res.params.gas_flux[j] = 0.0
        res.model_on_data = evaluate_model(res.params, spec.wave_vac, lsf="muse")
    if res.params is not None:
        res.continuum_resid_rms_ha = _continuum_residual(spec, res, sky)
    if not res.lines.empty:
        res.z_fit_gas, res.z_fit_gas_err = _gas_redshift(res.lines, config.max_gas_sigma_kms)
    _finalise_flags(spec, sky, res, config)
    return res


def _at_sigma_max(sigma_kms: pd.Series, max_sigma_kms: float) -> pd.Series:
    """True where the intrinsic gas width sits at the fit's upper bound (likely continuum mismatch)."""
    return sigma_kms.astype(float) >= max_sigma_kms - 0.5


def _pair_doublet_detections(lines: pd.DataFrame) -> None:
    """Give each fixed-ratio doublet partner the detection of its stronger line, in place.

    The two lines share one flux fit, but the weaker one has 1/3 of the amplitude, so judging
    them separately could keep one line of a doublet in the noise-free model and drop the other.
    """
    em = lines["kind"] == "emission"
    for main, (partner, _) in _DOUBLETS.items():
        main_row = em & (lines["line_name"] == main)
        partner_row = em & (lines["line_name"] == partner)
        if main_row.any() and partner_row.any():
            lines.loc[partner_row, "detected"] = bool(lines.loc[main_row, "detected"].iloc[0])


def _gas_redshift(lines: pd.DataFrame, max_sigma_kms: float) -> tuple[float, float]:
    """Gas redshift and error from the detected emission lines of the final line table.

    Uses the stage-1 multi-line velocity if any line keeping it (``centre_source == 'tied'``) is
    detected, else the stage-2 H-alpha/[NII] velocity if one of those is detected, else NaN.
    Lines at the upper width bound are ignored. Must run after stage 2, which can overturn
    stage-1 detections.
    """
    det = lines[(lines["kind"] == "emission") & lines["detected"].astype(bool)
                & ~_at_sigma_max(lines["line_sigma_intrinsic_kms"], max_sigma_kms)]
    for source in ("tied", "stage2"):
        rows = det[det["centre_source"] == source]
        if len(rows):
            row = rows.iloc[0]
            rest = row["rest_wavelength_vac"]
            return float(row["line_wavelength_fit_vac"] / rest - 1), float(row["line_wavelength_fit_err"] / rest)
    return np.nan, np.nan


def _stage1(spec, bad, sky, res, config, templates, ppxf_util) -> None:
    z0 = res.z_init
    one_plus = 1.0 + z0
    velscale = config.velscale_kms
    rest = spec.wave_vac / one_plus
    sel = (rest >= config.fit_range_rest[0]) & (rest <= config.fit_range_rest[1])
    usable = np.where(sel & ~bad)[0]
    if usable.size < 100:
        raise RuntimeError("fewer than 100 usable pixels in the fit range")
    # Trim masked pixels at both ends (e.g. the 8940-9400 A H2O band): the multiplicative
    # polynomial is unconstrained there, so the model is left undefined (NaN) instead.
    sel &= (np.arange(sel.size) >= usable[0]) & (np.arange(sel.size) <= usable[-1])
    lam_sel = rest[sel]
    flux = np.where(bad, 0.0, spec.flux)[sel]
    var = np.where(bad, 0.0, spec.var)[sel]
    badf = bad[sel].astype(float)

    galaxy, ln_lam_gal = ppxf_util.log_rebin(lam_sel, flux, velscale=velscale)[:2]
    var_log = ppxf_util.log_rebin(lam_sel, var, velscale=velscale)[0]
    bad_log = ppxf_util.log_rebin(lam_sel, badf, velscale=velscale)[0] > 1e-3
    norm = float(np.median(galaxy[~bad_log])) if (~bad_log).any() else np.nan
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError(f"median continuum is not positive ({norm:.3g}): nothing to fit")
    galaxy = galaxy / norm
    noise = np.sqrt(np.clip(var_log, 0, None)) / norm
    good = ~bad_log & (noise > 0) & np.isfinite(galaxy)
    noise = np.where(good, noise, 1e10)
    galaxy = np.where(good, galaxy, 0.0)
    lam_gal = np.exp(ln_lam_gal)

    vel_temp = velscale / config.velscale_ratio
    ln_lam_temp, t_int, t_muse, fwhm_tem = templates.prepare(vel_temp, z0)

    def fwhm_rest(lam_rest: np.ndarray) -> np.ndarray:
        return muse_lsf_fwhm(vacuum_to_air(np.asarray(lam_rest) * one_plus)) / one_plus

    lam_range = (lam_gal[0], lam_gal[-1])
    gas, gas_names, gas_content = _gas_templates(ln_lam_temp, lam_range, config.lines, fwhm_rest)
    n_star = t_muse.shape[1]
    all_templates = np.column_stack([t_muse, gas])
    component = np.array([0] * n_star + [1] * gas.shape[1])
    gas_component = component > 0
    lam_temp = np.exp(ln_lam_temp)

    def run(good_pix, start):
        return _run_ppxf(all_templates, galaxy, noise, velscale, good_pix, lam_gal, lam_temp, component,
                         gas_component, gas_names, config, start)

    pp = run(good, [[0.0, 150.0], [0.0, 50.0]])
    if abs(pp.sol[0][0]) > config.multistart_trigger_kms:
        # Suspicious velocity: restart from a grid and keep the lowest chi2 (local minima).
        logger.info("%s: V*=%.0f km/s, retrying from %d starts", spec.id_label, pp.sol[0][0],
                    len(config.multistart_kms))
        for v_start in config.multistart_kms:
            trial = run(good, [[v_start, 150.0], [v_start, 50.0]])
            if trial.chi2 < pp.chi2:
                pp = trial
    scale1 = np.sqrt(max(pp.chi2, 1.0))
    resid = (galaxy - pp.bestfit) / noise
    clipped = good & (np.abs(resid) > config.clip_sigma * scale1)
    if clipped.any():
        good2 = good & ~clipped
        pp = run(good2, [list(s[:2]) for s in pp.sol])
    else:
        good2 = good
    if not np.all(np.isfinite(np.concatenate([np.ravel(s) for s in pp.sol]))):
        raise RuntimeError("non-finite pPXF solution")

    res.converged = True
    res.ppxf = pp
    res.reduced_chi2 = float(pp.chi2)
    res.error_scale = float(np.sqrt(pp.chi2))
    escale = max(res.error_scale, 1.0)
    res.n_clipped = int(clipped.sum())
    res.n_masked = int((~good2).sum())
    if res.n_masked > 0.2 * good2.size:
        res.add_flag("TOO_MANY_MASKED")

    (v_star, s_star), (v_gas, s_gas) = pp.sol[0][:2], pp.sol[1][:2]
    (ev_star, es_star), (ev_gas, _es_gas) = (pp.error[0][:2] * escale, pp.error[1][:2] * escale)
    if np.isclose(abs(v_star), config.vel_bound_kms, atol=1.0):
        res.add_flag("Z_WANDERED")
    res.z_fit = one_plus * np.exp(v_star / C_KMS) - 1.0
    res.z_fit_err = one_plus * np.exp(v_star / C_KMS) * ev_star / C_KMS
    res.sigma_star_kms, res.sigma_star_err_kms = float(s_star), float(es_star)

    # Monte-Carlo redshift error (optional)
    if config.n_mc > 0:
        rng = np.random.default_rng(12345)
        vs = []
        for _ in range(config.n_mc):
            fake = pp.bestfit + rng.normal(0, noise * escale)
            pmc = _run_ppxf(all_templates, fake, noise, velscale, good2, lam_gal, lam_temp, component,
                            gas_component, gas_names, config, [list(s[:2]) for s in pp.sol])
            vs.append(pmc.sol[0][0])
        res.z_fit_err = one_plus * np.exp(v_star / C_KMS) * float(np.std(vs, ddof=1)) / C_KMS

    # Gas line fluxes: pPXF flux is in "counts" (sum over log pixels); x pixel width [A] -> flux.
    rows_gas = []
    for j, (gname, content) in enumerate(zip(gas_names, gas_content)):
        main_rest = REST_WAVELENGTHS_VAC[gname]
        dlam = main_rest * one_plus * velscale / C_KMS
        tot = float(np.nan_to_num(pp.gas_flux[j])) * norm * dlam
        tot_err = float(pp.gas_flux_error[j]) * norm * dlam * escale
        for line_name, frac in content:
            rows_gas.append((line_name, tot * frac, tot_err * frac))
    gas_df = pd.DataFrame(rows_gas, columns=["line_name", "flux", "flux_err"]).set_index("line_name")

    # Noise-free model parameters
    w = pp.weights[~gas_component] * norm
    sig_pix_x = np.log(lam_temp) * C_KMS
    stars_int = ppxf_util.varsmooth(sig_pix_x, t_int @ w, np.full(lam_temp.size, s_star))
    stars_muse = ppxf_util.varsmooth(sig_pix_x, t_muse @ w, np.full(lam_temp.size, s_star))
    margin = (config.vel_bound_kms + 5 * 800.0) / C_KMS
    keep = (ln_lam_temp > ln_lam_gal[0] - margin) & (ln_lam_temp < ln_lam_gal[-1] + margin)
    gas_line_names = np.array(gas_df.index.tolist())
    res.params = ModelParams(
        id_label=spec.id_label, z_ref=z0, v_star_kms=float(v_star), sigma_star_kms=float(s_star),
        stars_ln_lam_rest=ln_lam_temp[keep], stars_flux_intrinsic=stars_int[keep],
        stars_flux_muse=stars_muse[keep], template_fwhm_rest=fwhm_tem[keep],
        mpoly_ln_lam=ln_lam_gal, mpoly=np.asarray(pp.mpoly if pp.mpoly is not None else np.ones_like(galaxy)),
        gas_names=gas_line_names, gas_rest_vac=np.array([REST_WAVELENGTHS_VAC[n] for n in gas_line_names]),
        gas_flux=np.array(gas_df["flux"].to_numpy(float)), gas_v_kms=np.full(gas_line_names.size, float(v_gas)),
        gas_sigma_kms=np.full(gas_line_names.size, float(s_gas)),
        template_library=templates.name)

    # Consistency check: our reconstruction vs pPXF's own best fit
    recon = evaluate_model(res.params, lam_gal * one_plus, lsf="muse") / norm
    cont = np.median(np.abs(pp.bestfit[good2]))
    dev = np.nanmax(np.abs(recon - pp.bestfit)[good2]) / cont
    logger.debug("%s: max |reconstruction - pPXF best fit| = %.4f of continuum", spec.id_label, dev)
    if dev > 0.02:
        logger.warning("%s: model reconstruction differs from pPXF best fit by %.1f%% of continuum",
                       spec.id_label, 100 * dev)

    # Stage-1 per-line table
    res.mask = np.ones(spec.wave_vac.size, bool)
    in_fit = sel.copy()
    good_on_data = np.interp(spec.wave_vac / one_plus, lam_gal, good2.astype(float)) > 0.5
    res.mask = ~(in_fit & good_on_data)
    res.model_on_data = evaluate_model(res.params, spec.wave_vac, lsf="muse")
    res.sigma_gas_intrinsic_kms = float(s_gas)
    z_gas = one_plus * np.exp(v_gas / C_KMS) - 1.0
    z_gas_err = one_plus * np.exp(v_gas / C_KMS) * ev_gas / C_KMS
    res.lines = _line_table(spec, res, gas_df, z_gas, z_gas_err, escale, config)


def _line_table(spec, res, gas_df, z_gas, z_gas_err, escale, config) -> pd.DataFrame:
    p = res.params
    z_cat = res.z_catalog
    err = spec.err * escale
    stars_obs = evaluate_model(p, spec.wave_vac, lsf="muse", components="stars")
    rows = []
    for name in config.lines:
        rest = REST_WAVELENGTHS_VAC[name]
        if name in gas_df.index:
            flux, flux_err = gas_df.loc[name, "flux"], gas_df.loc[name, "flux_err"]
        else:
            flux = flux_err = np.nan
        centre = rest * (1 + z_gas)
        centre_err = rest * z_gas_err
        sig_inst = _fwhm_to_sigma(muse_lsf_fwhm(vacuum_to_air(centre)))
        sig_tot = np.hypot(centre * res.sigma_gas_intrinsic_kms / C_KMS, sig_inst)
        near = np.abs(spec.wave_vac - centre) <= 3 * sig_tot
        cont = np.nanmedian(stars_obs[near]) if near.any() else np.nan
        noise = np.nanmedian(err[near]) if near.any() else np.nan
        amp = flux / (np.sqrt(2 * np.pi) * sig_tot) if np.isfinite(flux) else np.nan
        snr = flux / flux_err if flux_err and np.isfinite(flux_err) and flux_err > 0 else np.nan
        detected = bool(np.isfinite(snr) and snr >= config.detect_snr and amp / noise >= config.detect_snr)
        rows.append(dict(kind="emission", line_name=name, rest_wavelength_vac=rest,
                         line_wavelength_fit_vac=centre if np.isfinite(flux) else np.nan,
                         line_wavelength_fit_err=centre_err if np.isfinite(flux) else np.nan,
                         centre_source="tied", line_flux=flux, line_flux_err=flux_err,
                         line_flux_upper_limit=3 * flux_err if np.isfinite(flux_err) else np.nan,
                         line_snr=snr, detected=detected,
                         ew_rest=-flux / cont / (1 + res.z_fit) if cont and np.isfinite(cont) else np.nan,
                         ew_rest_err=flux_err / cont / (1 + res.z_fit) if cont and np.isfinite(cont) else np.nan,
                         line_sigma_intrinsic_kms=res.sigma_gas_intrinsic_kms,
                         line_sigma_inst_kms=sig_inst / centre * C_KMS, line_flux_stage1=flux))

    # Absorption features: centre follows the stellar velocity; EW measured on the intrinsic
    # stellar model (rest frame) with an error propagated from the data noise.
    lam_t = np.exp(p.stars_ln_lam_rest)
    rest_data = spec.wave_vac / (1 + res.z_fit)
    mp = np.interp(np.log(spec.wave_vac / (1 + p.z_ref)), p.mpoly_ln_lam, p.mpoly)
    for name in config.absorption_features:
        centre_rest, band, blue, red = ABSORPTION_FEATURES_VAC[name]
        if not (np.exp(p.mpoly_ln_lam[0]) < blue[0] and red[1] < np.exp(p.mpoly_ln_lam[-1])):
            continue
        ew = _equivalent_width(lam_t, p.stars_flux_intrinsic, band, blue, red)[0]
        _, ew_err = _equivalent_width(rest_data, spec.flux / np.where(mp > 0, mp, 1), band, blue, red,
                                      err=err / np.where(mp > 0, mp, 1))
        rows.append(dict(kind="absorption", line_name=name, rest_wavelength_vac=centre_rest,
                         line_wavelength_fit_vac=centre_rest * (1 + res.z_fit),
                         line_wavelength_fit_err=centre_rest * res.z_fit_err, centre_source="stellar",
                         line_flux=np.nan, line_flux_err=np.nan, line_flux_upper_limit=np.nan,
                         line_flux_stage1=np.nan,
                         line_snr=ew / ew_err if ew_err > 0 else np.nan,
                         detected=bool(ew_err > 0 and ew / ew_err >= config.detect_snr),
                         ew_rest=ew, ew_rest_err=ew_err,
                         line_sigma_intrinsic_kms=res.sigma_star_kms,
                         line_sigma_inst_kms=float(_fwhm_to_sigma(muse_lsf_fwhm(
                             vacuum_to_air(centre_rest * (1 + res.z_fit))))
                             / (centre_rest * (1 + res.z_fit)) * C_KMS)))

    df = pd.DataFrame(rows)
    df.insert(0, "id_label", spec.id_label)
    df["line_wavelength_expected_vac"] = df["rest_wavelength_vac"] * (1 + z_cat)
    df["line_wavelength_expected_air"] = vacuum_to_air(df["line_wavelength_expected_vac"].to_numpy())
    df["line_wavelength_fit_air"] = vacuum_to_air(df["line_wavelength_fit_vac"].to_numpy())
    return df


def _equivalent_width(lam: np.ndarray, flux: np.ndarray, band, blue, red,
                      err: np.ndarray | None = None) -> tuple[float, float]:
    """Rest-frame EW [A] (positive = absorption) with a linear pseudo-continuum."""
    def mean_in(win):
        m = (lam >= win[0]) & (lam <= win[1]) & np.isfinite(flux)
        return np.mean(flux[m]) if m.any() else np.nan

    fb, fr = mean_in(blue), mean_in(red)
    lb, lr = np.mean(blue), np.mean(red)
    m = (lam >= band[0]) & (lam <= band[1]) & np.isfinite(flux)
    if not m.any() or not np.isfinite(fb + fr):
        return np.nan, np.nan
    cont = fb + (fr - fb) * (lam[m] - lb) / (lr - lb)
    if np.any(cont <= 0):
        return np.nan, np.nan
    dlam = np.gradient(lam)[m]
    ew = float(np.sum((1 - flux[m] / cont) * dlam))
    ew_err = float(np.sqrt(np.sum((err[m] / cont * dlam) ** 2))) if err is not None else np.nan
    return ew, ew_err


def refit_lines_local(spec: MuseSpectrum, fit: FitResult, *, config: FitConfig = FitConfig()
                      ) -> pd.DataFrame:
    """Stage 2: local refit of H-alpha + [NII] 6548/6583 on top of the stellar model.

    Within ``config.stage2_half_window`` A of H-alpha the data are fitted with
    ``(1 + a + b*(lambda - lambda_Ha)) * stars + G(Ha) + G([NII]6583) + G([NII]6548)``, where
    ``stars`` is the stage-1 stellar model at MUSE resolution (including the stellar H-alpha
    absorption), the linear factor absorbs the few-per-cent local continuum mismatch, and the
    three Gaussians (LSF-convolved, pixel-integrated) share one velocity and one intrinsic
    width, with F(6548) = F(6583)/3. This gives the H-alpha/[NII] centre independently of the
    other lines, and the H-alpha/[NII] fluxes, detections and model parameters reported for
    them (stage-1 fluxes are kept in ``line_flux_stage1``). Runs for every galaxy, so
    weak emission filling the absorption line is also tested. Updates ``fit.lines`` and
    ``fit.params`` in place and returns ``fit.lines``.
    """
    df = fit.lines
    p = fit.params
    if df.empty or p is None or "Halpha" not in set(p.gas_names):
        return df
    one_plus = 1.0 + p.z_ref
    escale = max(fit.error_scale, 1.0)
    em = df["kind"] == "emission"
    gas_detected = bool(df.loc[em, "detected"].any())
    ha_idx = list(p.gas_names).index("Halpha")
    v0 = float(p.gas_v_kms[ha_idx]) if gas_detected else p.v_star_kms
    s0 = float(np.clip(p.gas_sigma_kms[ha_idx], 20.0, 0.8 * config.max_gas_sigma_kms)) if gas_detected else 60.0
    c_ha0 = REST_WAVELENGTHS_VAC["Halpha"] * one_plus * np.exp(v0 / C_KMS)
    win = (np.abs(spec.wave_vac - c_ha0) <= config.stage2_half_window) & ~mask_bad_pixels(spec)
    x = spec.wave_vac[win]
    stars = evaluate_model(p, x, lsf="muse", components="stars")
    y, sig = spec.flux[win], spec.err[win] * escale
    ok = np.isfinite(y) & np.isfinite(sig) & np.isfinite(stars)
    x, y, sig, stars = x[ok], y[ok], sig[ok], stars[ok]
    if x.size < 20:
        return df
    r_ha, r_n2, r_n1 = (REST_WAVELENGTHS_VAC[k] for k in ("Halpha", "NII_6583", "NII_6548"))

    def gauss(xx, rest, v, s_int, flux):
        c = rest * one_plus * np.exp(v / C_KMS)
        s = np.hypot(c * s_int / C_KMS, _fwhm_to_sigma(muse_lsf_fwhm(vacuum_to_air(c))))
        return _gaussian_line(xx, c, s, flux)

    def model(xx, a, b, f_ha, v, s_int, f_n2):
        return ((1.0 + a + b * (xx - c_ha0)) * stars + gauss(xx, r_ha, v, s_int, f_ha)
                + gauss(xx, r_n2, v, s_int, f_n2) + gauss(xx, r_n1, v, s_int, f_n2 / 3.0))

    vmax = config.gas_star_max_dv_kms
    lo = [-0.5, -0.01, 0.0, p.v_star_kms - vmax, GAS_SIGMA_MIN_KMS, 0.0]
    hi = [0.5, 0.01, np.inf, p.v_star_kms + vmax, config.max_gas_sigma_kms, np.inf]
    v0 = float(np.clip(v0, lo[3] + 1, hi[3] - 1))
    f0 = max(float(np.nanmax(np.abs(y - stars))) * 2.5, 1.0)
    best = None
    for v_try in (v0, p.v_star_kms):  # two starts guard against a local minimum
        try:
            popt, pcov = curve_fit(model, x, y, p0=[0.0, 0.0, f0, v_try, s0, 0.3 * f0], sigma=sig,
                                   absolute_sigma=True, bounds=(lo, hi), maxfev=20000)
        except RuntimeError:
            continue
        chi = float(np.sum(((y - model(x, *popt)) / sig) ** 2))
        if best is None or chi < best[0]:
            best = (chi, popt, pcov)
    if best is None:
        raise RuntimeError("stage-2 fit did not converge")
    chi, popt, pcov = best
    chi2_red = chi / max(x.size - len(popt), 1)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None) * max(chi2_red, 1.0))
    _, _, f_ha, v, s_int, f_n2 = popt
    e_ha, e_v, e_n2 = perr[2], perr[3], perr[5]
    noise = float(np.median(sig))

    for name, rest, flux, flux_err in (("Halpha", r_ha, f_ha, e_ha), ("NII_6583", r_n2, f_n2, e_n2),
                                        ("NII_6548", r_n1, f_n2 / 3.0, e_n2 / 3.0)):
        sel = em & (df["line_name"] == name)
        if not sel.any():
            continue
        centre = rest * one_plus * np.exp(v / C_KMS)
        s_tot = np.hypot(centre * s_int / C_KMS, _fwhm_to_sigma(muse_lsf_fwhm(vacuum_to_air(centre))))
        snr = flux / flux_err if flux_err > 0 else np.nan
        near = np.abs(x - centre) <= 3 * s_tot
        local_noise = float(np.median(sig[near])) if near.any() else noise
        amp_noise = flux / (np.sqrt(2 * np.pi) * s_tot) / local_noise
        detected = bool(np.isfinite(snr) and snr >= config.detect_snr and amp_noise >= config.detect_snr)
        cont = float(np.interp(centre, x, stars))
        ew_scale = cont * (1 + fit.z_fit) if cont > 0 else np.nan
        old_c, old_e = df.loc[sel, "line_wavelength_fit_vac"].iloc[0], df.loc[sel, "line_wavelength_fit_err"].iloc[0]
        new_e = centre * e_v / C_KMS
        if (name == "Halpha" and detected and gas_detected and np.isfinite(old_c)
                and abs(centre - old_c) > 3 * np.hypot(new_e, old_e)):
            fit.add_flag("STAGE2_DISAGREES")
        df.loc[sel, ["line_wavelength_fit_vac", "line_wavelength_fit_err", "line_wavelength_fit_air",
                     "line_flux", "line_flux_err", "line_flux_upper_limit", "line_snr", "detected",
                     "ew_rest", "ew_rest_err", "line_sigma_intrinsic_kms", "centre_source"]] = [
            centre, new_e, float(vacuum_to_air(centre)), flux, flux_err, 3 * flux_err, snr, detected,
            -flux / ew_scale, flux_err / ew_scale, s_int, "stage2"]
        j = list(p.gas_names).index(name) if name in set(p.gas_names) else None
        if j is not None:
            p.gas_flux[j], p.gas_v_kms[j], p.gas_sigma_kms[j] = flux, v, s_int
    fit.model_on_data = evaluate_model(p, spec.wave_vac, lsf="muse")
    return df


def _continuum_residual(spec: MuseSpectrum, res: FitResult, sky: np.ndarray,
                        half_window: float = 70.0, core: float = 8.0, smooth_aa: float = 15.0) -> float:
    """RMS of (data/stellar model - 1), smoothed over ``smooth_aa`` A, near H-alpha.

    Pixels within ``core`` A of H-alpha and sky-line pixels (strength > 1.5) are excluded,
    so this measures the systematic accuracy of the noise-free continuum where the
    narrowband filters sit (dimensionless; ~0.01 = 1 per cent).
    """
    stars = evaluate_model(res.params, spec.wave_vac, lsf="muse", components="stars")
    c = REST_WAVELENGTHS_VAC["Halpha"] * (1 + res.z_fit)
    near = np.abs(spec.wave_vac - c)
    use = (near < half_window) & (near > core) & (sky < 1.5) & ~mask_bad_pixels(spec) & (stars > 0)
    if use.sum() < 20:
        return np.nan
    r = np.where(use, spec.flux / np.where(stars > 0, stars, np.nan) - 1, np.nan)
    half = max(int(round(smooth_aa / 1.25 / 2)), 1)
    idx = np.where(near < half_window)[0]
    finite = np.isfinite(r)
    csum = np.concatenate([[0.0], np.cumsum(np.where(finite, r, 0.0))])
    ccount = np.concatenate([[0], np.cumsum(finite)])
    lo, hi = np.clip(idx - half, 0, r.size), np.clip(idx + half + 1, 0, r.size)
    n = ccount[hi] - ccount[lo]
    smoothed = (csum[hi] - csum[lo])[n > 0] / n[n > 0]
    return float(np.sqrt(np.mean(np.square(smoothed)))) if smoothed.size else np.nan


def _finalise_flags(spec: MuseSpectrum, sky: np.ndarray, res: FitResult, config: FitConfig) -> None:
    if res.error_scale > config.high_chi2_error_scale:
        res.add_flag("HIGH_CHI2")
    if not (np.isfinite(res.z_fit_err) and 0 < res.z_fit_err < 0.01):
        res.add_flag("FIT_FAILED")
    if np.isfinite(res.z_catalog) and np.isfinite(res.z_fit):
        dv = C_KMS * (res.z_fit - res.z_catalog) / (1 + res.z_catalog)
        if abs(dv) > 300:
            res.add_flag("Z_WANDERED")
    df = res.lines
    if df.empty:
        return
    strengths, on_sky = [], []
    for _, row in df.iterrows():
        c = row["line_wavelength_fit_vac"]
        if not np.isfinite(c):
            c = row["line_wavelength_expected_vac"]
        fwhm = muse_lsf_fwhm(vacuum_to_air(c)) if np.isfinite(c) else np.nan
        near = np.abs(spec.wave_vac - c) <= fwhm
        s = float(np.nanmax(sky[near])) if near.any() else np.nan
        strengths.append(s)
        on_sky.append(bool(np.isfinite(s) and s > config.sky_flag_threshold))
    df["sky_strength_max"] = strengths
    df["on_sky"] = on_sky
    em = df[df["kind"] == "emission"].set_index("line_name")
    if "Halpha" in em.index:
        if not em.loc["Halpha", "detected"]:
            res.add_flag("HA_NOT_DETECTED")
        if em.loc["Halpha", "on_sky"]:
            res.add_flag("HA_ON_SKY")
    if "NII_6583" in em.index and em.loc["NII_6583", "on_sky"]:
        res.add_flag("NII_ON_SKY")
    for name in _line_warning_flags(em, config.max_gas_sigma_kms):
        res.add_flag(name)


def _line_warning_flags(em: pd.DataFrame, max_sigma_kms: float, nsigma: float = 2.0) -> list[str]:
    """Informational flags for detected emission lines that are physically implausible.

    ``em`` is the emission part of the line table indexed by ``line_name``. Detection itself is
    not changed. A width at the lower bound is narrower than MUSE resolves (noise spike); at the
    upper bound the "line" is likely absorbing continuum mismatch. ``OII_RATIO_UNPHYSICAL`` needs
    the 3729/3726 ratio to lie outside ``OII_RATIO_RANGE`` by more than ``nsigma``.
    """
    flags = []
    det = em[em["detected"].astype(bool)]
    if (det["line_sigma_intrinsic_kms"] <= GAS_SIGMA_MIN_KMS + 0.5).any():
        flags.append("GAS_SIGMA_AT_MIN")
    if _at_sigma_max(det["line_sigma_intrinsic_kms"], max_sigma_kms).any():
        flags.append("GAS_SIGMA_AT_MAX")
    oii = {"OII_3726", "OII_3729"}
    if oii <= set(em.index) and oii & set(det.index):
        a, ea = em.loc["OII_3726", ["line_flux", "line_flux_err"]].astype(float)
        b, eb = em.loc["OII_3729", ["line_flux", "line_flux_err"]].astype(float)
        lo, hi = OII_RATIO_RANGE
        too_low = (lo * a - b) / np.hypot(eb, lo * ea) > nsigma
        too_high = (b - hi * a) / np.hypot(eb, hi * ea) > nsigma
        if too_low or too_high:
            flags.append("OII_RATIO_UNPHYSICAL")
    return flags


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
@dataclass
class BulletDataset:
    """Container returned by :func:`build_dataset` / :func:`load_dataset`.

    Attributes
    ----------
    objects : DataFrame
        One row per target (catalog info + fit summary + flags).
    lines : DataFrame
        One row per target per line (emission and absorption).
    spectra : DataFrame
        Long format, one row per target per pixel (data, mask, model).
    params : dict
        ``id_label -> ModelParams`` (regenerates the noise-free model on any grid).
    meta : dict
        Units, frames, configuration, versions, sources.
    """

    objects: pd.DataFrame
    lines: pd.DataFrame
    spectra: pd.DataFrame
    params: dict[str, ModelParams]
    meta: dict

    def spectrum(self, target: TargetId, grid: np.ndarray | None = None,
                 lsf: Literal["intrinsic", "muse"] | Callable = "intrinsic") -> dict[str, np.ndarray]:
        """Spectrum dict with the same keys ``bulkfits_test.py`` uses for SDSS spectra.

        Parameters
        ----------
        target : int or str
            Target id.
        grid : ndarray, optional
            Observed vacuum wavelength grid [A]. If given, returns ``{'wave': grid,
            'model': noise-free model}`` (model NaN outside the fitted range).
            If omitted, returns the data on the MUSE pixels: ``{'wave', 'flux', 'ivar',
            'model'}`` with ``model`` at MUSE resolution.
        lsf : {"intrinsic", "muse"} or callable
            Resolution of the model when ``grid`` is given (see :func:`evaluate_model`).
        """
        label = normalize_id(target)
        if grid is not None:
            if label not in self.params:
                raise KeyError(f"{label} has no fitted model")
            grid = np.asarray(grid, dtype=float)
            return {"wave": grid, "model": evaluate_model(self.params[label], grid, lsf=lsf)}
        s = self.spectra[self.spectra["id_label"] == label]
        if s.empty:
            raise KeyError(f"{label} not in dataset")
        err = s["flux_err"].to_numpy(float)
        with np.errstate(divide="ignore"):
            ivar = np.where(err > 0, 1.0 / err**2, 0.0)
        return {"wave": s["wavelength_obs_vac"].to_numpy(float), "flux": s["flux"].to_numpy(float),
                "ivar": ivar, "model": s["flux_model"].to_numpy(float)}

    def to_bulkfits_frame(self) -> pd.DataFrame:
        """``df_all``-style frame: ``z``, ``ra``, ``dec`` plus our columns.

        ``z`` is our stellar ``z_fit`` for ``fit_ok`` objects and the published ``z_catalog``
        otherwise; ``z_source`` names which one each row uses. For most cluster members the
        published value is ~86 km/s higher than the observed absorption lines indicate, so
        rows that fall back to ``z_catalog`` may carry that offset.
        """
        df = self.objects.copy()
        use_fit = df["fit_ok"].astype(bool) & np.isfinite(df["z_fit"])
        df.insert(0, "z", df["z_fit"].where(use_fit, df["z_catalog"]))
        df.insert(1, "z_source", np.where(use_fit, "z_fit", "z_catalog"))
        return df.reset_index(drop=True)


def build_dataset(target_ids: Sequence[TargetId] | None = TARGET_P_IDS, *,
                  z_range: tuple[float, float] | None = None,
                  z_guess: Mapping[TargetId, float] | None = None,
                  variant: str = DEFAULT_VARIANT, config: FitConfig = FitConfig(),
                  cache_dir: Path = DEFAULT_CACHE_DIR, refresh: bool = False,
                  n_jobs: int = 1) -> BulletDataset:
    """Download, fit and package spectra for a set of targets.

    Parameters
    ----------
    target_ids : sequence of int or str, optional
        Targets (default: the 62 confirmed cluster members). ``None`` = only ``z_range``.
    z_range : (float, float), optional
        Also include every catalog object with ``z_min <= z <= z_max``.
    z_guess : mapping, optional
        Starting redshifts for ids that are not in the catalog. Such objects get
        ``z_catalog = NaN`` and the ``NO_CATALOG_Z`` flag; without a guess they are skipped.
    variant : str
        Spectrum extraction variant.
    config : FitConfig
        Fit settings.
    cache_dir : Path
        Download cache.
    refresh : bool
        Re-download everything.
    n_jobs : int
        Parallel worker processes for the fits.

    Returns
    -------
    BulletDataset
    """
    catalog = fetch_catalog(cache_dir, refresh)
    parts = []
    if target_ids is not None:
        parts.append(select_targets(catalog, target_ids))
    if z_range is not None:
        parts.append(select_by_redshift(catalog, *z_range))
    targets = (pd.concat(parts).drop_duplicates("id_label").reset_index(drop=True)
               if parts else _catalog_rows_to_targets(catalog, catalog.iloc[:0]))
    targets["z_init"] = targets["z_catalog"]

    guesses = {normalize_id(k): float(v) for k, v in (z_guess or {}).items()}
    requested = {normalize_id(i) for i in (target_ids or [])}
    extra = [lab for lab in requested - set(targets["id_label"])]
    for lab in sorted(extra):
        if lab in guesses:
            row = {c: np.nan for c in targets.columns}
            row.update(id_label=lab, idfrom=_IDFROM_BY_PREFIX[lab[0]], iden=int(lab[1:]),
                       p_id=int(lab[1:]) if lab[0] == "P" else pd.NA, z_init=guesses[lab],
                       zconf=np.nan, z_catalog_err_source="none")
            targets = pd.concat([targets, pd.DataFrame([row])], ignore_index=True)
        else:
            logger.warning("%s has no catalog redshift and no z_guess: skipped", lab)

    try:
        line_cat = fetch_line_catalog(cache_dir, refresh)
    except Exception as err:  # noqa: BLE001
        logger.warning("line catalog unavailable (%s); catalog_flux will be NaN", err)
        line_cat = None

    jobs = [(row.id_label, float(row.z_init), float(row.z_catalog),
             None if pd.isna(row.zconf) else int(row.zconf)) for row in targets.itertuples()]
    results: dict[str, tuple[MuseSpectrum | None, FitResult | None]] = {}
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = [pool.submit(_fit_one, j, variant, config, cache_dir, refresh, None) for j in jobs]
            for j, fut in zip(jobs, futures):
                results[j[0]] = fut.result()
    else:
        lib = TemplateLibrary(config.templates, cache_dir, metal_range=config.metal_range)
        for j in jobs:
            results[j[0]] = _fit_one(j, variant, config, cache_dir, refresh, lib)

    return assemble_dataset(targets, results, line_cat, variant=variant, config=config)


def assemble_dataset(targets: pd.DataFrame,
                     fitted: Mapping[str, tuple[MuseSpectrum | None, FitResult | None]],
                     line_catalog: pd.DataFrame | None = None, *, variant: str = DEFAULT_VARIANT,
                     config: FitConfig = FitConfig()) -> BulletDataset:
    """Package fit results into a :class:`BulletDataset`.

    Parameters
    ----------
    targets : DataFrame
        Output of :func:`select_targets` (plus ``z_init``); one row per target, in order.
    fitted : mapping
        ``id_label -> (MuseSpectrum, FitResult)``; ``(None, None)`` entries are skipped.
    line_catalog : DataFrame, optional
        Output of :func:`fetch_line_catalog`, for the ``catalog_flux`` comparison columns.
    """
    obj_rows, line_frames, spec_frames, params = [], [], [], {}
    for _, trow in targets.iterrows():
        spec, res = fitted.get(trow["id_label"], (None, None))
        if spec is None or res is None:
            continue
        obj_rows.append(_object_row(trow, spec, res, variant))
        if res.params is not None:
            params[res.id_label] = res.params
        if not res.lines.empty:
            line_frames.append(_attach_catalog_flux(res.lines, line_catalog))
        spec_frames.append(_spectrum_frame(spec, res))
    objects = pd.DataFrame(obj_rows)
    lines = pd.concat(line_frames, ignore_index=True) if line_frames else pd.DataFrame()
    spectra = pd.concat(spec_frames, ignore_index=True) if spec_frames else pd.DataFrame()
    n_flag = int((objects["quality_flag"] != 0).sum()) if len(objects) else 0
    logger.info("built dataset: %d objects (%d flagged), %d line rows", len(objects), n_flag, len(lines))
    return BulletDataset(objects, lines, spectra, params, _metadata(config, variant))


def _fit_one(job, variant, config, cache_dir, refresh, lib):
    label, z_init, z_cat, zconf = job
    try:
        spec = fetch_spectrum(label, variant, cache_dir, refresh)
    except requests.HTTPError as err:
        logger.warning("%s: spectrum not available (%s): skipped", label, err)
        return None, None
    lib = lib or TemplateLibrary(config.templates, cache_dir, metal_range=config.metal_range)
    res = fit_spectrum(spec, z_init, z_catalog=z_cat, zconf=zconf, config=config, templates=lib)
    logger.info("%s: z_cat=%.5f z_fit=%.5f+-%.5f flags=%s", label, z_cat, res.z_fit, res.z_fit_err,
                ",".join(res.flags) or "-")
    return spec, res


def _object_row(trow: pd.Series, spec: MuseSpectrum, res: FitResult, variant: str) -> dict:
    row = trow.to_dict()
    dz = res.z_fit - res.z_catalog
    row.update(z_fit=res.z_fit, z_fit_err=res.z_fit_err, z_fit_gas=res.z_fit_gas,
               z_fit_gas_err=res.z_fit_gas_err, dz=dz, dv_kms=C_KMS * dz / (1 + res.z_catalog),
               sigma_star_kms=res.sigma_star_kms, sigma_star_err_kms=res.sigma_star_err_kms,
               sigma_gas_intrinsic_kms=res.sigma_gas_intrinsic_kms, error_scale=res.error_scale,
               reduced_chi2=res.reduced_chi2, snr=res.snr,
               continuum_resid_rms_ha=res.continuum_resid_rms_ha, n_masked=res.n_masked,
               n_clipped=res.n_clipped, converged=res.converged, fit_method=res.fit_method,
               quality_flag=res.quality_flag, flags=list(res.flags),
               fit_ok=not (set(res.flags) & SERIOUS_FLAGS), variant=variant,
               source_url=spec.source_url, module_version=__version__)
    return row


def _attach_catalog_flux(lines: pd.DataFrame, line_cat: pd.DataFrame | None) -> pd.DataFrame:
    lines = lines.copy()
    lines["catalog_flux"] = np.nan
    lines["catalog_flux_err"] = np.nan
    if line_cat is None:
        return lines
    for i, row in lines[lines["kind"] == "emission"].iterrows():
        key = _CATALOG_LINE_NAMES.get(row["line_name"])
        if key is None:
            continue
        m = ((line_cat["id_label"] == row["id_label"]) & (line_cat["LINE"] == key[0])
             & (line_cat["FAMILY"] == key[1]))
        if m.any():
            lines.loc[i, "catalog_flux"] = float(line_cat.loc[m, "FLUX"].iloc[0])
            lines.loc[i, "catalog_flux_err"] = float(line_cat.loc[m, "FLUX_ERR"].iloc[0])
    return lines


def _spectrum_frame(spec: MuseSpectrum, res: FitResult) -> pd.DataFrame:
    n = spec.wave_vac.size
    nan = np.full(n, np.nan)
    p = res.params
    return pd.DataFrame({
        "id_label": spec.id_label,
        "wavelength_obs_vac": spec.wave_vac,
        "wavelength_obs_air": spec.wave_air,
        "flux": spec.flux,
        "flux_err": np.where(np.isfinite(spec.err), spec.err, np.nan),
        "mask_bad": mask_bad_pixels(spec),
        "excluded_from_fit": res.mask if res.mask is not None else np.ones(n, bool),
        "sky_strength": sky_line_strength(spec),
        "flux_model": res.model_on_data if res.model_on_data is not None else nan,
        "flux_model_stars": evaluate_model(p, spec.wave_vac, lsf="muse", components="stars") if p else nan,
        "flux_model_gas": evaluate_model(p, spec.wave_vac, lsf="muse", components="gas") if p else nan,
    })


def _metadata(config: FitConfig, variant: str) -> dict:
    import ppxf

    return {
        "module": "bullet_spectra", "module_version": __version__,
        "ppxf_version": getattr(ppxf, "__version__", "unknown"),
        "created": pd.Timestamp.now(tz="UTC").isoformat(),
        "units": {
            "wavelength": "Angstrom", "flux": FLUX_UNIT, "flux_err": FLUX_UNIT + " (1 sigma, raw pipeline; "
            "multiply by objects.error_scale for the fit-consistent error)",
            "line_flux": LINE_FLUX_UNIT, "ew_rest": "Angstrom, rest frame, positive = absorption",
            "velocity": "km/s", "sigma": "km/s, Gaussian standard deviation", "ra_dec": "deg (ICRS)",
        },
        "frames": {
            "canonical": "observed frame, vacuum",
            "columns_ending_in_air": "observed frame, air (MUSE native, provenance only)",
            "rest_wavelength_vac": "rest frame, vacuum",
            "z": "z_catalog = published value (never modified); z_fit = ours (stellar, vacuum)",
            "templates": "SSP file wavelengths are air; converted to vacuum on load (since 0.2.0)",
        },
        "flux_unit_note": "MUSE files have no BUNIT; 1e-20 cgs inferred from HST F814W photometry "
                          "(no aperture correction applied)",
        "lsf": "MUSE FWHM(lambda_air) = 5.866e-8 l^2 - 9.187e-4 l + 6.040 A (Bacon+2017)",
        "sources": {"catalog": CATALOG_URL, "line_catalog": LINE_CATALOG_URL, "spectra": SPECTRA_URL,
                    "templates": TEMPLATE_URL.format(name=config.templates)},
        "variant": variant,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.__dict__.items()},
        "flag_bits": FLAG_BITS,
    }


def save_dataset(ds: BulletDataset, path: Path | str) -> None:
    """Write a dataset directory: three Parquet tables, ``model_params.npz``, ``meta.json``.

    Units/frames are stored both in ``meta.json`` and in each Parquet file's schema metadata.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(ds.meta, indent=2, default=str)
    for name in ("objects", "lines", "spectra"):
        table = pa.Table.from_pandas(getattr(ds, name), preserve_index=False)
        md = dict(table.schema.metadata or {})
        md[b"bullet_spectra"] = meta_json.encode()
        pq.write_table(table.replace_schema_metadata(md), path / f"{name}.parquet")
    arrays = {f"{label}::{k}": v for label, p in ds.params.items() for k, v in p.to_arrays().items()}
    np.savez_compressed(path / "model_params.npz", **arrays)
    (path / "meta.json").write_text(meta_json)
    logger.info("saved dataset to %s", path)


def load_dataset(path: Path | str) -> BulletDataset:
    """Read a directory written by :func:`save_dataset`."""
    path = Path(path)
    objects = pd.read_parquet(path / "objects.parquet")
    if "flags" in objects:
        objects["flags"] = objects["flags"].map(lambda v: list(v) if v is not None else [])
    lines = pd.read_parquet(path / "lines.parquet")
    spectra = pd.read_parquet(path / "spectra.parquet")
    params: dict[str, ModelParams] = {}
    with np.load(path / "model_params.npz", allow_pickle=False) as npz:
        grouped: dict[str, dict[str, np.ndarray]] = {}
        for key in npz.files:
            label, name = key.split("::", 1)
            grouped.setdefault(label, {})[name] = npz[key]
    for label, arrays in grouped.items():
        params[label] = ModelParams.from_arrays(arrays)
    meta = json.loads((path / "meta.json").read_text())
    return BulletDataset(objects, lines, spectra, params, meta)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def _safe_ylim(ax, lo: float, hi: float) -> None:
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        ax.set_ylim(lo, hi)


def plot_fit(ds: BulletDataset, target: TargetId, *, zoom_halfwidth: float = 80.0,
             lines_to_mark: Sequence[str] = ("Halpha", "NII_6548", "NII_6583", "SII_6716", "SII_6731")):
    """Diagnostic figure for one target.

    Panels: (1) full spectrum with the 1-sigma band, stellar/gas/total model, excluded
    pixels shaded and the sky-line strength; (2) zoom on H-alpha + [NII] + [SII] with dashed
    lines at ``line_wavelength_expected`` (from z_catalog), solid lines at the emission (gas)
    ``line_wavelength_fit`` (+-1 sigma band) and a dash-dot line at the stellar H-alpha
    position, 6564.61 x (1 + z_fit); (3) residuals / sigma.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    label = normalize_id(target)
    s = ds.spectra[ds.spectra["id_label"] == label]
    o = ds.objects[ds.objects["id_label"] == label].iloc[0]
    ln = ds.lines[ds.lines["id_label"] == label] if len(ds.lines) else ds.lines
    w = s["wavelength_obs_vac"].to_numpy()
    f, e = s["flux"].to_numpy(), s["flux_err"].to_numpy() * max(float(o.get("error_scale", 1) or 1), 1.0)
    model = s["flux_model"].to_numpy()
    excl = s["excluded_from_fit"].to_numpy(bool)

    fig = plt.figure(figsize=(13, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 2.2, 1.0], width_ratios=[2, 1])
    ax_full = fig.add_subplot(gs[0, :])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_sii = fig.add_subplot(gs[1, 1], sharey=ax_zoom)
    ax_res = fig.add_subplot(gs[2, :], sharex=ax_full)

    def shade(ax, xx):
        lo, hi = ax.get_ylim()
        ax.fill_between(xx, lo, hi, where=excl, color="0.85", step="mid", lw=0, label="excluded")
        ax.set_ylim(lo, hi)

    ax_full.fill_between(w, f - e, f + e, color="0.7", step="mid", lw=0, label="data ±1σ")
    ax_full.plot(w, f, color="k", lw=0.5, drawstyle="steps-mid", label="data")
    ax_full.plot(w, s["flux_model_stars"], color="tab:blue", lw=0.8, label="stars")
    ax_full.plot(w, model, color="tab:red", lw=0.9, label="total model")
    _safe_ylim(ax_full, np.nanpercentile(f, 0.5) * 0.9 - 0.1 * np.nanstd(f), np.nanpercentile(f, 99.7) * 1.15)
    shade(ax_full, w)
    sky_ax = ax_full.twinx()
    sky_ax.plot(w, s["sky_strength"], color="tab:purple", lw=0.4, alpha=0.6)
    sky_ax.set_ylabel("sky strength (var/median)", color="tab:purple")
    sky_ax.set_ylim(0, 25)
    ax_full.legend(loc="upper left", fontsize=8, ncol=5)
    ax_full.set_ylabel(r"$F_\lambda$ [1e-20 erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]")
    dv = o.get("dv_kms", np.nan)
    ax_full.set_title(f"{label}   z_catalog = {o['z_catalog']:.5f}   z_fit = {o['z_fit']:.5f} ± "
                      f"{o['z_fit_err']:.5f}   Δv = {dv:+.0f} km/s   flags: {', '.join(o['flags']) or 'none'}",
                      fontsize=10)

    z_fit = o["z_fit"] if np.isfinite(o["z_fit"]) else o["z_init"]
    for ax, centre_rest, half in ((ax_zoom, REST_WAVELENGTHS_VAC["Halpha"], zoom_halfwidth),
                                  (ax_sii, 6725.0, 40.0)):
        c = centre_rest * (1 + z_fit)
        m = np.abs(w - c) <= half
        ax.fill_between(w[m], (f - e)[m], (f + e)[m], color="0.7", step="mid", lw=0)
        ax.plot(w[m], f[m], color="k", lw=0.7, drawstyle="steps-mid")
        ax.plot(w[m], s["flux_model_stars"].to_numpy()[m], color="tab:blue", lw=0.9)
        ax.plot(w[m], model[m], color="tab:red", lw=1.1)
        ax.set_xlim(c - half, c + half)
        ax.set_xlabel("observed vacuum wavelength [Å]")
    lo = np.nanmin(np.where(np.abs(w - REST_WAVELENGTHS_VAC["Halpha"] * (1 + z_fit)) < zoom_halfwidth, f - e, np.nan))
    hi = np.nanmax(np.where(np.abs(w - REST_WAVELENGTHS_VAC["Halpha"] * (1 + z_fit)) < zoom_halfwidth, f + e, np.nan))
    _safe_ylim(ax_zoom, lo - 0.1 * (hi - lo), hi + 0.25 * (hi - lo))
    for ax in (ax_zoom, ax_sii):
        shade(ax, w)
    for _, row in ln[(ln["kind"] == "emission") & ln["line_name"].isin(lines_to_mark)].iterrows():
        ax = ax_sii if row["line_name"].startswith("SII") else ax_zoom
        ax.axvline(row["line_wavelength_expected_vac"], color="tab:green", ls="--", lw=0.9)
        if np.isfinite(row["line_wavelength_fit_vac"]):
            cf, ce = row["line_wavelength_fit_vac"], row["line_wavelength_fit_err"]
            ax.axvline(cf, color="tab:orange", lw=0.9)
            ax.axvspan(cf - ce, cf + ce, color="tab:orange", alpha=0.25, lw=0)
        ax.text(row["line_wavelength_expected_vac"], 0.97, row["line_name"] + (" ✓" if row["detected"] else ""),
                transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right", fontsize=7)
    stellar = ln[(ln["kind"] == "absorption") & (ln["line_name"] == "Halpha")]
    for _, row in stellar[np.isfinite(stellar["line_wavelength_fit_vac"])].iterrows():
        ax_zoom.axvline(row["line_wavelength_fit_vac"], color="tab:blue", ls="-.", lw=1.4)
        ax_zoom.text(row["line_wavelength_fit_vac"], 0.03, "Halpha stars (z_fit)", color="tab:blue",
                     transform=ax_zoom.get_xaxis_transform(), rotation=90, va="bottom", ha="right", fontsize=7)
    ax_zoom.set_title("Hα + [NII]: green dashed = expected (z_catalog), orange = gas fit ±1σ, "
                      "blue dash-dot = stellar Hα (z_fit)", fontsize=9)
    ax_sii.set_title("[SII]", fontsize=9)
    ax_zoom.set_ylabel(r"$F_\lambda$")

    with np.errstate(invalid="ignore", divide="ignore"):
        r = (f - model) / e
    ax_res.plot(w, r, color="k", lw=0.4, drawstyle="steps-mid")
    ax_res.axhline(0, color="tab:red", lw=0.8)
    ax_res.set_ylim(-6, 6)
    shade(ax_res, w)
    ax_res.set_ylabel("(data − model)/σ")
    ax_res.set_xlabel("observed vacuum wavelength [Å]")
    return fig
