"""export_sdss.py - save a training set of SDSS galaxy spectra for the filter optimizer.
Run from the repo root:   python3 data_scripts/export_sdss.py
Output: data/sdss_training.npz  (rest-frame model spectra on one common wavelength grid)

Why: the optimizer should design filters from spectra that are NOT the target cluster's own. This saves EVERY
galaxy from the query, passive and star-forming alike. The mix used for a given cluster (its fraction of Halpha
emitters) is chosen later, in sim_package (spectra.mix_population), so the same file serves any cluster.

Download and query code follow Kate's get_spectrum and get_galaxies (second_pass.py / second_pass_while.py);
the same URLs are used, so spectra already downloaded are read from the astropy cache.
"""
import os
import sys
import time
from io import StringIO
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(REPO, "data", "sdss_training.npz")
QUERY_CACHE = os.path.join(REPO, "data", "sdss_training_query.csv")     # delete this file if you change QUERY

DR = 18                       # same data release as second_pass_while.py
N_QUERY = 1200                 # galaxies to ask for; about 1-2 s each to download the first time
Z_MIN, Z_MAX = 0.295, 0.297     # the Bullet's redshift (0.296) +- 0.001; other clusters: export_sdss_cluster.py
REST_GRID_NM = np.arange(360.0, 700.0, 0.05)     # common rest-frame grid [nm, vacuum]; covers all six lines

QUERY = (
    f"SELECT TOP {N_QUERY} specObjID, plate, mjd, fiberID, run2d, ra, dec, z, zWarning, class "
    "FROM SpecObj "
    f"WHERE z BETWEEN {Z_MIN} AND {Z_MAX} "
    "AND sciencePrimary = 1 "
    "AND zWarning = 0 "
    "AND class = 'GALAXY' "
    "ORDER BY specObjID"
)


def get_galaxies(query=QUERY, dr=DR, tries=8):
    """Table of galaxies from SkyServer (retries, because SkyServer often returns an error page). Cached to QUERY_CACHE."""
    if os.path.exists(QUERY_CACHE):
        return pd.read_csv(QUERY_CACHE)
    from astroquery.sdss import SDSS
    for k in range(tries):
        text = SDSS.query_sql_async(query, data_release=dr, cache=False).text
        if text.lstrip().startswith("<"):
            print(f"attempt {k + 1}: server error page")
        else:
            try:
                df = pd.read_csv(StringIO(text), comment="#")
                if len(df) < 20:
                    raise ValueError(f"only {len(df)} rows")
                os.makedirs(os.path.dirname(QUERY_CACHE), exist_ok=True)
                df.to_csv(QUERY_CACHE, index=False)
                return df
            except Exception as e:
                print(f"attempt {k + 1}: {type(e).__name__}: {e}")
        time.sleep(2 ** min(k, 4))
    raise RuntimeError("SDSS query kept failing; try again later, or save the query result by hand to " + QUERY_CACHE)


def get_spectrum(plate, mjd, fiberID, run2d):
    """One SDSS spectrum from data.sdss.org: observed wavelength [A, vacuum], best-fit model flux, Halpha line fit."""
    from astropy.io import fits
    url = (f"https://data.sdss.org/sas/dr17/sdss/spectro/redux/{int(run2d)}/spectra/"
           f"{int(plate):04d}/spec-{int(plate):04d}-{int(mjd)}-{int(fiberID):04d}.fits")
    with fits.open(url, cache=True) as hdul:
        d = hdul[1].data
        out = {"wave": 10 ** d["loglam"], "model": d["model"].copy()}
        lines = hdul[3].data
        names = [n.decode().strip() if isinstance(n, bytes) else str(n).strip() for n in lines["LINENAME"]]
        if "H_alpha" in names:
            i = names.index("H_alpha")
            out["ha_area"], out["ha_area_err"] = float(lines["LINEAREA"][i]), float(lines["LINEAREA_ERR"][i])
        else:
            out["ha_area"], out["ha_area_err"] = np.nan, np.nan
    return out


def halpha_snr(spec):
    """Significance of SDSS's Halpha emission-line fit (LINEAREA / LINEAREA_ERR; is_emitter in second_pass cuts this at 10).
    Saved for reference only: the sim classifies emitters itself, from the spectrum, the same way for every data set."""
    err = spec["ha_area_err"]
    return float(spec["ha_area"] / err) if np.isfinite(err) and err > 0 else np.nan


def to_rest_grid(spec, z, grid_nm=REST_GRID_NM):
    """Model spectrum on the common rest-frame grid. NaN where the spectrum has no data. Flux stays in SDSS units, as observed."""
    wave_rest_nm = np.asarray(spec["wave"], float) / 10.0 / (1.0 + z)
    model = np.asarray(spec["model"], float)
    good = np.isfinite(model) & np.isfinite(wave_rest_nm) & (model != 0)       # SDSS sets the model to 0 where it has no data
    if good.sum() < 100:
        return np.full(len(grid_nm), np.nan)
    return np.interp(grid_nm, wave_rest_nm[good], model[good], left=np.nan, right=np.nan)


def main():
    df = get_galaxies()
    print(f"{len(df)} galaxies from the query (z {Z_MIN} to {Z_MAX})")
    ids, zs, flux, ha, n_fail, n_short = [], [], [], [], 0, 0
    for i, row in df.iterrows():
        try:
            spec = get_spectrum(row["plate"], row["mjd"], row["fiberID"], row["run2d"])
        except Exception as e:
            n_fail += 1
            print(f"  galaxy {i}: download failed ({type(e).__name__})")
            continue
        f = to_rest_grid(spec, float(row["z"]))
        if np.isfinite(f).mean() < 0.9:                     # must cover (almost) the whole grid
            n_short += 1
            continue
        ids.append(str(row["specObjID"])); zs.append(float(row["z"])); flux.append(f.astype(np.float32)); ha.append(halpha_snr(spec))
        if len(ids) % 25 == 0:
            print(f"  kept {len(ids)} so far (of {i + 1} looked at)", flush=True)
    print(f"kept {len(ids)}; dropped {n_short} with short coverage, {n_fail} failed downloads")
    print(f"of those kept, {int(np.sum(np.array(ha) > 10))} have SDSS Halpha emission above 10 sigma (not dropped, just counted)")
    if not ids:
        sys.exit("nothing to save")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(OUT_PATH, ids=np.array(ids), z=np.array(zs), rest_nm=REST_GRID_NM, flux=np.array(flux), halpha_snr=np.array(ha),
                        flux_unit="1e-17 erg/s/cm^2/A, observed frame, SDSS best-fit model", wavelength="vacuum, rest frame, nm")
    print(f"saved {OUT_PATH}  ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()