"""export_desi.py - save a training set of DESI galaxy spectra, in the same format as data/sdss_training.npz.
Run from the repo root:   pip install sparclclient
                          python3 data_scripts/export_desi.py            (a few minutes)
Output: data/desi_training.npz  (rest-frame model spectra on the same grid as export_sdss.py, so spectra.load_sdss(path) reads it)

Why: SDSS only took spectra of the brightest galaxies at the Bullet's redshift. DESI's Bright Galaxy Survey goes fainter, so its
galaxies are closer to ordinary cluster members. Same selection as export_sdss.py: galaxies with a reliable redshift in Z_MIN-Z_MAX.
Spectra come from NOIRLab's SPARCL service (public, no account). The best-fit model spectrum is saved, as for SDSS.
DESI flux is in 1e-17 erg/s/cm^2/A, the same unit as SDSS, through a 1.5 arcsec fibre (SDSS: 2 or 3 arcsec).
"""
import os
import sys
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(REPO, "data", "desi_training.npz")
RELEASE = "DESI-DR1"
N_QUERY = 1200                                   # same as export_sdss.py
Z_MIN, Z_MAX = 0.295, 0.297                      # same as export_sdss.py (the Bullet's redshift +- 0.001)
REST_GRID_NM = np.arange(360.0, 700.0, 0.05)     # same as export_sdss.py
CHUNK = 100                                      # spectra per request
BRIGHTNESS_WINDOW_NM = (480.0, 600.0)            # as sim_package/spectra.py, for the printed comparison only


def fetch():
    """Records from SPARCL: each has wavelength [A, observed, vacuum], flux, model, redshift."""
    from sparcl.client import SparclClient
    client = SparclClient()
    found = client.find(outfields=["sparcl_id", "specid", "redshift", "redshift_warning"],
                        constraints={"data_release": [RELEASE], "spectype": ["GALAXY"], "redshift": [Z_MIN, Z_MAX]},
                        limit=3 * N_QUERY)
    good = [r for r in found.records if int(getattr(r, "redshift_warning", 0) or 0) == 0]
    print(f"{len(found.records)} {RELEASE} galaxies at z {Z_MIN} to {Z_MAX}; {len(good)} with no redshift warning; taking the first {min(N_QUERY, len(good))}")
    ids = [r.sparcl_id for r in good[:N_QUERY]]
    records = []
    for k in range(0, len(ids), CHUNK):
        got = client.retrieve(uuid_list=ids[k:k + CHUNK], dataset_list=[RELEASE], limit=CHUNK,
                              include=["sparcl_id", "specid", "redshift", "wavelength", "flux", "model"])
        records += list(got.records)
        print(f"  downloaded {len(records)} of {len(ids)}", flush=True)
    return records


def to_rest_grid(wave_A, model, z, grid_nm=REST_GRID_NM):
    """Model spectrum on the common rest-frame grid (as export_sdss.to_rest_grid). NaN where there is no data."""
    wave_rest_nm = np.asarray(wave_A, float) / 10.0 / (1.0 + z)
    model = np.asarray(model, float)
    good = np.isfinite(model) & np.isfinite(wave_rest_nm) & (model != 0)
    if good.sum() < 100:
        return np.full(len(grid_nm), np.nan)
    order = np.argsort(wave_rest_nm[good])
    return np.interp(grid_nm, wave_rest_nm[good][order], model[good][order], left=np.nan, right=np.nan)


def build(records):
    """(ids, z, flux on the grid) for the records that cover the grid and are not repeats of the same object."""
    ids, zs, flux, seen, n_short, n_nomodel = [], [], [], set(), 0, 0
    for r in records:
        key = str(getattr(r, "specid", None) or r.sparcl_id)
        if key in seen:
            continue
        model = getattr(r, "model", None)
        if model is None:
            n_nomodel += 1
            continue
        f = to_rest_grid(r.wavelength, model, float(r.redshift))
        if np.isfinite(f).mean() < 0.9 or np.nanmedian(f) <= 0:      # must cover (almost) the whole grid, as export_sdss.py
            n_short += 1
            continue
        seen.add(key); ids.append(key); zs.append(float(r.redshift)); flux.append(f.astype(np.float32))
    print(f"kept {len(ids)}; dropped {n_short} with short coverage or no light, {n_nomodel} without a model spectrum")
    return np.array(ids), np.array(zs), np.array(flux)


def brightness(grid, flux):
    lo, hi = BRIGHTNESS_WINDOW_NM
    return np.nanmean(flux[:, (grid > lo) & (grid < hi)], axis=1)


def main():
    ids, zs, flux = build(fetch())
    if not len(ids):
        sys.exit("nothing to save")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(OUT_PATH, ids=ids, z=zs, rest_nm=REST_GRID_NM, flux=flux, halpha_snr=np.full(len(ids), np.nan),
                        flux_unit=f"1e-17 erg/s/cm^2/A, observed frame, {RELEASE} best-fit model (1.5 arcsec fibre)", wavelength="vacuum, rest frame, nm")
    print(f"saved {OUT_PATH}  ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB)")
    b = brightness(REST_GRID_NM, flux)
    print(f"brightness (mean flux, rest 480-600 nm, 1e-17 erg/s/cm^2/A): DESI 10th/50th/90th percentile {np.percentile(b, 10):.2f} / {np.median(b):.2f} / {np.percentile(b, 90):.2f}")
    sdss_path = os.path.join(REPO, "data", "sdss_training.npz")
    if os.path.exists(sdss_path):
        s = np.load(sdss_path)
        bs = brightness(s["rest_nm"], s["flux"])
        print(f"                                                             SDSS 10th/50th/90th percentile {np.percentile(bs, 10):.2f} / {np.median(bs):.2f} / {np.percentile(bs, 90):.2f}")


if __name__ == "__main__":
    main()
