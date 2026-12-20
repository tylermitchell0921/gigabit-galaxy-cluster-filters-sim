"""export_binned_sample.py - save the spectra of the galaxies in one of Kate's binned samples.
Run from the repo root:
    python3 data_scripts/export_binned_sample.py            Halpha sample: halpha_strength_sample.csv -> data/sdss_halpha_sample.npz
    python3 data_scripts/export_binned_sample.py cahk       Ca H+K sample: cahk_binned_galaxies.csv  -> data/sdss_cahk_sample.npz
Output: same layout as data/sdss_training.npz, plus each galaxy's strength bin and the line's flux, error and EW from the CSV.

Each CSV lists SDSS galaxies (z 0.295-0.297) with Kate's strength bin in its "strength" column. 96 of them are
BOSS spectra (run2d v5_13_2), which live in a different folder on the SDSS server from the original-survey spectra
(run2d 26); export_sdss.py only handles the original survey, so this script builds the URL for both.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_sdss import to_rest_grid, REST_GRID_NM          # same rest-frame grid as the training file

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLES = {                                                  # name -> (Kate's CSV, output file, column prefix of the line measurements)
    "halpha": ("halpha_strength_sample.csv", "sdss_halpha_sample.npz", "ha"),
    "cahk":   ("cahk_binned_galaxies.csv",   "sdss_cahk_sample.npz",   "cahk"),
}


def spectrum_url(plate, mjd, fiber, run2d):
    """Where SDSS DR17 keeps one spectrum. Original survey (run2d 26, 103, 104): sdss/ folder.
    BOSS and eBOSS (run2d like v5_13_2): eboss/ folder, 'lite' files (the coadded spectrum and line fits, no single exposures)."""
    run2d = str(run2d).strip()
    name = f"spec-{int(plate):04d}-{int(mjd)}-{int(fiber):04d}.fits"
    if run2d.isdigit():
        return f"https://data.sdss.org/sas/dr17/sdss/spectro/redux/{run2d}/spectra/{int(plate):04d}/{name}"
    return f"https://data.sdss.org/sas/dr17/eboss/spectro/redux/{run2d}/spectra/lite/{int(plate):04d}/{name}"


def get_spectrum(plate, mjd, fiber, run2d):
    """Observed wavelength [A, vacuum] and SDSS best-fit model flux."""
    from astropy.io import fits
    with fits.open(spectrum_url(plate, mjd, fiber, run2d), cache=True) as hdul:
        d = hdul[1].data
        return {"wave": 10 ** d["loglam"], "model": d["model"].copy()}


def main(sample="halpha"):
    csv_name, out_name, prefix = SAMPLES[sample]
    csv_path = os.path.join(REPO, "Phase1_baseline", csv_name)
    out_path = os.path.join(REPO, "data", out_name)
    df = pd.read_csv(csv_path, dtype={"specObjID": str, "run2d": str})
    print(f"{len(df)} galaxies in {csv_name}")
    keep, flux, n_fail, n_short = [], [], 0, 0
    for i, row in df.iterrows():
        try:
            spec = get_spectrum(row["plate"], row["mjd"], row["fiberID"], row["run2d"])
        except Exception as e:
            n_fail += 1
            print(f"  {row['specObjID']} (run2d {row['run2d']}): download failed ({type(e).__name__}: {e})")
            continue
        f = to_rest_grid(spec, float(row["z"]))
        if np.isfinite(f).mean() < 0.9:                     # same coverage rule as export_sdss.py
            n_short += 1
            continue
        keep.append(i); flux.append(f.astype(np.float32))
        if len(keep) % 25 == 0:
            print(f"  kept {len(keep)} so far (of {i + 1} looked at)", flush=True)
    kept = df.loc[keep]
    print(f"kept {len(kept)}; dropped {n_short} with short coverage, {n_fail} failed downloads")
    print("galaxies per strength bin:", kept["strength"].value_counts().to_dict())
    if kept.empty:
        sys.exit("nothing to save")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, ids=kept["specObjID"].to_numpy(str), z=kept["z"].to_numpy(float), rest_nm=REST_GRID_NM,
                        flux=np.array(flux), strength=kept["strength"].to_numpy(str),
                        line_flux=kept[f"{prefix}_flux"].to_numpy(float), line_ew=kept[f"{prefix}_ew"].to_numpy(float),
                        line_snr=(kept[f"{prefix}_flux"] / kept[f"{prefix}_flux_err"]).to_numpy(float),
                        flux_unit="1e-17 erg/s/cm^2/A, observed frame, SDSS best-fit model", wavelength="vacuum, rest frame, nm")
    print(f"saved {out_path}  ({os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "halpha")