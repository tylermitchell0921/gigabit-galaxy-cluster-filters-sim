"""export_sdss_clusters.py - a training pool of galaxies that sit inside rich clusters, from SDSS spectra.
Run from the repo root, after export_desi_clusters.py:   python3 data_scripts/export_sdss_clusters.py
Output: data/sdss_clusters_training.npz, in the same format as data/sdss_training.npz (spectra.load_sdss(path) reads it),
        and data/sdss_clusters_list.csv (the clusters and how many SDSS galaxies each gave).

The SDSS counterpart of export_desi_clusters.py, with the same clusters and the same member rule, so the two pools differ only
in which survey took the spectra:
  clusters : the ones in data/desi_clusters_list.csv (a random sample of rich redMaPPer clusters; see export_desi_clusters.py)
  members  : SDSS galaxies with a reliable redshift within RADIUS_MPC of the cluster centre and MAX_DV_KMS of its redshift
             (the values in export_desi_clusters.py), at most N_PER_CLUSTER per cluster, drawn at random (fixed seed)
  spectra  : SDSS best-fit model spectra from data.sdss.org, as in export_sdss.py; original-survey and BOSS spectra both
             (address rule from export_binned_sample.py)
The search follows export_sdss.py's (SkyServer SQL through astroquery), ten clusters per query."""
import os
import sys
import time
from io import StringIO
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from export_sdss import to_rest_grid, REST_GRID_NM, DR
from export_binned_sample import spectrum_url
from export_desi import brightness
from export_desi_clusters import radius_deg, MAX_DV_KMS, N_PER_CLUSTER, SEED, C_KMS, LIST_PATH as CLUSTER_LIST

OUT_PATH = os.path.join(REPO, "data", "sdss_clusters_training.npz")
LIST_PATH = os.path.join(REPO, "data", "sdss_clusters_list.csv")
QUERY_CACHE = os.path.join(REPO, "data", "cache", "sdss_clusters_query.csv")     # delete to search again
PER_QUERY = 10                 # clusters per SQL query
WORKERS = 6                    # parallel downloads
TRIES = 3


def run_sql(sql, tries=6):
    """One SkyServer query -> DataFrame (empty if nothing found). Retries, because SkyServer often answers with an error page."""
    from astroquery.sdss import SDSS
    for k in range(tries):
        text = SDSS.query_sql_async(sql, data_release=DR, cache=False).text
        if "No objects have been found" in text or "No rows" in text:
            return pd.DataFrame()
        if not text.lstrip().startswith("<"):
            try:
                return pd.read_csv(StringIO(text), comment="#", dtype={"specObjID": str, "run2d": str})
            except Exception as e:
                print(f"    attempt {k + 1}: {type(e).__name__}: {e}")
        else:
            print(f"    attempt {k + 1}: server error page")
        time.sleep(2 ** min(k, 4))
    raise RuntimeError("SDSS query kept failing")


def search(cl):
    """Every SDSS galaxy spectrum in a box around each cluster (cut to a circle later)."""
    if os.path.exists(QUERY_CACHE):
        return pd.read_csv(QUERY_CACHE, dtype={"specObjID": str, "run2d": str})
    parts = []
    for k in range(0, len(cl), PER_QUERY):
        boxes = []
        for _, c in cl.iloc[k:k + PER_QUERY].iterrows():
            r, dz = radius_deg(c["z"]), MAX_DV_KMS / C_KMS * (1 + c["z"])
            dra = r / np.cos(np.radians(c["dec"]))
            boxes.append(f"(ra BETWEEN {c['ra'] - dra:.5f} AND {c['ra'] + dra:.5f} AND dec BETWEEN {c['dec'] - r:.5f} AND {c['dec'] + r:.5f} "
                         f"AND z BETWEEN {c['z'] - dz:.5f} AND {c['z'] + dz:.5f})")
        sql = ("SELECT specObjID, plate, mjd, fiberID, run2d, ra, dec, z FROM SpecObj "
               "WHERE sciencePrimary = 1 AND zWarning = 0 AND class = 'GALAXY' AND (" + " OR ".join(boxes) + ")")
        got = run_sql(sql)
        parts.append(got)
        print(f"  searched {min(k + PER_QUERY, len(cl))} of {len(cl)} clusters; {sum(len(p) for p in parts)} galaxies so far", flush=True)
        time.sleep(1.5)                                                      # SkyServer allows 60 queries a minute
    found = pd.concat([p for p in parts if len(p)], ignore_index=True).drop_duplicates("specObjID") if any(len(p) for p in parts) else pd.DataFrame()
    if len(found):
        os.makedirs(os.path.dirname(QUERY_CACHE), exist_ok=True)
        found.to_csv(QUERY_CACHE, index=False)
    return found


def assign(cl, found):
    """Members of each cluster: inside the circle and the velocity window; at most N_PER_CLUSTER, drawn at random.
    Returns (table of the galaxies taken, with a 'cluster' column; list of (found, taken) per cluster)."""
    rng = np.random.default_rng(SEED)
    taken, counts, used = [], [], set()                                    # (the cluster's redshift is kept with each galaxy)
    for _, c in cl.iterrows():
        if not len(found):
            counts.append((0, 0))
            continue
        r, dz = radius_deg(c["z"]), MAX_DV_KMS / C_KMS * (1 + c["z"])
        sep = np.hypot((found["ra"] - c["ra"]) * np.cos(np.radians(c["dec"])), found["dec"] - c["dec"])
        inside = found[(sep <= r) & (np.abs(found["z"] - c["z"]) <= dz) & ~found["specObjID"].isin(used)]
        take = inside if len(inside) <= N_PER_CLUSTER else inside.iloc[np.sort(rng.choice(len(inside), size=N_PER_CLUSTER, replace=False))]
        used.update(take["specObjID"])
        taken.append(take.assign(cluster=str(c["name"]), cluster_z=float(c["z"])))
        counts.append((len(inside), len(take)))
    return (pd.concat(taken, ignore_index=True) if taken else pd.DataFrame()), counts


def candidate_urls(plate, mjd, fiber, run2d):
    """Addresses to try for one spectrum, most likely first. Original-survey spectra have one address (it worked on Dec 19).
    BOSS/eBOSS spectra: the address from export_binned_sample.py failed for all 365 on Dec 19, so several are tried."""
    run2d = str(run2d).strip()
    first = spectrum_url(plate, mjd, fiber, run2d)
    if run2d.isdigit():
        return [first]
    p, name = f"{int(plate):04d}", f"spec-{int(plate):04d}-{int(mjd)}-{int(fiber):04d}.fits"
    sas = "https://data.sdss.org/sas"
    return [first,
            f"https://dr17.sdss.org/optical/spectrum/view/data/format=fits/spec=lite?plateid={int(plate)}&mjd={int(mjd)}&fiberid={int(fiber)}",
            f"{sas}/dr17/eboss/spectro/redux/{run2d}/spectra/full/{p}/{name}",
            f"{sas}/dr17/eboss/spectro/redux/v5_13_2/spectra/lite/{p}/{name}",
            f"{sas}/dr16/eboss/spectro/redux/v5_13_0/spectra/lite/{p}/{name}",
            f"{sas}/dr12/boss/spectro/redux/v5_7_0/spectra/lite/{p}/{name}",
            f"{sas}/dr12/boss/spectro/redux/v5_7_2/spectra/lite/{p}/{name}"]


PROBLEMS = {}      # address pattern -> first error seen there (shown at the end)
WORKED = {}        # address pattern -> number of spectra it delivered


def _pattern(url, row):
    return url.replace(f"{int(row['plate']):04d}", "PLATE").replace(str(int(row["mjd"])), "MJD").replace(f"{int(row['fiberID']):04d}", "FIBER").replace(
        f"plateid={int(row['plate'])}", "plateid=PLATE").replace(f"fiberid={int(row['fiberID'])}", "fiberid=FIBER")


def get_model(row):
    """Observed wavelength [A, vacuum] and best-fit model flux of one spectrum, or None if no address worked."""
    from astropy.io import fits
    for url in candidate_urls(row["plate"], row["mjd"], row["fiberID"], row["run2d"]):
        key = _pattern(url, row)
        for k in range(TRIES):
            try:
                with fits.open(url, cache=True) as hdul:
                    d = hdul[1].data
                    out = {"wave": 10 ** d["loglam"], "model": d["model"].copy()}
                WORKED[key] = WORKED.get(key, 0) + 1
                return out
            except Exception as e:
                PROBLEMS.setdefault(key, f"{type(e).__name__}: {str(e)[:120]}  (run2d {row['run2d']}, e.g. {url})")
                if "404" in str(e) or "Not Found" in str(e) or "403" in str(e):
                    break                                                    # the file is not at this address: try the next one
                time.sleep(1 + k)
    return None


def main():
    if not os.path.exists(CLUSTER_LIST):
        sys.exit(f"{CLUSTER_LIST} not found: run data_scripts/export_desi_clusters.py first (it writes the list of clusters)")
    cl = pd.read_csv(CLUSTER_LIST)[["name", "ra", "dec", "z", "richness"]]
    print(f"{len(cl)} clusters from {os.path.basename(CLUSTER_LIST)}")
    members, counts = assign(cl, search(cl))
    cl["sdss_galaxies"], cl["taken"] = [a for a, _ in counts], [b for _, b in counts]
    cl.to_csv(LIST_PATH, index=False)
    print(f"{int((cl['sdss_galaxies'] > 0).sum())} of {len(cl)} clusters have SDSS galaxies; {len(members)} galaxies to download "
          f"(median {cl['sdss_galaxies'].median():.0f} per cluster, most {cl['sdss_galaxies'].max()})")
    if not len(members):
        sys.exit("no galaxies found: nothing saved")
    n_boss = int((~members["run2d"].astype(str).str.strip().str.isdigit()).sum())
    print(f"  {len(members) - n_boss} from the original survey, {n_boss} from BOSS/eBOSS")
    rows = [r for _, r in members.iterrows()]
    ids, zs, flux, names, cz, n_fail, n_short = [], [], [], [], [], 0, 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for k, (row, spec) in enumerate(zip(rows, pool.map(get_model, rows)), 1):
            if spec is None:
                n_fail += 1
            else:
                f = to_rest_grid(spec, float(row["z"]))
                if np.isfinite(f).mean() < 0.9 or not np.nanmedian(f) > 0:
                    n_short += 1
                else:
                    ids.append(str(row["specObjID"])); zs.append(float(row["z"])); flux.append(f.astype(np.float32)); names.append(row["cluster"]); cz.append(float(row["cluster_z"]))
            if k % 100 == 0:
                print(f"  downloaded {k} of {len(rows)}", flush=True)
    print("addresses that delivered spectra:")
    for key, n in sorted(WORKED.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {key}")
    if n_fail or len(WORKED) > 1:
        print("addresses that failed (first error at each):")
        for key, err in PROBLEMS.items():
            if key not in WORKED:
                print(f"  {err}")
    if not ids:
        sys.exit(f"no spectrum could be used ({n_fail} failed downloads, {n_short} with short coverage)")
    flux = np.array(flux)
    np.savez_compressed(OUT_PATH, ids=np.array(ids), z=np.array(zs), rest_nm=REST_GRID_NM, flux=flux, halpha_snr=np.full(len(ids), np.nan),
                        cluster=np.array(names), cluster_z=np.array(cz), flux_unit="1e-17 erg/s/cm^2/A, observed frame, SDSS best-fit model", wavelength="vacuum, rest frame, nm")
    b = brightness(REST_GRID_NM, flux)
    print(f"saved {len(ids)} galaxies from {len(set(names))} clusters -> {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB); "
          f"dropped {n_fail} failed downloads, {n_short} with short coverage; list of clusters in {LIST_PATH}")
    print(f"brightness (mean flux, rest 480-600 nm, 1e-17 erg/s/cm^2/A): 10th/50th/90th percentile {np.percentile(b, 10):.2f} / {np.median(b):.2f} / {np.percentile(b, 90):.2f}")


if __name__ == "__main__":
    main()
