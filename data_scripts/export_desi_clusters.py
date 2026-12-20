"""export_desi_clusters.py - a training pool of galaxies that sit inside rich clusters, from DESI spectra.
Run from the repo root:   python3 data_scripts/export_desi_clusters.py           (needs sparclclient and astroquery)
Output: data/desi_clusters_training.npz, in the same format as data/sdss_training.npz (spectra.load_sdss(path) reads it),
        and data/desi_clusters_list.csv (the clusters used and how many galaxies each gave).

Why: the training galaxies should be like cluster members, and should come from many clusters so no single one dominates.
The pool is not tied to one target. The sim uses every spectrum in the rest frame and places it at the target cluster's
redshifts, so the pool only has to represent cluster galaxies in general.
How: 1. Clusters: a random sample (fixed seed) of MAX_CLUSTERS clusters from the redMaPPer catalogue of SDSS clusters
        (Rykoff et al. 2014, 2016; CDS J/ApJ/785/104 or J/ApJS/224/1), among those with richness of at least MIN_RICHNESS and
        redshift Z_MIN to Z_MAX. Being random, the sample has the catalogue's own mix of redshift and richness; that mix is
        printed and saved in the list of clusters.
     2. Members: every DESI galaxy with a reliable redshift within RADIUS_MPC of the cluster centre on the sky and within
        MAX_DV_KMS of its redshift. At most N_PER_CLUSTER per cluster, drawn at random (fixed seed).
     3. Spectra: DESI best-fit model spectra from NOIRLab's SPARCL service, as in export_desi.py.
These are spectroscopic members by position and velocity; a few will be galaxies in front of or behind the cluster.
If the catalogue's column names are not the expected ones the script prints them and stops."""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from export_desi import to_rest_grid, REST_GRID_NM, RELEASE, CHUNK, brightness

OUT_PATH = os.path.join(REPO, "data", "desi_clusters_training.npz")
LIST_PATH = os.path.join(REPO, "data", "desi_clusters_list.csv")
Z_MIN, Z_MAX = 0.08, 0.47                   # Z_MIN: where the catalogue starts. Z_MAX: DESI spectra end at 980 nm, so Halpha (needed to tell
                                            # emitters from the rest) is only covered up to z = 0.47
MIN_RICHNESS = 40.0                         # redMaPPer richness (lambda); about 40 and up are massive clusters, the kind the project targets
MAX_CLUSTERS = 150                          # size of the random sample of clusters
RADIUS_MPC = 1.5                            # projected radius for members
MAX_DV_KMS = 3000.0                         # velocity window either side of the cluster redshift
N_PER_CLUSTER = 30                          # most galaxies taken from one cluster
SEED = 0
C_KMS = 299792.458


def first_column(table, names):
    for n in names:
        if n in table.columns:
            return n
    sys.exit(f"the cluster catalogue has no column named any of {names}. Its columns are:\n{list(table.columns)}")


CACHE_DIR = os.path.join(REPO, "data", "cache", "redmapper")
CDS_FOLDERS = ["https://cdsarc.cds.unistra.fr/ftp/J/ApJ/785/104/", "https://cdsarc.u-strasbg.fr/ftp/cats/J_ApJ/785/104/",
               "https://cdsarc.cds.unistra.fr/ftp/cats/J/ApJ/785/104/"]          # the same two files, three addresses
TABLES = ["J/ApJS/224/1/cat_dr8", "J/ApJ/785/104/table1"]                        # redMaPPer SDSS DR8 cluster catalogue: v6.3 (2016), v5.2 (2014)
VIZIER_HOSTS = ["vizier.cfa.harvard.edu", "vizier.iucaa.in", "vizier.nao.ac.jp", "vizier.cds.unistra.fr"]   # copies of VizieR; the CDS one (last) was failing on Dec 19
AUTHORS_FILE = "http://risa.stanford.edu/redmapper/v6.3/redmapper_dr8_public_v6.3_catalog.fits.gz"          # the catalogue authors' own copy


def _from_files():
    """The catalogue from the CDS files ReadMe + table1.dat(.gz) in data/cache/redmapper/ (downloaded here if missing)."""
    import gzip
    import requests
    from astropy.io import ascii
    os.makedirs(CACHE_DIR, exist_ok=True)
    readme, table, packed = (os.path.join(CACHE_DIR, n) for n in ("ReadMe", "table1.dat", "table1.dat.gz"))
    if not os.path.exists(readme) or not (os.path.exists(table) or os.path.exists(packed)):
        last = None
        for folder in CDS_FOLDERS:
            try:
                for name, dest in (("ReadMe", readme), ("table1.dat.gz", packed)):
                    r = requests.get(folder + name, timeout=120)
                    r.raise_for_status()
                    with open(dest, "wb") as f:
                        f.write(r.content)
                break
            except Exception as e:
                last = e
        else:
            raise RuntimeError(f"none of the CDS addresses worked ({type(last).__name__}: {last})")
    if not os.path.exists(table):
        with gzip.open(packed, "rb") as f, open(table, "wb") as g:
            g.write(f.read())
    return ascii.read(table, readme=readme, format="cds").to_pandas()


def _from_authors():
    """The catalogue from the FITS file on the authors' site (columns NAME, RA, DEC, Z_LAMBDA, LAMBDA, Z_SPEC)."""
    import requests
    from astropy.table import Table
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, os.path.basename(AUTHORS_FILE))
    if not os.path.exists(path):
        r = requests.get(AUTHORS_FILE, timeout=120)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    t = Table.read(path, hdu=1)
    return t[[n for n in t.colnames if len(t[n].shape) <= 1]].to_pandas()


def _from_tsv(name, host="vizier.cds.unistra.fr"):
    """The catalogue from the plain-text interface of one copy of VizieR."""
    import requests
    from io import StringIO
    r = requests.get(f"https://{host}/viz-bin/asu-tsv", params={"-source": name, "-out.max": "unlimited", "-out.all": ""}, timeout=120)
    r.raise_for_status()
    lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
    if len(lines) < 100:
        raise RuntimeError("the answer holds no table")
    return pd.read_csv(StringIO("\n".join([lines[0]] + lines[3:])), sep="\t", na_values=["", " "], skipinitialspace=True)


def _from_tap(name):
    import pyvo
    return pyvo.dal.TAPService("https://tapvizier.cds.unistra.fr/TAPVizieR/tap").search(f'SELECT * FROM "{name}"', maxrec=100000).to_table().to_pandas()


def _from_astroquery(name, host="vizier.cds.unistra.fr"):
    from astroquery.vizier import Vizier
    return Vizier(columns=["**"], row_limit=-1, vizier_server=host).get_catalogs(name)[0].to_pandas()


def catalogue():
    """The redMaPPer cluster catalogue as a DataFrame. Tries, in turn: files already in data/cache/redmapper/ or downloaded from
    the CDS, VizieR's plain-text interface, VizieR's TAP service, astroquery. The first that works is kept in data/cache/redmapper/clusters.csv."""
    saved = os.path.join(CACHE_DIR, "clusters.csv")
    if os.path.exists(saved):
        return pd.read_csv(saved)
    if os.path.exists(os.path.join(CACHE_DIR, os.path.basename(AUTHORS_FILE))):        # put there by hand
        return _from_authors()
    ways = [(f"VizieR text at {host}, {name}", (lambda n, h: lambda: _from_tsv(n, h))(name, host)) for host in VIZIER_HOSTS[:-1] for name in TABLES]
    ways += [("the authors' file", _from_authors)]
    ways += [(f"astroquery at {host}, {name}", (lambda n, h: lambda: _from_astroquery(n, h))(name, host)) for host in VIZIER_HOSTS[:2] for name in TABLES[:1]]
    ways += [("CDS files", _from_files), (f"VizieR text at {VIZIER_HOSTS[-1]}", lambda: _from_tsv(TABLES[0], VIZIER_HOSTS[-1])), ("VizieR TAP", lambda: _from_tap(TABLES[0]))]
    for label, way in ways:
        try:
            table = way()
            if len(table) < 1000:
                raise RuntimeError(f"only {len(table)} rows")
            print(f"cluster catalogue from: {label} ({len(table)} clusters)")
            os.makedirs(CACHE_DIR, exist_ok=True)
            table.to_csv(saved, index=False)
            return table
        except Exception as e:
            print(f"  {label}: did not work ({type(e).__name__}: {str(e)[:150]})")
    sys.exit("\nThe cluster catalogue could not be downloaded from any site. By hand, either of:\n"
             f"  - open  http://risa.stanford.edu/redmapper/  in a browser and download  {os.path.basename(AUTHORS_FILE)}  into  {CACHE_DIR}\n"
             f"  - open  https://cdsarc.cds.unistra.fr/viz-bin/cat/J/ApJ/785/104  and download 'ReadMe' and 'table1.dat.gz' into  {CACHE_DIR}\n"
             "then run this again.")


def clusters():
    """Rich redMaPPer clusters near the Bullet's redshift: DataFrame name, ra, dec, z, richness."""
    table = catalogue()
    ra, dec = first_column(table, ["RAJ2000", "_RAJ2000", "RAdeg", "RA_ICRS", "RA", "_RA"]), first_column(table, ["DEJ2000", "_DEJ2000", "DEdeg", "DE_ICRS", "DEC", "Dec", "_DE"])
    zl = first_column(table, ["zlambda", "zlam", "z_lambda", "zph", "Z_LAMBDA"])
    lam = first_column(table, ["lambda", "Lambda", "lambda_chisq", "lam", "LAMBDA"])
    name = first_column(table, ["Name", "NAME", "ID", "recno"])
    zs = next((pd.to_numeric(table[c], errors="coerce") for c in ("zspec", "zsp", "z_spec", "Z_SPEC") if c in table.columns), pd.Series(np.nan, index=table.index))
    zph = pd.to_numeric(table[zl], errors="coerce")
    z = np.where(np.isfinite(zs) & (zs > 0), zs, zph)                         # the central galaxy's spectroscopic redshift where there is one
    out = pd.DataFrame({"name": table[name].astype(str).str.strip(), "ra": pd.to_numeric(table[ra], errors="coerce"), "dec": pd.to_numeric(table[dec], errors="coerce"),
                        "z": np.asarray(z, float), "richness": pd.to_numeric(table[lam], errors="coerce")}).dropna()
    out = out[(out["z"] >= Z_MIN) & (out["z"] < Z_MAX) & (out["richness"] >= MIN_RICHNESS)].reset_index(drop=True)
    pick = out.iloc[np.sort(np.random.default_rng(SEED).choice(len(out), size=min(MAX_CLUSTERS, len(out)), replace=False))].reset_index(drop=True)
    print(f"{len(table)} clusters in the catalogue; {len(out)} at z {Z_MIN} to {Z_MAX} with richness >= {MIN_RICHNESS:.0f}; {len(pick)} drawn at random")
    q = [10, 50, 90]
    print(f"  redshift 10th/50th/90th percentile: sample {np.round(np.percentile(pick['z'], q), 2)}, all eligible {np.round(np.percentile(out['z'], q), 2)}")
    print(f"  richness 10th/50th/90th percentile: sample {np.round(np.percentile(pick['richness'], q))}, all eligible {np.round(np.percentile(out['richness'], q))}")
    return pick


def radius_deg(z):
    """Angle on the sky of RADIUS_MPC at redshift z (flat universe, H0 = 70, Omega_m = 0.3)."""
    from astropy.cosmology import FlatLambdaCDM
    return float(np.degrees(RADIUS_MPC / FlatLambdaCDM(H0=70, Om0=0.3).angular_diameter_distance(z).value))


def members(client, c):
    """sparcl ids of the DESI galaxies inside one cluster."""
    r = radius_deg(c["z"])
    dz = MAX_DV_KMS / C_KMS * (1 + c["z"])
    dra = r / np.cos(np.radians(c["dec"]))
    found = client.find(outfields=["sparcl_id", "ra", "dec", "redshift", "redshift_warning"],
                        constraints={"data_release": [RELEASE], "spectype": ["GALAXY"], "redshift": [c["z"] - dz, c["z"] + dz],
                                     "ra": [c["ra"] - dra, c["ra"] + dra], "dec": [c["dec"] - r, c["dec"] + r]}, limit=2000)
    ids = []
    for g in found.records:
        sep = np.hypot((g.ra - c["ra"]) * np.cos(np.radians(c["dec"])), g.dec - c["dec"])
        if sep <= r and int(getattr(g, "redshift_warning", 0) or 0) == 0:
            ids.append(g.sparcl_id)
    return sorted(ids)


def main():
    from sparcl.client import SparclClient
    cl = clusters()
    client = SparclClient()
    rng = np.random.default_rng(SEED)
    wanted, counts, searched = {}, [], []
    for k, c in cl.iterrows():
        ids, failed = [], True
        for attempt in range(6):                                               # the service limits the number of searches per minute: wait and retry
            try:
                ids, failed = members(client, c), False
                break
            except Exception as e:
                if "throttl" not in str(e).lower() and "toomany" not in type(e).__name__.lower():
                    print(f"  {c['name']}: search failed ({type(e).__name__}: {e})")
                    break
                import re
                import time
                wait = re.search(r"in (\d+) second", str(e))
                time.sleep(float(wait.group(1)) + 1 if wait else 15)
        searched.append(not failed)
        take = ids if len(ids) <= N_PER_CLUSTER else sorted(rng.choice(ids, size=N_PER_CLUSTER, replace=False))
        for i in take:
            wanted.setdefault(i, (c["name"], float(c["z"])))                   # a galaxy between two clusters is used once
        counts.append((len(ids), len(take)))
        if (k + 1) % 10 == 0:
            print(f"  searched {k + 1} of {len(cl)} clusters; {len(wanted)} galaxies so far", flush=True)
    cl["desi_galaxies"], cl["taken"], cl["searched"] = [a for a, _ in counts], [b for _, b in counts], searched
    cl.to_csv(LIST_PATH, index=False)
    print(f"{int((cl['desi_galaxies'] > 0).sum())} of {len(cl)} clusters have DESI galaxies; {len(wanted)} galaxies to download "
          f"(median {cl['desi_galaxies'].median():.0f} per cluster, most {cl['desi_galaxies'].max()})")
    if not wanted:
        sys.exit("no galaxies found: nothing saved")
    ids_all, records = list(wanted), []
    for k in range(0, len(ids_all), CHUNK):
        got = client.retrieve(uuid_list=ids_all[k:k + CHUNK], dataset_list=[RELEASE], limit=CHUNK,
                              include=["sparcl_id", "specid", "redshift", "wavelength", "flux", "model"])
        records += list(got.records)
        print(f"  downloaded {len(records)} of {len(ids_all)}", flush=True)
    ids, zs, flux, names, cz, seen = [], [], [], [], [], set()
    for r in records:
        key = str(getattr(r, "specid", None) or r.sparcl_id)
        model = getattr(r, "model", None)
        if key in seen or model is None:
            continue
        f = to_rest_grid(r.wavelength, model, float(r.redshift))
        if np.isfinite(f).mean() < 0.9 or not np.nanmedian(f) > 0:
            continue
        seen.add(key); ids.append(key); zs.append(float(r.redshift)); flux.append(f.astype(np.float32)); names.append(str(wanted[r.sparcl_id][0])); cz.append(wanted[r.sparcl_id][1])
    flux = np.array(flux)
    np.savez_compressed(OUT_PATH, ids=np.array(ids), z=np.array(zs), rest_nm=REST_GRID_NM, flux=flux, halpha_snr=np.full(len(ids), np.nan),
                        cluster=np.array(names), cluster_z=np.array(cz), flux_unit=f"1e-17 erg/s/cm^2/A, observed frame, {RELEASE} best-fit model (1.5 arcsec fibre)",
                        wavelength="vacuum, rest frame, nm")
    b = brightness(REST_GRID_NM, flux)
    print(f"saved {len(ids)} galaxies from {len(set(names))} clusters -> {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB); list of clusters in {LIST_PATH}")
    print(f"  the galaxies' clusters: redshift 10th/50th/90th percentile {np.round(np.percentile(cz, [10, 50, 90]), 2)}")
    print(f"brightness (mean flux, rest 480-600 nm, 1e-17 erg/s/cm^2/A): 10th/50th/90th percentile {np.percentile(b, 10):.2f} / {np.median(b):.2f} / {np.percentile(b, 90):.2f}")


if __name__ == "__main__":
    main()
