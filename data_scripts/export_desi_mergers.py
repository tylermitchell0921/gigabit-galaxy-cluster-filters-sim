"""export_desi_mergers.py - DESI spectra of the galaxies in named merging clusters, to try the filter procedure on them.
Run from the repo root:   python3 data_scripts/export_desi_mergers.py            (needs sparclclient and astropy)
Output: data/desi_mergers.npz (same format as the training pools, plus the cluster each galaxy belongs to) and
        data/desi_mergers_list.csv (one row per cluster: where its position and redshift came from, and how many galaxies DESI has).
Then:     python3 -m Phase2_full_model.run_pool_cluster list  --members data/desi_mergers.npz
          python3 -m Phase2_full_model.run_pool_cluster batch --members data/desi_mergers.npz --lines all

Why: the pool clusters are a random sample. These are clusters picked because they are mergers, like the Bullet: the cases
where galaxy velocities say something about the collision.
How: 1. Position: looked up by name (CDS name resolver, through astropy; it tries the Strasbourg and Harvard copies). If that
        fails, the position typed in the list below is used and the row is marked.
     2. Redshift: from the nearest redMaPPer cluster within MATCH_ARCMIN and MATCH_DZ (same catalogue as the pools); if there
        is none (outside the SDSS area), the redshift typed in the list below is used and the row is marked.
     3. Members: within RADIUS_MPC on the sky, as in export_desi_clusters.py, and every galaxy is kept, not a sample of 30.
        In velocity the window is re-centred on the galaxies themselves: all DESI galaxies within WIDE_DV_KMS of the starting
        redshift are found, their median redshift becomes the centre, and those within MAX_DV_KMS of it are kept (repeated
        until the centre stops moving). A catalogue redshift from colours can be off by a few thousand km/s, which would
        otherwise cut the cluster off on one side (Abell 1758: catalogue 0.291, published 0.279).
The names, rough positions, redshifts and one-line reasons in the list below have not been checked against the literature. The
positions and redshifts are only used to check the look-ups and as a fallback; the reasons need a reference before they go
in the report. Clusters above z = 0.47 are left out: DESI spectra end at 980 nm, which cuts the rest-frame range the sim uses.
"""
import os
import re
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from export_desi import to_rest_grid, REST_GRID_NM, RELEASE, CHUNK, brightness
from export_desi_clusters import catalogue, first_column, radius_deg, MAX_DV_KMS, C_KMS

OUT_PATH = os.path.join(REPO, "data", "desi_mergers.npz")
LIST_PATH = os.path.join(REPO, "data", "desi_mergers_list.csv")
MATCH_ARCMIN = 6.0                          # a redMaPPer centre is a bright galaxy, which in a merger can sit a few arcmin from the catalogued position
MATCH_DZ = 0.03                             # redMaPPer redshifts from colours are good to about 0.01; this only has to rule out another cluster on the same sightline
WIDE_DV_KMS = 2 * MAX_DV_KMS                # first search window in velocity: twice the member window, so a starting redshift that is off by up to
                                            # one member window (0.01 to 0.015 in redshift) still has the whole cluster inside it
WARN_ARCMIN = 6.0                           # typed position and looked-up position further apart than this: say so

# label (no spaces), name for the look-up, typed RA and Dec [deg], typed redshift, why it is interesting (from memory: check before citing)
MERGERS = [
    ("A1758", "Abell 1758", 203.19, 50.54, 0.279, "two merging pairs, north and south"),
    ("A1914", "Abell 1914", 216.51, 37.83, 0.168, "merger with a radio halo; two velocity components along the line of sight"),
    ("A2146", "Abell 2146", 239.03, 66.36, 0.232, "Bullet-like: a subcluster has passed through, two shock fronts"),
    ("A2034", "Abell 2034", 227.55, 33.51, 0.113, "merger with a shock front"),
    ("A2142", "Abell 2142", 239.58, 27.23, 0.091, "cold fronts from a past merger"),
    ("A2219", "Abell 2219", 250.09, 46.71, 0.226, "hot merging cluster with a radio halo"),
    ("A2163", "Abell 2163", 243.94, -6.15, 0.203, "one of the hottest clusters known; major merger"),
    ("A1240", "Abell 1240", 170.91, 43.10, 0.159, "double radio relic: merger in the plane of the sky"),
    ("A665", "Abell 665", 127.74, 65.84, 0.182, "merger with a radio halo"),
    ("A773", "Abell 773", 139.47, 51.73, 0.217, "merger with a radio halo"),
    ("A520", "Abell 520", 73.54, 2.92, 0.199, "the 'Train Wreck': a claimed dark-matter core without galaxies"),
    ("A2255", "Abell 2255", 258.18, 64.06, 0.081, "merger with a radio halo and relic"),
    ("A115", "Abell 115", 13.96, 26.41, 0.197, "two subclusters and a radio relic"),
    ("A697", "Abell 697", 130.74, 36.37, 0.282, "merger with a radio halo"),
    ("A1682", "Abell 1682", 196.71, 46.56, 0.226, "merging cluster with diffuse radio emission"),
    ("A1351", "Abell 1351", 175.60, 58.54, 0.322, "merger with a radio halo"),
    ("A2069", "Abell 2069", 231.03, 29.89, 0.116, "merging pair"),
    ("ZwCl2341", "ZwCl 2341.1+0000", 355.92, 0.31, 0.270, "double radio relic along a filament"),
    ("MACSJ1752", "MACS J1752.0+4440", 268.03, 44.67, 0.366, "double radio relic"),
    ("RXJ1347", "RX J1347.5-1145", 206.88, -11.75, 0.451, "very X-ray luminous, with a shocked region from a merger"),
]


def separation_arcmin(ra1, dec1, ra2, dec2):
    """Angle between two positions [arcmin] (all in degrees; ra2 and dec2 may be arrays)."""
    a1, d1, a2, d2 = np.radians(ra1), np.radians(dec1), np.radians(np.asarray(ra2, float)), np.radians(np.asarray(dec2, float))
    cos = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) * 60.0


LOOKUP = {"down": False}


def look_up(name):
    """Position of a named object from the CDS name resolver: (ra, dec) in degrees, or None. After the first failure the
    service is taken to be down and is not asked again (each failed try takes about half a minute)."""
    if LOOKUP["down"]:
        return None
    try:
        from astropy.coordinates import SkyCoord
        c = SkyCoord.from_name(name)
        return float(c.ra.deg), float(c.dec.deg)
    except Exception as e:
        LOOKUP["down"] = True
        print(f"  {name}: name look-up failed ({type(e).__name__}). The typed positions are used for every cluster; each is still checked against redMaPPer.")
        return None


def redmapper_table():
    """Every redMaPPer cluster: DataFrame name, ra, dec, z, richness (the same columns export_desi_clusters.py reads)."""
    t = catalogue()
    ra, dec = first_column(t, ["RAJ2000", "_RAJ2000", "RAdeg", "RA_ICRS", "RA", "_RA"]), first_column(t, ["DEJ2000", "_DEJ2000", "DEdeg", "DE_ICRS", "DEC", "Dec", "_DE"])
    zl, lam = first_column(t, ["zlambda", "zlam", "z_lambda", "zph", "Z_LAMBDA"]), first_column(t, ["lambda", "Lambda", "lambda_chisq", "lam", "LAMBDA"])
    name = first_column(t, ["Name", "NAME", "ID", "recno"])
    zs = next((pd.to_numeric(t[c], errors="coerce") for c in ("zspec", "zsp", "z_spec", "Z_SPEC") if c in t.columns), pd.Series(np.nan, index=t.index))
    zph = pd.to_numeric(t[zl], errors="coerce")
    out = pd.DataFrame({"name": t[name].astype(str).str.strip(), "ra": pd.to_numeric(t[ra], errors="coerce"), "dec": pd.to_numeric(t[dec], errors="coerce"),
                        "z": np.where(np.isfinite(zs) & (zs > 0), zs, zph), "richness": pd.to_numeric(t[lam], errors="coerce")}).dropna().reset_index(drop=True)
    out["name"] = [n[:-2] if n.endswith(".0") else n for n in out["name"]]
    return out


def resolve(rm, find=look_up):
    """One row per merger with the position and redshift to search at, and where each came from."""
    rows = []
    for label, name, ra0, dec0, z0, why in MERGERS:
        found = find(name)
        ra, dec, position_from = (found[0], found[1], "name look-up") if found else (ra0, dec0, "typed in (unchecked)")
        off = float(separation_arcmin(ra0, dec0, ra, dec))
        if found and off > WARN_ARCMIN:
            print(f"  {name}: the typed position is {off:.1f} arcmin from the looked-up one; the looked-up one is used")
        sep = separation_arcmin(ra, dec, rm["ra"], rm["dec"])
        near = np.flatnonzero((sep <= MATCH_ARCMIN) & (np.abs(rm["z"] - z0) <= MATCH_DZ))
        if len(near):
            k = near[np.argmin(sep[near])]
            z, z_from, rid, rsep, rich = float(rm["z"][k]), "redMaPPer", str(rm["name"][k]), float(sep[k]), float(rm["richness"][k])
        else:
            z, z_from, rid, rsep, rich = z0, "typed in (unchecked)", "", np.nan, np.nan
        rows.append(dict(name=label, full_name=name, ra=ra, dec=dec, z=z, position_from=position_from, typed_vs_lookup_arcmin=off, redshift_from=z_from,
                         typed_z=z0, redmapper=rid, redmapper_offset_arcmin=rsep, redmapper_richness=rich, why=why))
    return pd.DataFrame(rows)


def centre_on_members(z, z_start):
    """Redshift centre of a cluster from its own galaxies: start from the median of everything found, then repeat
    'keep those within MAX_DV_KMS, take their median' until it settles. Returns (centre, True for the galaxies kept)."""
    z = np.asarray(z, float)
    if len(z) == 0:
        return float(z_start), np.zeros(0, bool)
    centre = float(np.median(z))
    for _ in range(10):
        keep = np.abs(z - centre) * C_KMS / (1 + centre) <= MAX_DV_KMS
        new = float(np.median(z[keep])) if keep.any() else centre
        if abs(new - centre) < 1e-5:
            break
        centre = new
    return centre, np.abs(z - centre) * C_KMS / (1 + centre) <= MAX_DV_KMS


def find_wide(client, c):
    """(sparcl id, redshift) of every DESI galaxy within RADIUS_MPC of the position and WIDE_DV_KMS of the starting redshift."""
    r = radius_deg(c["z"])
    dz = WIDE_DV_KMS / C_KMS * (1 + c["z"])
    dra = r / np.cos(np.radians(c["dec"]))
    found = client.find(outfields=["sparcl_id", "ra", "dec", "redshift", "redshift_warning"],
                        constraints={"data_release": [RELEASE], "spectype": ["GALAXY"], "redshift": [c["z"] - dz, c["z"] + dz],
                                     "ra": [c["ra"] - dra, c["ra"] + dra], "dec": [c["dec"] - r, c["dec"] + r]}, limit=4000)
    out = []
    for g in found.records:
        sep = np.hypot((g.ra - c["ra"]) * np.cos(np.radians(c["dec"])), g.dec - c["dec"])
        if sep <= r and int(getattr(g, "redshift_warning", 0) or 0) == 0:
            out.append((g.sparcl_id, float(g.redshift)))
    return sorted(out)


def search(client, c):
    """The cluster's DESI galaxies: (sparcl ids kept, redshift centre, number found in the wide window, True if the search ran).
    Waits and retries when the service limits the number of searches."""
    for attempt in range(6):
        try:
            found = find_wide(client, c)
            centre, keep = centre_on_members([z for _, z in found], c["z"])
            return [i for (i, _), k in zip(found, keep) if k], centre, len(found), True
        except Exception as e:
            if "throttl" not in str(e).lower() and "toomany" not in type(e).__name__.lower():
                print(f"  {c['name']}: search failed ({type(e).__name__}: {e})")
                return [], float(c["z"]), 0, False
            wait = re.search(r"in (\d+) second", str(e))
            time.sleep(float(wait.group(1)) + 1 if wait else 15)
    return [], float(c["z"]), 0, False


def main():
    from sparcl.client import SparclClient
    cl = resolve(redmapper_table())
    client = SparclClient()
    wanted, counts, centres, wide, searched = {}, [], [], [], []
    for _, c in cl.iterrows():
        ids, centre, n_wide, ok = search(client, c)
        for i in ids:
            wanted.setdefault(i, (c["name"], centre, c["redmapper"]))         # a galaxy between two clusters is used once
        counts.append(len(ids)); centres.append(centre); wide.append(n_wide); searched.append(ok)
    cl["z_start"], cl["z"] = cl["z"], centres                                 # z is now the centre found from the galaxies themselves
    cl["shift_kms"] = C_KMS * (cl["z"] - cl["z_start"]) / (1 + cl["z_start"])
    cl["found_in_wide_window"], cl["desi_galaxies"], cl["searched"] = wide, counts, searched
    cl.to_csv(LIST_PATH, index=False)
    print(f"\n{'cluster':10s} {'start z':>7s} {'from':28s} {'position':28s} {'redMaPPer':>9s} {'offset':>7s} {'centre z':>8s} {'shift km/s':>10s} {'DESI galaxies':>13s}")
    for _, c in cl.iterrows():
        off = f"{c['redmapper_offset_arcmin']:.1f}'" if c["redmapper"] else "-"
        moved = f"{c['z']:8.4f} {c['shift_kms']:+10.0f}" if c["desi_galaxies"] else f"{'-':>8s} {'-':>10s}"
        print(f"{c['name']:10s} {c['z_start']:7.3f} {c['redshift_from']:28s} {c['position_from']:28s} {c['redmapper'] or '-':>9s} {off:>7s} {moved} {c['desi_galaxies']:13d}"
              + ("" if c["searched"] else "   SEARCH FAILED"))
    if not wanted:
        sys.exit("no galaxies found: nothing saved")
    ids_all, records = list(wanted), []
    for k in range(0, len(ids_all), CHUNK):
        got = client.retrieve(uuid_list=ids_all[k:k + CHUNK], dataset_list=[RELEASE], limit=CHUNK,
                              include=["sparcl_id", "specid", "redshift", "wavelength", "flux", "model"])
        records += list(got.records)
        print(f"  downloaded {len(records)} of {len(ids_all)}", flush=True)
    ids, zs, flux, names, cz, rids, seen = [], [], [], [], [], [], set()
    for r in records:
        key = str(getattr(r, "specid", None) or r.sparcl_id)
        model = getattr(r, "model", None)
        if key in seen or model is None:
            continue
        f = to_rest_grid(r.wavelength, model, float(r.redshift))
        if np.isfinite(f).mean() < 0.9 or not np.nanmedian(f) > 0:
            continue
        name, z, rid = wanted[r.sparcl_id]
        seen.add(key); ids.append(key); zs.append(float(r.redshift)); flux.append(f.astype(np.float32)); names.append(name); cz.append(z); rids.append(rid)
    flux = np.array(flux)
    np.savez_compressed(OUT_PATH, ids=np.array(ids), z=np.array(zs), rest_nm=REST_GRID_NM, flux=flux, halpha_snr=np.full(len(ids), np.nan),
                        cluster=np.array(names), cluster_z=np.array(cz), redmapper=np.array(rids),
                        flux_unit=f"1e-17 erg/s/cm^2/A, observed frame, {RELEASE} best-fit model (1.5 arcsec fibre)", wavelength="vacuum, rest frame, nm")
    kept = pd.Series(names).value_counts()
    cl["kept"] = [int(kept.get(n, 0)) for n in cl["name"]]
    cl.to_csv(LIST_PATH, index=False)
    b = brightness(REST_GRID_NM, flux)
    print(f"\nsaved {len(ids)} galaxies in {len(kept)} clusters -> {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB); list in {LIST_PATH}")
    print("galaxies kept per cluster: " + ", ".join(f"{n} {k}" for n, k in kept.items()))
    print(f"brightness (mean flux, rest 480-600 nm, 1e-17 erg/s/cm^2/A): 10th/50th/90th percentile {np.percentile(b, 10):.2f} / {np.median(b):.2f} / {np.percentile(b, 90):.2f}")


if __name__ == "__main__":
    main()
