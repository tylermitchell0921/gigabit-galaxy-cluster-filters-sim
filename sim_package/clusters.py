"""clusters.py - the table of clusters the sim can be pointed at, and everything that follows from choosing one.
   python3 -m sim_package.clusters            prints the table and which data files exist

The table is data/clusters.csv, one row per cluster in Johan Richard's MUSE atlas (Richard et al. 2021, A&A 646, A83),
the same source and file format as the Bullet data. From that paper: z (Table 1), the redshift window of the cluster
members (Table 4) and the velocity spread sigma_v of the member galaxies (Table 5, "dynamics").
Choosing a cluster by name sets:
  z, sigma_v            the published values, compared against in cluster_full_assessment.py
  z_member_min/max      which MUSE objects count as members (export_muse_cluster.py, load_members)
  SDSS redshift range   z +- SDSS_HALF_RANGE_Z, for training spectra taken at that cluster's own redshift
  dataset_dir, sdss     where its MUSE dataset and SDSS training file are kept
Blank cells in dataset_dir / sdss_file mean the default path. emitter_fraction blank = measure it from the members' Halpha.
The table values have not been checked line by line against the paper:
check them against Tables 1, 4 and 5 before citing."""
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sim_package import config
from sim_package.filters import C_KMS
from sim_package.spectra import load_bullet, select

TABLE_PATH = os.path.join(config.REPO, "data", "clusters.csv")
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
SDSS_HALF_RANGE_Z = 0.001     # SDSS training galaxies are taken within this of the cluster redshift: the team's Bullet query
                              # (z 0.295 to 0.297 for a cluster at 0.296) applied to every cluster
# ===================== END OF USER INPUTS =====================
HALPHA_RED_EDGE_NM = 663.00   # red end of the Halpha continuum window (lines.py); a spectrum must reach it to tell emitters apart
MUSE_RED_LIMIT_NM = 935.0     # red end of the MUSE spectra


# One row of data/clusters.csv: a MUSE cluster's names, redshift, velocity spread, member window and file paths.
@dataclass
class ClusterInfo:
    name: str
    full_name: str
    atlas_folder: str         # folder on the atlas site is <atlas_folder>_final_catalog
    catalogue_stem: str       # catalogue file is <catalogue_stem>_<catalogue_version>.fits (stem = atlas_folder and version = v1.0 unless the table says otherwise)
    catalogue_version: str
    z: float
    z_source: str
    sigma_v: float            # km/s, cluster rest frame
    sigma_v_err: float
    z_member_min: float
    z_member_max: float
    n_members_muse: int
    dataset_dir: str
    sdss_path: str
    emitter_fraction: object  # None = measure from the members
    interest: str

    # The velocity spread as a spread in redshift.
    @property
    def sigma_z(self): return self.sigma_v * (1.0 + self.z) / C_KMS

    # Redshift range of this cluster's own SDSS training query.
    @property
    def sdss_z_range(self): return (round(self.z - SDSS_HALF_RANGE_Z, 4), round(self.z + SDSS_HALF_RANGE_Z, 4))

    @property
    def halpha_in_muse(self):
        """True if MUSE reaches Halpha at the cluster redshift (needed to measure the emitter fraction from the members)."""
        return HALPHA_RED_EDGE_NM * (1.0 + self.z) <= MUSE_RED_LIMIT_NM


# data/clusters.csv as a table, one row per cluster.
def table():
    return pd.read_csv(TABLE_PATH, dtype={"name": str, "atlas_folder": str, "catalogue_stem": str, "catalogue_version": str}).set_index("name", drop=False)


# Names of the clusters in data/clusters.csv.
def names():
    return list(table()["name"])


# Everything the table holds about one cluster (the name is not case-sensitive), with the default paths filled in.
def get(name):
    t = table()
    match = [n for n in t.index if n.lower() == str(name).lower()]
    if not match:
        raise ValueError(f"unknown cluster {name!r}; the table has {list(t.index)}")
    r = t.loc[match[0]]
    blank = lambda v: not isinstance(v, str) and (v is None or pd.isna(v))
    key = r["name"].lower()
    dataset = os.path.join(f"{key}_data", f"{key}_dataset") if blank(r["dataset_dir"]) else r["dataset_dir"]
    sdss = os.path.join("data", f"sdss_training_{key}.npz") if blank(r["sdss_file"]) else r["sdss_file"]
    stem = r["atlas_folder"] if blank(r.get("catalogue_stem")) or not str(r.get("catalogue_stem")).strip() else str(r["catalogue_stem"])
    version = "v1.0" if blank(r.get("catalogue_version")) or not str(r.get("catalogue_version")).strip() else str(r["catalogue_version"])
    return ClusterInfo(r["name"], r["full_name"], r["atlas_folder"], stem, version, float(r["z"]), str(r["z_source"]), float(r["sigma_v_kms"]),
                       float(r["sigma_v_err_kms"]), float(r["z_member_min"]), float(r["z_member_max"]), int(r["n_members_muse"]),
                       os.path.join(config.REPO, dataset), os.path.join(config.REPO, sdss),
                       None if blank(r["emitter_fraction"]) else float(r["emitter_fraction"]), str(r["interest"]))


def load_members(name):
    """The cluster's MUSE galaxies (fit_ok, inside the member window of the table) as a spectra.Cluster."""
    info = get(name)
    if not os.path.exists(os.path.join(info.dataset_dir, "objects.parquet")):
        raise FileNotFoundError(f"no MUSE dataset for {info.name} at {info.dataset_dir}. "
                                f"Make it with: python3 data_scripts/export_muse_cluster.py {info.name}")
    everything = load_bullet(info.dataset_dir)
    inside = (everything.z >= info.z_member_min) & (everything.z <= info.z_member_max)
    members = select(everything, np.flatnonzero(inside), f"{info.name} (MUSE)")
    return members, int((~inside).sum())


if __name__ == "__main__":
    print(f"{'cluster':10s} {'z':>6s} {'sigma_v':>8s} {'members z':>13s} {'SDSS z range':>15s} {'Ca H+K nm':>9s} {'Halpha':>8s}  MUSE data  SDSS file")
    for n in names():
        c = get(n)
        have_muse = os.path.exists(os.path.join(c.dataset_dir, "objects.parquet"))
        print(f"{c.name:10s} {c.z:6.4f} {c.sigma_v:5.0f}+-{c.sigma_v_err:<3.0f} {c.z_member_min:.3f}-{c.z_member_max:.3f} "
              f"{c.sdss_z_range[0]:.4f}-{c.sdss_z_range[1]:.4f} {395.22 * (1 + c.z):9.2f} {'in MUSE' if c.halpha_in_muse else 'not in':>8s}  "
              f"{'yes' if have_muse else 'no ':9s}  {'yes' if os.path.exists(c.sdss_path) else 'no'}")
