"""export_muse_cluster.py - build a dataset for another cluster in Johan Richard's MUSE atlas, in the same format as the Bullet one.
Run from the repo root:   python3 data_scripts/export_muse_cluster.py SMACS2031
                          python3 data_scripts/export_muse_cluster.py list      (folder names on the atlas site)
It refuses to replace a dataset that already exists unless --overwrite is added.
Output: <cluster>_data/<cluster>_dataset/  (objects.parquet, spectra.parquet, lines.parquet, meta.json), read by
sim_package.clusters.load_members.

The cluster's folder on the site and its member redshift window come from data/clusters.csv (window: Richard et al. 2021,
Table 4), so a new cluster needs a row in that table and nothing else.
Uses Kate's bullet_spectra.py unchanged: it only points her URLs at the other cluster's folder on the same site
(same file layout: <NAME>_v1.0.fits, <NAME>_v1.0_lines.fits, spectra/spec_<ID>_weight_skysub.fits) and selects
members by redshift instead of the Bullet's hand-picked P IDs.
Needs the same packages as building the Bullet dataset (ppxf, requests, astropy, pyarrow).
Only the SMACS2031 and Bullet folder names have been confirmed on the atlas site.
Catalogue file names are those listed on the atlas's data-release page. If a folder name in the table is wrong, the script lists the real ones."""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
from sim_package import clusters

ATLAS = "https://cral-perso.univ-lyon1.fr/labo/perso/johan.richard/MUSE_Cubes/"


def atlas_folders():
    """Folder names on the atlas site (from its index page)."""
    import requests
    page = requests.get(ATLAS, timeout=60).text
    return sorted(set(re.findall(r'href="([A-Za-z0-9_\-\.]+)/"', page)))


def main(name):
    info = clusters.get(name)
    stem = info.catalogue_stem
    z_range = (info.z_member_min, info.z_member_max)
    if os.path.exists(os.path.join(info.dataset_dir, "objects.parquet")) and "--overwrite" not in sys.argv:
        sys.exit(f"{info.name} already has a dataset at {info.dataset_dir}; nothing done. (The Bullet's is Kate's hand-picked one.)\n"
                 f"To rebuild it from the member window anyway, add --overwrite.")
    import requests
    import bullet_spectra as bs                                              # Kate's module
    base = f"{ATLAS}{info.atlas_folder}_final_catalog/"
    catalogue = base + f"{stem}_{info.catalogue_version}.fits"
    if requests.head(catalogue, timeout=60, allow_redirects=True).status_code != 200:
        print(f"{info.name}: no catalogue at {catalogue}")
        print("The atlas site has these folders. Put the right one (without '_final_catalog') in the atlas_folder column of data/clusters.csv,\n"
              "and, if the catalogue file inside is named differently (as for the Bullet: folder Bullet, file BULLET_v1.0.fits), its stem in catalogue_stem:")
        for folder in atlas_folders():
            print("   ", folder)
        sys.exit(1)
    bs.BASE_URL = base                                                       # redirect Kate's module to this cluster
    bs.CATALOG_URL = catalogue
    bs.LINE_CATALOG_URL = base + f"{stem}_{info.catalogue_version}_lines.fits"
    bs.SPECTRA_URL = base + "spectra/"
    key = info.name.lower()
    cache = os.path.join(REPO, "data", "cache", f"muse_{key}")              # separate cache, so nothing mixes with the Bullet files
    print(f"{info.name}: cluster z {info.z}; taking every catalogue object with {z_range[0]} <= z <= {z_range[1]} "
          f"(Richard et al. 2021 count {info.n_members_muse} members in this window)")
    print(f"  catalogue {catalogue}")
    t0 = time.time()
    # Download every spectrum here first. The parallel fits below run in fresh processes that re-import Kate's module,
    # which would point them back at the Bullet URLs; with the files already cached they never download anything.
    targets = bs.select_by_redshift(bs.fetch_catalog(cache), *z_range)
    print(f"  {len(targets)} catalogue objects in the window; downloading their spectra")
    for k, label in enumerate(targets["id_label"], 1):
        try:
            bs.fetch_spectrum(label, cache_dir=cache)
        except Exception as e:
            print(f"    {label}: download failed ({type(e).__name__})")
        if k % 10 == 0:
            print(f"    {k} of {len(targets)}", flush=True)
    print("  fitting (this is the slow part)", flush=True)
    ds = bs.build_dataset(target_ids=None, z_range=z_range, cache_dir=cache, n_jobs=max(1, (os.cpu_count() or 2) - 1))
    bs.save_dataset(ds, info.dataset_dir)
    obj = ds.objects
    print(f"{len(obj)} objects fitted, {int(obj['fit_ok'].sum())} with fit_ok, in {time.time() - t0:.0f} s")
    print(f"saved {info.dataset_dir}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "SMACS2031"
    if arg == "list":
        print("\n".join(atlas_folders()))
    else:
        main(arg)
