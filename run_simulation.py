"""run_simulation.py - the one file to edit and run. From the top folder of the repo:
    python3 run_simulation.py
Set the inputs in the block below, then run. The cluster is looked up in usable_clusters.csv (the table of clusters that can be
run, with their redshifts and velocity dispersions). Everything is saved under outputs/<cluster>_cluster_full_assessment/.
The same can be done from another script or a notebook:
    from run_simulation import run
    run(cluster="SMACS2031", training="all")
The run settings (feature, exposure time, filter counts) are read from this file by every other script, so they apply
however a run is started. They are set here and are not arguments of run().
The telescope, camera, sky and method values are marked "USER INPUTS" in their own files and listed in USER_INPUTS.md."""
import os
import sys
import pandas as pd

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
CLUSTER = "Bullet"            # which cluster: a name from the "cluster" column of usable_clusters.csv
WHAT_TO_RUN = "assess"        # "assess"   design a filter set for CLUSTER and test it, without and with the two break filters
                              # "list"     print every cluster that can be run, and add new ones to usable_clusters.csv
                              # "table"    the comparison of training sets for CLUSTER again, from the saved runs (no re-run)
                              # "summary"  one table of every cluster assessed so far
                              # "bins"     the training galaxies in bins of line flux again, from the saved run (no re-run)
                              # "features" every spectral feature tried on the Bullet in one run, best first (CLUSTER and FEATURE are not used)
TRAINING = "sdss_field"       # the galaxies the filter set is designed on:
                              # "sdss_field", "sdss_clusters", "desi_clusters", or "all" (the three side by side, at the same time)
SHOW_PLOTS = False            # switch. True: open each figure in a window as it is made. False: only save them
MEMBERS_FILE = None           # None: take CLUSTER's galaxies from the file named in usable_clusters.csv (the first, if it is listed twice)
                              # or a file, e.g. "data/sdss_clusters_training.npz", to take them from there

# The run settings. Every script reads these from this file, so they apply however a run is started.
FEATURE = "Ca H+K"            # the spectral feature the narrow filters are designed for (one feature per run). Absorption features:
                              # "Ca H+K", "G band", "Hbeta", "Mg b", "Na D", "Halpha". Emission features: "OII", "OIII", "NII", "SII".
                              # The reported results are all for "Ca H+K". For any other feature read the result WITHOUT the break
                              # filters; for emission features use run_pool_cluster --lines (see the README, "Spectral features")
T_TOTAL_H = 48.0              # total exposure time [h], shared equally between the filters (Barth: units of 12 h; 60 h is "pushing it")
MAX_FILTERS = 10              # the most filters the telescope can carry (requirement F2, Netterfield). Two of them are kept for the
                              # break filters, so a run stops if a list below holds more than MAX_FILTERS - 2 narrow filters
N_LIST = [6, 8]               # numbers of narrow filters tried without the break filters: none above MAX_FILTERS - 2
N_NARROW = [2, 4, 6, 8]       # numbers of narrow filters tried together with the 2 break filters (4, 6, 8, 10 filters in all):
                              # none above MAX_FILTERS - 2. If MAX_FILTERS changes, add or remove counts in these two lists
VARY_WIDTHS = True            # switch. True: the optimizer also varies each filter's width. False: every filter the same width
PREFER_PUBLISHED_SIGMA_V = False   # switch. True: use a cluster's published velocity dispersion when usable_clusters.csv has one.
                              # False: use the one measured from the members (a number in set_sigma_v_kms wins either way)
# ===================== END OF USER INPUTS =====================

TRAINING_FILES = {"sdss_field": None, "sdss_clusters": "data/sdss_clusters_training.npz", "desi_clusters": "data/desi_clusters_training.npz"}


def cluster_row(cluster):
    """The row(s) of usable_clusters.csv for this cluster, or None if the table or the cluster is not there."""
    from Phase3_testing import cluster_full_assessment as cfa
    table = cfa.read_cluster_table()
    if table is None:
        return None
    rows = table[table["cluster"].str.lower() == str(cluster).lower()]
    return rows if len(rows) else None


def run(cluster=CLUSTER, what=WHAT_TO_RUN, training=TRAINING, show_plots=SHOW_PLOTS, members_file=MEMBERS_FILE):
    """Run the simulation with these inputs. Returns True if every checked requirement passed (for "assess" with one training set)."""
    if what == "features":                                 # the design script, with every feature in its list instead of FEATURE alone
        from Phase2_full_model import run_bullet           # (before the full assessment is imported: that widens the templates for the break filters)
        from sim_package.filters import LINE_REST_NM
        run_bullet.LINES = list(LINE_REST_NM)
        return run_bullet.main()
    from Phase3_testing import cluster_full_assessment as cfa
    if what == "list":
        return cfa.list_targets()
    if what == "summary":
        return cfa.summary(show=show_plots)
    if what not in ("assess", "table", "bins"):
        sys.exit(f'WHAT_TO_RUN must be "assess", "list", "table", "summary", "bins" or "features", not {what!r}')
    if training != "all" and training not in TRAINING_FILES:
        sys.exit(f'TRAINING must be one of {list(TRAINING_FILES)} or "all", not {training!r}')
    rows = cluster_row(cluster)
    if rows is None:
        print(f"{cluster} is not in usable_clusters.csv. Run with WHAT_TO_RUN = \"list\" to see the clusters and bring the table up to date.\n")
    else:
        print(f"From usable_clusters.csv:\n{rows.to_string(index=False)}\n")
    if what == "table":
        return cfa.compare_trainings(cluster, members_file)
    from Phase3_testing import training_bins
    if what == "bins":
        for tag in (list(TRAINING_FILES) if training == "all" else [training]):
            training_bins.run(cluster, TRAINING_FILES[tag], members_file, show=show_plots)
        return training_bins.compare(cluster, members_file, show=show_plots)
    if training == "all":
        return cfa.run_all(cluster, members_file)          # each run makes its training bins; the comparison is made at the end
    passed = cfa.main(cluster, train=TRAINING_FILES[training], show=show_plots, members_file=members_file)
    training_bins.run(cluster, TRAINING_FILES[training], members_file, show=show_plots)
    return passed


if __name__ == "__main__":
    if not SHOW_PLOTS:
        os.environ.setdefault("MPLBACKEND", "Agg")           # no plot windows
    run()
