"""cluster_full_assessment.py - the whole simulation on one galaxy cluster, top to bottom: design the filter set, test it,
sweep the exposure, measure the velocity accuracy and check the requirements, WITHOUT and WITH the two break filters,
and show what differs between the two.
Run from the repo root (<cluster> is a name from the list; no name means the Bullet):
    python3 -m Phase3_testing.cluster_full_assessment list                    every cluster that can be run now, with its values
    python3 -m Phase3_testing.cluster_full_assessment <cluster>               trained on the SDSS field galaxies
    python3 -m Phase3_testing.cluster_full_assessment <cluster> --train data/desi_clusters_training.npz     trained on another set
    python3 -m Phase3_testing.cluster_full_assessment <cluster> all           the three training sets side by side: SDSS field,
                                                                           SDSS clusters, DESI clusters (run at the same time)
    python3 -m Phase3_testing.cluster_full_assessment <cluster> table         the comparison again from the saved runs (no re-run)
    python3 -m Phase3_testing.cluster_full_assessment summary                 one table of every cluster assessed so far, and the galaxies
                                                                           measured in 48 h cluster by cluster in order of redshift
                                                                           (table and figure; add --show to open the figure)
    ... --members data/sdss_clusters_training.npz                          take the cluster's galaxies from this file
Examples:  ... Bullet all     ... SMACS2031 all     ... 4057 all     ... "Abell 2255" all

Where a cluster's galaxies come from (load_target):
  a name in data/clusters.csv     its MUSE spectra (made by data_scripts/export_muse_cluster.py <name>)
  any other name                  the galaxies with that cluster name in data/desi_mergers.npz, data/desi_clusters_training.npz
                                  or data/sdss_clusters_training.npz (the first that has it; --members picks one)
What changes from cluster to cluster is listed in WHAT_CHANGES below and printed by "list".

The two cases
  without break   the narrow Ca H+K filters alone, designed by run_bullet.py's own procedure (with the SDSS field set it gives
                  run_bullet.py's result).
  with break      narrow filters plus the two break filters, at rest 385-395 and 400-410 nm (the D_n(4000) bands of Balogh et al.
                  1999) at the cluster's redshift. They go into the same template fit as the narrow ones. The narrow filters are
                  designed WITH the break filters in place, so the set and its ambiguity threshold are the best for that layout.
Every filter gets the same time: 48 h / number of filters.
Steps
  1. Design   same training procedure, redshift draws, cost and optimizer as run_bullet.py. First the narrow filters alone,
              then 2, 4, 6 and 8 narrow filters designed with the two break filters in place (never more than MAX_FILTERS in all: F2).
  2. Test     each design on the 48 real Bullet members (fresh noise), and on galaxies that are not in the cluster.
              With break, chosen: lowest cost among the designs that keep wrong velocities within 10% and pass the filter requirements.
  Then, for each of the two cases:
  3. Sweep    the set, not re-optimized, at longer and longer total exposure: how many galaxies are measured.
  4. Accuracy how far the reported velocities are from the true ones.
  5. Requirements  the set against the requirements of the Final Release Report.
  6. Final result  the filter set with each filter's exposure and signal-to-noise, the galaxy counts, and for every galaxy
              its actual and its detected redshift.
  7. With against without   one table of what changed, galaxy by galaxy too.
The test galaxies are always the cluster's own member galaxies, and the non-members are always SDSS field galaxies, whatever the
training set. The cluster's own galaxies are never used for training.
Everything is saved under outputs/<cluster>_cluster_full_assessment/ (README.txt there lists it, with the headline numbers):
  filter_set/<training set>/   layouts_tested.csv, and with_break/ and without_break/, each with chosen_set.png, filters.csv,
                               values.txt, requirements.csv
  plots/                       training_comparison.png (the set of each training set, without and with break; from "all"), and
                               one folder per kind of plot: redshifts/, sweeps/, velocity_errors/ (one file per training set and
                               case) and with_vs_without_break/ (the two filter sets, and the two sweeps, on the same axes)
  galaxies/                    <training set>_<case>_galaxies.csv (actual and detected redshift of every galaxy), _one_observation.csv,
                               <training set>_with_vs_without_break_galaxies.csv
  tables/                      <training set>_with_vs_without_break.csv and .txt (what changed), <training set>_<case>_exposure_sweep.csv;
                               training_comparison.csv and .txt (from "all")
  full_output/                 <training set>_summary.txt (everything printed), _run.json (every number)"""
import os
import sys
import json
import time
import subprocess
import numpy as np
import pandas as pd
from sim_package import config
from sim_package import spectra as _spectra
NARROW_PAD_NM = _spectra.TEMPLATE_PAD_NM                    # template width run_bullet.py uses (the import below widens it for the break filters)
from Phase2_full_model import extra_filters_test as xf            # prepare() and run() for a narrow set plus separate broad filters
from sim_package.filters import C_KMS, LINE_REST_NM, MIN_WIDTH_NM, RANGE_NM, MAX_FILTERS, edges_to_nm
from sim_package.flux import throughput_at, e_rate_local, sky_e_rate
from sim_package.noise import SNR_filters
from sim_package.spectra import (load_sdss, with_redshifts, build_templates, brightness, select, scaled_to,
                                 gaussian_redshifts, is_emitter, mix_population, feature_ew)
from sim_package.pipeline import prepare, run_pass, rescore, calibrate_ambiguity, wrong_fraction, MAX_WRONG_FRACTION, VERR_FRAC, DETECT_SIGMA
from sim_package.optimizer import optimize_all
from Phase2_full_model.run_bullet import (T_TOTAL_H, N_TRAIN, N_DRAWS_TRAIN, TRAIN_SEED, N_DRAWS_FINAL, FINAL_SEED, VARY_WIDTHS,
                                    EMITTER_FRACTION, N_LIST, NOISE_CASE, N_FINAL)
from Phase3_testing.exposure_sweep import TIMES_H, HALF
from Phase3_testing.exposure_sweep import N_DRAWS as N_DRAWS_SWEEP

LOG = []


def say(text=""):
    """Print, and keep the line for the run's summary file."""
    print(text, flush=True)
    LOG.append(str(text))


# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
from run_simulation import FEATURE as LINE, N_NARROW, PREFER_PUBLISHED_SIGMA_V   # the run settings: set in run_simulation.py (top folder)
if LINE not in LINE_REST_NM:
    sys.exit(f"FEATURE in run_simulation.py must be one of {list(LINE_REST_NM)}, not {LINE!r}")
if not list(N_LIST) or not list(N_NARROW):
    sys.exit(f"N_LIST or N_NARROW in run_simulation.py is empty (MAX_FILTERS = {MAX_FILTERS}): type the numbers of narrow filters to try")
if max(list(N_LIST) + list(N_NARROW)) + 2 > MAX_FILTERS:                # the two break filters must always fit
    sys.exit(f"N_LIST and N_NARROW in run_simulation.py: at most {MAX_FILTERS - 2} narrow filters, so that the two break filters fit within {MAX_FILTERS}")
# ===================== END OF USER INPUTS =====================
MIN_FILTERS = 4                            # the fit has 3 unknowns (brightness, feature depth, redshift), so at least 4 filters
OUT_DIR = os.path.join(config.REPO, "outputs")
BASE = os.path.join(OUT_DIR, "bullet_cluster_full_assessment")        # everything a run saves goes under here; set_output() sets it for the cluster
CLUSTER_TABLE = os.path.join(config.REPO, "usable_clusters.csv")     # the table of clusters that can be run; "list" adds new ones to it
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
MEMBER_FILES = ["data/desi_mergers.npz", "data/desi_clusters_training.npz", "data/sdss_clusters_training.npz"]   # searched in this order
MIN_MEMBERS = 20                           # a cluster needs at least this many galaxies with spectra to be tested on (run_pool_cluster.py's limit)
# ===================== END OF USER INPUTS =====================
BULLET_MEDIAN = 0.478e-10                  # median brightness() of the Bullet's 48 MUSE members, for comparison only (as in run_pool_cluster.py)
BLUE_END_REST_NM = 360.0                   # blue end of the training spectra (rest frame)
# What changes from cluster to cluster, where the value comes from, and where to change it. Printed by "list".
WHAT_CHANGES = [
    ("member galaxies and their spectra", "MUSE dataset of a cluster in data/clusters.csv, or the galaxies with the cluster's name in a file of MEMBER_FILES",
     "add a row to data/clusters.csv and run data_scripts/export_muse_cluster.py <name>; or pass --members <file.npz>"),
    ("mean redshift z", "mean of the member galaxies' own redshifts", "follows from the members (the published value in data/clusters.csv is only compared against, in requirement 5.3)"),
    ("velocity spread sigma_v", "standard deviation of the members' redshifts, as a velocity", "follows from the members"),
    ("where the narrow filters sit", f"{LINE} (rest {LINE_REST_NM[LINE]:.2f} nm) x (1 + z); the optimizer chooses the edges for this cluster", "the rest wavelength: LINE_REST_NM in filters.py"),
    ("minimum span of the narrow set (requirement 2.2)", "4 x sigma_v, as a wavelength at the line", "follows from sigma_v"),
    ("redshifts the fit searches", "z +- 3 sigma_v", "pipeline.py / fit.py"),
    ("accuracy limit for a correct velocity (requirement 3.3)", "sigma_v / 3", "VERR_FRAC in pipeline.py"),
    ("where the two break filters sit", "rest 385-395 and 400-410 nm x (1 + z)", "BREAK_BANDS_REST_NM in extra_filters_test.py"),
    ("GigaBIT throughput at the filters", "the throughput curve at those wavelengths", "throughput.py"),
    ("brightness of the training galaxies", "rescaled to this cluster's members' brightnesses", "follows from the members"),
    ("share of emission-line galaxies in training", "measured from the members' Halpha; or emitter_fraction in data/clusters.csv when the spectra do not reach Halpha",
     "emitter_fraction column of data/clusters.csv, or EMITTER_FRACTION in run_bullet.py"),
    ("galaxies left out of training", "this cluster's own galaxies (by cluster name and galaxy id)", "automatic"),
    ("redshifts of the non-member galaxies", "0.02 up to 0.35, or lower if the SDSS spectra would not cover the bluest filter; the cluster +- 4 sigma is left out",
     "Z_INTERLOPER in extra_filters_test.py"),
    ("published values compared against (requirement 5.3)", "z and sigma_v columns of data/clusters.csv; the catalogue redshift for the other clusters", "data/clusters.csv"),
    ("output folder", "outputs/<cluster>_cluster_full_assessment/", "automatic"),
]
SAME_FOR_EVERY_CLUSTER = (f"{T_TOTAL_H:.0f} h in total shared equally between the filters (T_TOTAL_H in run_simulation.py); filter counts tried (N_LIST and N_NARROW in run_simulation.py); "
                          f"the feature {LINE} (FEATURE in run_simulation.py); telescope, camera and sky (config.py); 3 sigma detection and the 10% limit on wrong velocities (pipeline.py); "
                          "the three training files (TRAININGS here); random seeds (run_bullet.py)")
FOLDERS = {"filter_set": "one folder per training set: layouts_tested.csv, and with_break/ and without_break/, each with chosen_set.png (the filters over "
                         "the members' spectra), filters.csv (every filter with exposure and signal-to-noise), values.txt, requirements.csv",
           "plots": "training_comparison.png: the filter set of each training set, without and with the break filters. The folders below hold one file "
                    "per training set and case (with_break, without_break)",
           "plots/redshifts": "detected against actual redshift",
           "plots/sweeps": "galaxies measured as the exposure grows",
           "plots/velocity_errors": "error of every reported velocity",
           "plots/with_vs_without_break": "<training set>_filter_sets.png (the two sets on the same wavelength axis) and _sweeps.png (the two sweeps on the same axes)",
           "galaxies": "<training set>_<case>_galaxies.csv (every galaxy: actual and detected redshift, how often it is measured, signal-to-noise), "
                       "_one_observation.csv (one simulated 48 h observation), and <training set>_with_vs_without_break_galaxies.csv (each galaxy in both cases)",
           "tables": "<training set>_with_vs_without_break.csv and .txt (what changed), <training set>_<case>_exposure_sweep.csv; "
                     "training_comparison.csv and .txt (the training sets side by side)",
           "full_output": "<training set>_summary.txt (everything the run printed) and _run.json (every number, for other scripts)"}
CASES = (("without_break", "Without the Break Filters"), ("with_break", "With the Two Break Filters"))


def set_output(slug):
    """Point every output of this run at outputs/<slug>_cluster_full_assessment/."""
    global BASE
    BASE = os.path.join(OUT_DIR, f"{slug}_cluster_full_assessment")
    return BASE


def pool_names(data):
    """Cluster name of every galaxy in a pool file ("234.0" -> "234")."""
    return np.array([n[:-2] if n.endswith(".0") else n for n in data["cluster"].astype(str)])


# Survey name (DESI or SDSS) from a member file's name.
def survey_of(path):
    base = os.path.basename(path).lower()
    return "DESI" if base.startswith("desi") else "SDSS" if base.startswith("sdss") else os.path.splitext(base)[0]


def load_target(name="Bullet", members_file=None):
    """The cluster to assess: its member galaxies (a spectra.Cluster) and what is known about it.
    A name in data/clusters.csv gives its MUSE members; any other name is looked up among the cluster names of members_file, or of
    each file in MEMBER_FILES in turn. Returns a dict: members, info (the data/clusters.csv row, or None), source, slug (for the
    output folder), own (cluster names whose galaxies must stay out of training), catalogue_z."""
    from sim_package import clusters
    name = str(name)
    in_table = [n for n in clusters.names() if n.lower() == name.lower()]
    if in_table and members_file is None:
        info = clusters.get(in_table[0])
        members, _ = clusters.load_members(info.name)
        return dict(name=info.name, members=members, info=info, source=f"MUSE spectra ({os.path.relpath(info.dataset_dir, config.REPO)})", members_file=None,
                    slug=info.name.lower(), own={info.name}, catalogue_z=None)
    tried = []
    for rel in ([members_file] if members_file else MEMBER_FILES):
        path = rel if os.path.isabs(rel) else os.path.join(config.REPO, rel)
        if not os.path.exists(path):
            tried.append(f"{rel} (not found)")
            continue
        data = np.load(path)
        if "cluster" not in data:
            tried.append(f"{rel} (has no cluster names)")
            continue
        names = pool_names(data)
        match = [n for n in pd.unique(names) if n.lower() == name.lower()]
        idx = np.flatnonzero(names == match[0]) if match else np.array([], int)
        if len(idx) < MIN_MEMBERS:
            tried.append(f"{rel} ({len(idx)} galaxies named {name})")
            continue
        survey = survey_of(path)
        label = f"Cluster {match[0]} ({survey})" if match[0].isdigit() else f"{match[0]} ({survey})"
        members = select(load_sdss(path), idx, label)
        own = {match[0]} | (set(data["redmapper"].astype(str)[idx]) - {"", "nan"} if "redmapper" in data else set())
        slug = "".join(c if c.isalnum() else "_" for c in match[0].lower()).strip("_") + "_" + survey.lower()
        return dict(name=match[0], members=members, info=None, source=f"{survey} spectra ({os.path.relpath(path, config.REPO)})",
                    members_file=os.path.relpath(path, config.REPO), slug=slug, own=own,
                    catalogue_z=float(np.median(data["cluster_z"][idx])) if "cluster_z" in data else None)
    sys.exit(f"no cluster named {name!r} with at least {MIN_MEMBERS} galaxies. Looked in: data/clusters.csv ({'listed, but --members was given' if in_table else 'not listed'}); "
             + "; ".join(tried) + ".  See:  python3 -m Phase3_testing.cluster_full_assessment list")


TABLE_COLUMNS = ["cluster", "spectra", "members", "z", "sigma_v_kms", "published_z", "published_sigma_v_kms", "set_z", "set_sigma_v_kms",
                 "sigma_v_used_kms", "sigma_v_from", "note"]


def spectra_label(target):
    """How usable_clusters.csv names where a cluster's spectra come from: "MUSE", or "<survey> (<file>)"."""
    if target["info"] is not None:
        return "MUSE"
    return f"{survey_of(target['members_file'])} ({target['members_file']})"


def read_cluster_table():
    """usable_clusters.csv as a table, or None if the file is not there yet."""
    if not os.path.exists(CLUSTER_TABLE):
        return None
    return pd.read_csv(CLUSTER_TABLE, dtype={"cluster": str, "spectra": str})


def spread_to_use(set_value, published, measured):
    """Which velocity spread a run uses, and where it comes from: the number typed into set_sigma_v_kms if there is one, else the
    published one if there is one (and PREFER_PUBLISHED_SIGMA_V is True), else the one measured from the members."""
    blank = lambda v: v is None or pd.isna(v) or str(v).strip() == ""
    if not blank(set_value):
        return float(set_value), "set by hand"
    if PREFER_PUBLISHED_SIGMA_V and not blank(published):
        return float(published), "published"
    return (None if blank(measured) else float(measured)), "members"


def update_cluster_table(targets):
    """Add to usable_clusters.csv every cluster of the list that is not in it yet. In rows already there, the numbers typed into
    set_z, set_sigma_v_kms and the published columns are kept; only sigma_v_used_kms and sigma_v_from (which say what a run will
    use) are worked out again for every row. Returns the number of rows added."""
    new = pd.DataFrame({"cluster": targets["cluster"].astype(str), "spectra": targets["spectra"], "members": targets["members"],
                        "z": targets["z (members)"], "sigma_v_kms": targets["sigma_v km/s (members)"],
                        "published_z": targets["published z"], "published_sigma_v_kms": targets["published sigma_v km/s"],
                        "set_z": "", "set_sigma_v_kms": "", "sigma_v_used_kms": "", "sigma_v_from": "", "note": targets["note"]})[TABLE_COLUMNS]
    old = read_cluster_table()
    if old is None:
        table, added = new, len(new)
    else:
        for column in TABLE_COLUMNS:
            if column not in old:
                old[column] = ""
        have = set(zip(old["cluster"], old["spectra"]))
        extra = new[[(c, s) not in have for c, s in zip(new["cluster"], new["spectra"])]]
        table, added = pd.concat([old, extra], ignore_index=True), len(extra)
    used = [spread_to_use(s, p, m) for s, p, m in zip(table["set_sigma_v_kms"], table["published_sigma_v_kms"], table["sigma_v_kms"])]
    table["sigma_v_used_kms"] = [("" if value is None else int(round(value))) for value, _ in used]
    table["sigma_v_from"] = [source for _, source in used]
    table[TABLE_COLUMNS].to_csv(CLUSTER_TABLE, index=False)
    return added


def set_values(target):
    """(redshift, velocity spread, note) for this cluster from usable_clusters.csv. A value of None means: use the one measured from
    the members. The spread is the number in set_sigma_v_kms if there is one, else the published one if there is one (and
    PREFER_PUBLISHED_SIGMA_V is True), else None. The redshift is the number in set_z if there is one, else None."""
    members = target["members"]
    from_members = f"redshift {members.zbar:.4f} and sigma_v {members.sigma_v:.0f} km/s from the members"
    table = read_cluster_table()
    if table is None:
        return None, None, f"usable_clusters.csv not made yet (the list command makes it); {from_members}"
    row = table[(table["cluster"].str.lower() == str(target["name"]).lower()) & (table["spectra"] == spectra_label(target))]
    if not len(row):
        return None, None, f"not in usable_clusters.csv yet (the list command adds it); {from_members}"
    value = lambda column: None if column not in row or pd.isna(row[column].iloc[0]) or str(row[column].iloc[0]).strip() == "" else float(row[column].iloc[0])
    set_z = value("set_z")
    sigma_v, source = spread_to_use(value("set_sigma_v_kms"), value("published_sigma_v_kms"), None)
    note = ("usable_clusters.csv: "
            + (f"redshift {members.zbar:.4f} from the members" if set_z is None else f"redshift {set_z:.4f} set by hand (members give {members.zbar:.4f})")
            + (f"; sigma_v {members.sigma_v:.0f} km/s from the members" if sigma_v is None
               else f"; sigma_v {sigma_v:.0f} km/s, {source} (members give {members.sigma_v:.0f})"))
    return set_z, sigma_v, note


def without_own(path, target):
    """The spectra of a training file without the target cluster's own galaxies. Returns (spectra, number left out)."""
    library = load_sdss(path)
    keep = ~np.isin(np.asarray(library.ids).astype(str), np.asarray(target["members"].ids).astype(str))
    data = np.load(path)
    if "cluster" in data:
        keep &= ~np.isin(pool_names(data), list(target["own"]))
    return (library, 0) if keep.all() else (select(library, np.flatnonzero(keep)), int((~keep).sum()))


def emitter_fraction_of(target):
    """Share of emission-line galaxies the training set is matched to, and where the number comes from."""
    cluster, info = target["members"], target["info"]
    covered = np.isfinite(feature_ew(cluster, "Halpha"))
    if EMITTER_FRACTION is not None:
        return float(EMITTER_FRACTION), "set in run_bullet.py"
    if info is not None and info.emitter_fraction is not None:
        return float(info.emitter_fraction), "set in data/clusters.csv"
    if covered.all():
        return float(is_emitter(cluster).mean()), "measured from the members' Halpha"
    if not covered.any():
        return 0.0, "0: no member spectrum reaches Halpha. Set emitter_fraction for this cluster in data/clusters.csv"
    return float(is_emitter(cluster)[covered].mean()), f"measured from the {int(covered.sum())} of {cluster.n} members whose spectra reach Halpha"


def out_path(folder, name):
    """Path of an output file under outputs/cluster_full_assessment/<folder>/, making the folder."""
    d = os.path.join(BASE, folder)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def tidy_old_layout():
    """Remove files this script saved under earlier names (before each training set had a with_break and a without_break case)."""
    import shutil
    shutil.rmtree(os.path.join(BASE, "plots", "comparisons"), ignore_errors=True)
    for _, tag, _ in TRAININGS:
        old = [f"plots/{tag}_{kind}.png" for kind in ("redshifts", "sweep", "velocity_errors")]
        old += [f"plots/redshifts/{tag}_redshifts.png", f"plots/sweeps/{tag}_sweep.png", f"plots/velocity_errors/{tag}_velocity_errors.png"]
        old += [f"filter_set/{tag}/{name}" for name in ("chosen_set.png", "filters.csv", "values.txt", "requirements.csv")]
        old += [f"galaxies/{tag}_galaxies.csv", f"galaxies/{tag}_one_observation.csv", f"tables/{tag}_exposure_sweep.csv"]
        for name in old:
            if os.path.exists(os.path.join(BASE, name)):
                os.remove(os.path.join(BASE, name))


# Path of the saved numbers of the run with this training set.
def run_json(tag):
    return os.path.join(BASE, "full_output", f"{tag}_run.json")


def write_readme():
    """outputs/cluster_full_assessment/README.txt: what is in each folder, and the headline numbers of every saved run."""
    saved = [run_json(tag) for _, tag, _ in TRAININGS if os.path.exists(run_json(tag))]
    first = json.load(open(saved[0])) if saved else {}
    lines = [f"{first.get('cluster', 'Cluster')} full assessment: narrow {LINE} filters without and with the two break filters",
             f"Made by  python3 -m Phase3_testing.cluster_full_assessment {first.get('target', '<cluster>')} all  (see that file's first lines for what it does)", ""]
    if first:
        lines += [f"{first['n_members']} member galaxies, {first['source']}; mean z {first['zbar']:.4f}, sigma_v {first['sigma_v']:.0f} km/s; "
                  f"a velocity is correct within sigma_v/3 = {first['tol_kms']:.0f} km/s; median brightness {first['median_brightness_vs_bullet']:.1f} x the Bullet members'", ""]
    lines.append("FOLDERS")
    for folder, what in FOLDERS.items():
        lines.append(f"  {folder + '/':30s} {what}")
    lines += ["", f"RESULTS ({first.get('n_members', '?')} members; per {first.get('t_total_h', 48):.0f} h observation)"]
    for _, tag, label in TRAININGS:
        if not os.path.exists(run_json(tag)):
            continue
        with open(run_json(tag)) as f:
            d = json.load(f)
        lines.append(f"  Trained on {label.split(' (')[0]}  ->  filter_set/{tag}/")
        for key, name in CASES:
            c = d[key]
            e = c["narrow_edges_nm"]
            lines += [f"    {name}: {c['layout']}; narrow filters {e[0]:.2f} to {e[-1]:.2f} nm; {c['hours_each']:.1f} h per filter",
                      f"      {c['correct']:.1f} of {d['n_members']} measured correctly ({100 * c['correct'] / d['n_members']:.0f}%), {100 * c['wrong_fraction']:.1f}% of reported wrong, "
                      f"rms error {c['rms_kms']:.0f} km/s, {c['non_members_given_velocity_pct']:.2f}% of non-members given a velocity",
                      f"      galaxies measured in at least half of the observations: {c['galaxies_reached'].get('48')} at 48 h, {c['galaxies_reached'].get('960')} at 960 h, "
                      f"{c['galaxies_reached'].get('10000')} at 10,000 h",
                      f"      requirements with a limit: {'all pass' if not c['requirements_failed'] else 'FAILED: ' + '; '.join(c['requirements_failed'])}"]
        lines += [f"    What changed: tables/{tag}_with_vs_without_break.txt", ""]
    with open(os.path.join(BASE, "README.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def measured_of(result, threshold):
    """(given a velocity, correct, wrong): each (n_draws, n_galaxies)."""
    given = result["passes_checks"] & (result["dchi2_alt"] >= threshold)
    hit = given & (np.abs(result["dv"]) <= result["tol_kms"])
    return given, hit, given & ~hit


TRAININGS = [(None, "sdss_field", "SDSS field galaxies at the Bullet's redshift (data/sdss_training.npz)"),
             ("data/sdss_clusters_training.npz", "sdss_clusters", "SDSS galaxies in clusters (data/sdss_clusters_training.npz)"),
             ("data/desi_clusters_training.npz", "desi_clusters", "DESI galaxies in clusters (data/desi_clusters_training.npz)")]


TRAINING_TITLES = {"sdss_field": "SDSS Field Galaxies", "sdss_clusters": "SDSS Cluster Galaxies", "desi_clusters": "DESI Cluster Galaxies"}   # for figure titles


# Name of a training set for figure titles.
def training_title(tag):
    return TRAINING_TITLES.get(tag, tag.replace("_", " ").title())


# Short name and description of a training set, from its file path.
def training_tag(train):
    for path, tag, label in TRAININGS:
        if path == train:
            return tag, label
    name = os.path.splitext(os.path.basename(train))[0].replace("_training", "")
    return name, f"{train}"


def checks_of(edges_nm, extra, zbar, sigma_z):
    """The filter requirements that depend on the layout: True = met."""
    widths = np.diff(edges_nm)
    line_nm, sigma_nm = LINE_REST_NM[LINE] * (1 + zbar), LINE_REST_NM[LINE] * sigma_z
    n_all = len(widths) + len(extra)
    return {"2.1": bool(abs(0.5 * (edges_nm[0] + edges_nm[-1]) - line_nm) < widths.mean() / 2),
            "2.2": bool(edges_nm[-1] - edges_nm[0] >= 4 * sigma_nm),
            "2.3": bool(widths.min() >= MIN_WIDTH_NM),
            "2.4": bool(MIN_FILTERS <= n_all <= MAX_FILTERS),
            "3.1": bool(min([edges_nm[0]] + [b_[0] for b_ in extra]) >= RANGE_NM[0] and max([edges_nm[-1]] + [b_[1] for b_ in extra]) <= RANGE_NM[1])}


def draw_layout(ax, edges, bands, cluster, title, x_range=None, title_size=10):
    """One panel in the style of plot_filters.py: the narrow filters (blue) and the break filters (orange) with every member's
    spectrum at its own redshift (grey), its Ca H+K feature in red, and a tick at each member's line centre."""
    from sim_package.filters import transmission
    from sim_package.lines import CONTINUUM_WINDOWS_NM
    edges = np.asarray(edges, float)
    zbar, sigma_z = cluster.zbar, cluster.sigma_z
    lo = min([edges[0], LINE_REST_NM[LINE] * (1 + zbar - 4 * sigma_z)] + [b_[0] for b_ in bands]) - 4
    hi = max([edges[-1], LINE_REST_NM[LINE] * (1 + zbar + 4 * sigma_z)] + [b_[1] for b_ in bands]) + 4
    lo, hi = x_range or (lo, hi)
    lam_p = np.linspace(lo, hi, 4000)
    for j, b_ in enumerate(bands):                                            # break filters, behind the narrow ones
        Tb = transmission(np.array(b_), lam_p)[0]
        ax.fill_between(lam_p, Tb, alpha=0.18, color="C1")
        ax.plot(lam_p, Tb, color="C1", lw=1, label=f"Break Filters ({len(bands)})" if j == 0 else None)
    for j, Tn in enumerate(transmission(edges, lam_p)):
        ax.fill_between(lam_p, Tn, alpha=0.25, color="C0")
        ax.plot(lam_p, Tn, color="C0", lw=1, label=f"Narrow {LINE} Filters ({len(edges) - 1})" if j == 0 else None)
    (_, feature_lo), (feature_hi, _) = CONTINUUM_WINDOWS_NM[LINE]             # the feature lies between the two continuum windows
    for i in range(cluster.n):                                                # every member, at its own redshift
        wave_rest, flux_ = cluster.rest[i]
        spec = np.interp(lam_p, wave_rest * (1 + cluster.z[i]), flux_, left=np.nan, right=np.nan)
        spec = 0.95 * spec / np.nanmax(spec)
        ax.plot(lam_p, spec, color="0.3", lw=0.5, alpha=0.25, label=f"Member Spectra ({cluster.n}), Each Scaled to Its Own Maximum" if i == 0 else None)
        in_feature = (lam_p > feature_lo * (1 + cluster.z[i])) & (lam_p < feature_hi * (1 + cluster.z[i]))
        ax.plot(lam_p[in_feature], spec[in_feature], color="C3", lw=0.7, alpha=0.5, label=f"{LINE} Feature of Each Member" if i == 0 else None)
    line_obs = LINE_REST_NM[LINE] * (1 + cluster.z)                           # where each member's line sits
    ax.plot(line_obs, np.full_like(line_obs, 1.02), "|", color="C3", ms=10, label=f"{LINE} Centre of Each Member ({cluster.n})")
    ax.set_xlim(lo, hi); ax.set_ylim(0, 1.08)
    ax.set_ylabel("Transmission"); ax.set_title(title, fontsize=title_size)


# The whole assessment of one cluster with one training set: steps 0 to 7 at the top of this file. Returns True if the set with break filters fails no checked requirement.
def main(name="Bullet", train=None, show=True, members_file=None):
    target_cluster = load_target(name, members_file)
    set_output(target_cluster["slug"])
    tag, train_label = training_tag(train)
    cluster, info = target_cluster["members"], target_cluster["info"]
    zbar, sigma_z, sigma_v = cluster.zbar, cluster.sigma_z, cluster.sigma_v
    set_z, set_sigma_v, table_note = set_values(target_cluster)                # set by hand, else published, else the members' values
    if set_z is not None or set_sigma_v is not None:
        zbar = cluster.zbar if set_z is None else set_z
        sigma_v = cluster.sigma_v if set_sigma_v is None else set_sigma_v
        sigma_z = sigma_v * (1.0 + zbar) / C_KMS
    tol = VERR_FRAC * sigma_v
    bands = [(lo * (1 + zbar), hi * (1 + zbar)) for lo, hi in xf.BREAK_BANDS_REST_NM]
    say("0. Inputs")
    say(f"   cluster     : {cluster.name}, {cluster.n} member galaxies with spectra; mean z {zbar:.4f}, sigma_v {sigma_v:.0f} km/s")
    say(f"   table       : {table_note}")
    say(f"   spectra     : {target_cluster['source']}; median brightness {np.median(brightness(cluster)) / BULLET_MEDIAN:.1f} x the Bullet members'")
    say(f"   feature     : {LINE}, rest {LINE_REST_NM[LINE]:.2f} nm, observed at {LINE_REST_NM[LINE] * (1 + zbar):.2f} nm")
    if LINE != "Ca H+K":
        say("   NOTE        : the two break filters sit at the 4000 A break beside Ca H+K and are only tested with that feature. "
            "For this feature read the result WITHOUT the break filters.")
    say(f"   telescope   : {config.APERTURE_M} m, {config.PIXEL_SCALE_ARCSEC} arcsec per pixel, read noise {config.READ_NOISE_E} e-, dark current {config.DARK_CURRENT_E_S} e-/pixel/s, "
        f"sky {config.SKY_MAG} mag/arcsec^2, {config.PHOT_APERTURE_DIAM_ARCSEC} arcsec aperture")
    say(f"   exposure    : {T_TOTAL_H:.0f} h in total, shared equally between the filters")
    say(f"   training    : {train_label}, scaled to the members' brightness, at simulated redshifts")
    say(f"   break filters: {bands[0][0]:.1f}-{bands[0][1]:.1f} nm and {bands[1][0]:.1f}-{bands[1][1]:.1f} nm "
          f"(GigaBIT throughput {100 * float(throughput_at(np.array([np.mean(bands[0])]))[0]):.0f}% and {100 * float(throughput_at(np.array([np.mean(bands[1])]))[0]):.0f}%)")
    say(f"   rules       : line detected at {DETECT_SIGMA:.0f} sigma; correct = within sigma_v/3 = {tol:.0f} km/s; wrong velocities at most {100 * MAX_WRONG_FRACTION:.0f}% of reported")

    # the same training procedure, redshift draws and templates as run_bullet.py
    rng = np.random.default_rng(TRAIN_SEED)
    fraction, fraction_how = emitter_fraction_of(target_cluster)
    field = load_sdss()                                                       # SDSS field galaxies: the non-members, whatever the training set
    full, left_out = (field, 0) if train is None else without_own(os.path.join(config.REPO, train), target_cluster)
    say(f"   training use: {full.n} spectra" + (f" ({left_out} of this cluster's own galaxies left out)" if left_out else "")
        + f"; emission-line share {fraction:.2f} ({fraction_how})\n")
    library = mix_population(full, fraction, rng)
    library_half, test_half = np.arange(library.n) % 2, np.arange(cluster.n) % 2
    target = brightness(cluster)
    training = []
    for _ in range(N_TRAIN):
        index = rng.choice(library.n, size=cluster.n, replace=library.n < cluster.n)
        sample = scaled_to(select(library, index), rng.permutation(target))
        training.append((with_redshifts(sample, gaussian_redshifts(cluster.n, zbar, sigma_z, rng)), library_half[index]))
    templates = build_templates(library, LINE)[0]              # wide enough for the break filters
    wide_pad, _spectra.TEMPLATE_PAD_NM = _spectra.TEMPLATE_PAD_NM, NARROW_PAD_NM
    templates_narrow = build_templates(library, LINE)[0]       # exactly run_bullet.py's templates, for the narrow filters alone
    _spectra.TEMPLATE_PAD_NM = wide_pad

    # Observe every training cluster through one filter set (narrow edges plus extra bands).
    def passes_for(edges_nm, extra, n_draws=N_DRAWS_TRAIN):
        prep = xf.prepare(edges_nm, extra, templates, zbar, sigma_z)
        times = np.full(len(prep["T"]), T_TOTAL_H * 3600.0 / len(prep["T"]))
        return [xf.run(c, prep, half, times, n_draws, seed=k) for k, (c, half) in enumerate(training)]

    def train(edges_z, line):
        """Cost of one narrow set with the two break filters in place, and its ambiguity threshold (from the training clusters)."""
        passes = passes_for(edges_to_nm(edges_z, line), bands)
        threshold = calibrate_ambiguity(passes)
        return float(np.mean([rescore(p, threshold)["cost"] for p in passes])), threshold

    # non-members: SDSS field spectra at other redshifts with member-like brightness
    rng_i = np.random.default_rng(FINAL_SEED + 1)
    blue_limit = (bands[0][0] - 0.5 * (bands[0][1] - bands[0][0])) / BLUE_END_REST_NM - 1.0    # beyond this the SDSS spectra do not cover the bluest filter
    z_range = (xf.Z_INTERLOPER[0], min(xf.Z_INTERLOPER[1], round(blue_limit, 3)))
    if z_range[1] - z_range[0] < 8 * sigma_z:
        sys.exit(f"{cluster.name} at z {zbar:.3f}: the SDSS field spectra cannot stand in for non-members at this redshift (range {z_range})")
    z_i = rng_i.uniform(*z_range, size=4 * xf.N_INTERLOPERS)
    z_i = z_i[np.abs(z_i - zbar) > 4 * sigma_z][:xf.N_INTERLOPERS]
    index = rng_i.choice(field.n, size=len(z_i), replace=field.n < len(z_i))
    outsiders = with_redshifts(scaled_to(select(field, index), rng_i.choice(target, size=len(z_i))), z_i)

    # 1a. the narrow filters alone: run_bullet.py's own procedure (same functions, filter counts and pick rule)
    def train_narrow(edges_z, line):
        prep_ = prepare(edges_to_nm(edges_z, line), templates_narrow, zbar, sigma_z)
        passes = [run_pass(c, prep_, half, T_TOTAL_H, NOISE_CASE, N_DRAWS_TRAIN, seed=k) for k, (c, half) in enumerate(training)]
        threshold = calibrate_ambiguity(passes)
        return float(np.mean([rescore(p_, threshold)["cost"] for p_ in passes])), threshold

    t0 = time.time()
    narrow_results = optimize_all(lambda e, line: train_narrow(e, line)[0], [LINE], N_LIST, zbar, sigma_z, lambda line: MIN_WIDTH_NM / LINE_REST_NM[line], vary_widths=VARY_WIDTHS)
    tried = []
    for r in narrow_results[:N_FINAL]:
        e_nm = edges_to_nm(r["edges_z"], LINE)
        thr = train_narrow(r["edges_z"], LINE)[1]
        prep_ = prepare(e_nm, templates_narrow, zbar, sigma_z)
        res = run_pass(cluster, prep_, test_half, T_TOTAL_H, NOISE_CASE, N_DRAWS_FINAL, seed=FINAL_SEED, ambiguity_dchi2=thr)
        out_ = run_pass(outsiders, prep_, np.arange(len(z_i)) % 2, T_TOTAL_H, NOISE_CASE, xf.N_DRAWS_INTERLOPER, seed=FINAL_SEED + 2, ambiguity_dchi2=thr)
        sc = res["score"]
        tried.append(dict(n_filters=int(r["n"]), hours_each=T_TOTAL_H / r["n"], correct=float(sc["n_hit"]), wrong=float(sc["n_wrong"]),
                          wrong_fraction=float(wrong_fraction([res], thr)), rms_kms=float(sc["rms_kms"]), cost=float(sc["cost"]), threshold=float(thr),
                          false_pct=float(100 * out_["measured"].mean()), checks=checks_of(e_nm, [], zbar, sigma_z), edges_nm=np.asarray(e_nm, float),
                          result=res, prep=prep_))
    ok_ = [x for x in tried if x["wrong_fraction"] <= MAX_WRONG_FRACTION]
    narrow = min(ok_ or tried, key=lambda x: x["cost"])                       # run_bullet.py's rule: lowest cost among the reliable sets
    say(f"1. Design, narrow filters alone: {sum(r['passes'] for r in narrow_results)} filter sets scored in {time.time() - t0:.0f} s; "
        f"chosen {narrow['n_filters']} filters, {narrow['edges_nm'][0]:.2f} to {narrow['edges_nm'][-1]:.2f} nm"
        + ("" if ok_ else "   NOTE: no narrow set keeps wrong velocities within the limit; the lowest-cost one is taken"))

    # 1b. narrow filters designed with the two break filters in place
    t0 = time.time()
    results = optimize_all(lambda e, line: train(e, line)[0], [LINE], N_NARROW, zbar, sigma_z, lambda line: MIN_WIDTH_NM / LINE_REST_NM[line], vary_widths=VARY_WIDTHS)
    say(f"   Design, with the two break filters: {sum(r['passes'] for r in results)} filter sets scored in {time.time() - t0:.0f} s "
        f"(Nelder-Mead evaluations per filter count: {', '.join(str(r['nm_sets']) for r in sorted(results, key=lambda r: r['n']))}; limit 300)")

    def test(edges_nm, extra, threshold):
        """One set on the real members and on the non-members."""
        prep = xf.prepare(edges_nm, extra, templates, zbar, sigma_z)
        times = np.full(len(prep["T"]), T_TOTAL_H * 3600.0 / len(prep["T"]))
        r = xf.run(cluster, prep, test_half, times, N_DRAWS_FINAL, seed=FINAL_SEED)
        given, hit, wrong = measured_of(r, threshold)
        out = xf.run(outsiders, prep, np.arange(len(z_i)) % 2, times, xf.N_DRAWS_INTERLOPER, seed=FINAL_SEED + 2)
        s = rescore(r, threshold)
        n_all = len(prep["T"])
        checks = checks_of(edges_nm, extra, zbar, sigma_z)
        return dict(result=r, prep=prep, n_filters=n_all, hours_each=times[0] / 3600.0, correct=float(hit.sum(1).mean()), wrong=float(wrong.sum(1).mean()),
                    wrong_fraction=float(wrong.sum() / max(given.sum(), 1)), rms_kms=float(s["rms_kms"]), cost=float(s["cost"]), threshold=float(threshold),
                    false_pct=float(100 * measured_of(out, threshold)[0].mean()), checks=checks, edges_nm=np.asarray(edges_nm, float))

    # 2. test
    say(f"\n2. Test on the {cluster.n} real members ({N_DRAWS_FINAL} noise draws) and on {len(z_i)} non-members:")
    say(f"   {'set':44s} {'filters':>7s} {'h each':>6s} {'correct':>8s} {'wrong %':>8s} {'rms km/s':>9s} {'cost':>7s} {'non-members given a velocity':>29s}  requirements")
    rows = []
    n_ref = narrow["n_filters"]
    rows.append((f"{n_ref} narrow filters alone", narrow, False))
    if n_ref + 2 <= MAX_FILTERS:                                              # the same narrow set with the two break filters added can be chosen too
        rows.append((f"the same {n_ref} narrow + 2 break filters", test(narrow["edges_nm"], bands, narrow["threshold"]), True))
    for r in sorted(results, key=lambda r: r["n"]):
        edges_nm = edges_to_nm(r["edges_z"], LINE)
        rows.append((f"{r['n']} narrow + 2 break, designed together", test(edges_nm, bands, train(r["edges_z"], LINE)[1]), True))
    for label, t, _ in rows:
        failed = [k for k, ok in t["checks"].items() if not ok] + ([] if t["wrong_fraction"] <= MAX_WRONG_FRACTION else ["3.4 (wrong over 10%)"])
        say(f"   {label:44s} {t['n_filters']:7d} {t['hours_each']:6.1f} {t['correct']:8.1f} {100 * t['wrong_fraction']:7.1f}% {t['rms_kms']:9.0f} {t['cost']:7.1f} {t['false_pct']:28.2f}%  "
              f"{'all pass' if not failed else 'FAILS ' + ', '.join(failed)}")
    candidates = [(label, t) for label, t, designed in rows if designed]
    reliable = [x for x in candidates if x[1]["wrong_fraction"] <= MAX_WRONG_FRACTION]
    complete = [x for x in reliable if all(x[1]["checks"].values())]
    label, best = min(complete or reliable or candidates, key=lambda x: x[1]["cost"])
    edges, threshold, prep = best["edges_nm"], best["threshold"], best["prep"]
    n_all = best["n_filters"]
    say("   (cost = the optimizer's score on the real members: lower is better. The chosen set is the lowest-cost layout with the break filters")
    say("    that keeps wrong velocities within the limit and passes the filter requirements.)")
    say(f"\n   Chosen: {label}" + ("" if complete else "   NOTE: no set meets both the reliability rule and every filter requirement"))
    say(f"   narrow filters [nm]: {np.round(edges, 2)}")
    say(f"   {best['correct']:.1f} of {cluster.n} measured correctly ({100 * best['correct'] / cluster.n:.0f}%), {100 * best['wrong_fraction']:.1f}% of reported wrong, "
          f"rms error {best['rms_kms']:.0f} km/s; {best['false_pct']:.2f}% of non-members given a velocity")

    # the two cases assessed in full: the chosen layout with the break filters, and the narrow filters alone
    def times_for(n, hours):
        return np.full(n, float(hours) * 3600.0 / n)

    cases = [dict(key="with_break", name="With the Two Break Filters", layout=label, t=best, bands=bands,
                  observe=lambda hours, n: xf.run(cluster, best["prep"], test_half, times_for(best["n_filters"], hours), n, seed=FINAL_SEED),
                  training_passes=lambda: passes_for(best["edges_nm"], bands, n_draws=N_DRAWS_FINAL)),
             dict(key="without_break", name="Without the Break Filters", layout=f"{n_ref} narrow filters alone", t=narrow, bands=[],
                  observe=lambda hours, n: run_pass(cluster, narrow["prep"], test_half, float(hours), NOISE_CASE, n, seed=FINAL_SEED),
                  training_passes=lambda: [run_pass(c_, narrow["prep"], half, T_TOTAL_H, NOISE_CASE, N_DRAWS_FINAL, seed=k) for k, (c_, half) in enumerate(training)])]
    try:                                                                      # noise.py against Gia-E: the same for both cases, so run once
        emma = subprocess.run([sys.executable, "-m", "Phase1_baseline.test_match_emma_noise"], cwd=config.REPO, capture_output=True, text=True).stdout
    except Exception:
        emma = ""
    emma_line = next((l.strip() for l in emma.splitlines() if "worst difference" in l), "test did not run")
    import glob
    import resource
    import warnings
    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    tidy_old_layout()
    figures_to_close = []

    def assess(case):
        """Steps 3 to 6 for one filter set: exposure sweep, velocity accuracy, requirements, final result. Saves its files and plots."""
        key, t, bands_c = case["key"], case["t"], case["bands"]
        edges, threshold, prep, n_all = t["edges_nm"], t["threshold"], t["prep"], t["n_filters"]
        widths = np.diff(edges)
        what = f"{len(widths)} narrow + {len(bands_c)} break filters" if bands_c else f"{len(widths)} narrow filters, no break filters"
        What = f"{len(widths)} Narrow + {len(bands_c)} Break Filters" if bands_c else f"{len(widths)} Narrow Filters, No Break Filters"
        log_start = len(LOG)
        say(f"\n{'=' * 110}\n{case['name'].upper()}: {case['layout']} ({what}; {t['hours_each']:.1f} h per filter)\n{'=' * 110}")

        # 3. exposure sweep of this set (not re-optimized)
        say(f"\n3. Exposure sweep, {case['name'].lower()} (set not re-optimized; {N_DRAWS_SWEEP} noise draws per time):")
        say(f"   {'total h':>9s} {'h per filter':>12s} {'correct':>8s} {'wrong':>6s} {'wrong %':>8s}")
        p_hits, sweep = [], []
        for hours in TIMES_H:
            given, hit, wrong = measured_of(case["observe"](hours, N_DRAWS_SWEEP), threshold)
            p_hits.append(hit.mean(0))
            sweep.append(dict(total_h=hours, h_per_filter=hours / n_all, correct=float(hit.sum(1).mean()), wrong=float(wrong.sum(1).mean()),
                              wrong_pct=float(100 * wrong.sum() / max(given.sum(), 1))))
            say(f"   {hours:9,.0f} {hours / n_all:12,.1f} {sweep[-1]['correct']:8.1f} {sweep[-1]['wrong']:6.1f} {sweep[-1]['wrong_pct']:7.0f}%")
        p_hits = np.array(p_hits)
        first = [next((TIMES_H[k] for k in range(len(TIMES_H)) if p_hits[k, i] >= HALF), None) for i in range(cluster.n)]
        say(f"   Galaxies measured correctly in at least {100 * HALF:.0f}% of observations:")
        reached = []
        for hours in TIMES_H:
            reached.append(sum(f is not None and f <= hours for f in first))
            say(f"     by {hours:9,.0f} h: {reached[-1]:2d} of {cluster.n}")
        never = [str(cluster.ids[i]) for i in range(cluster.n) if first[i] is None]
        all_at = next((hours for hours, k in zip(TIMES_H, reached) if k == cluster.n), None)
        most = max(reached)
        say(f"   All {cluster.n} are reached at {all_at:,} h." if all_at else
            f"   Not all are reached: {most} of {cluster.n} at most (first reached at {TIMES_H[reached.index(most)]:,} h); {len(never)} never within {TIMES_H[-1]:,} h.")

        # 4. velocity accuracy at T_TOTAL_H
        given, hit, wrong = measured_of(t["result"], threshold)
        dv = t["result"]["dv"]
        err = np.abs(dv[given])
        acc = dict(reported_per_observation=float(given.sum(1).mean()), rms_reported=float(np.sqrt(np.mean(dv[given] ** 2))), rms_correct=t["rms_kms"],   # as in run_bullet.py
                   median_abs=float(np.median(err)), p68=float(np.percentile(err, 68)), p95=float(np.percentile(err, 95)),
                   within_tol_pct=float(100 * np.mean(err <= tol)), bias=float(np.mean(dv[hit])))
        say(f"\n4. Velocity accuracy at {T_TOTAL_H:.0f} h, {case['name'].lower()} ({acc['reported_per_observation']:.1f} velocities reported per observation):")
        say(f"   of the reported velocities, {acc['within_tol_pct']:.1f}% are within sigma_v/3 = {tol:.0f} km/s of the truth")
        say(f"   error of the correct ones: rms {acc['rms_correct']:.0f} km/s, mean (bias) {acc['bias']:+.0f} km/s")
        say(f"   all reported: half are within {acc['median_abs']:.0f} km/s, 68% within {acc['p68']:.0f} km/s, 95% within {acc['p95']:.0f} km/s")
        say(f"   galaxies measured correctly in at least half of the observations: {int((hit.mean(0) >= HALF).sum())} of {cluster.n}")

        # cluster mean redshift and velocity spread recovered from the reported velocities (Req 5.3)
        z_fit = cluster.z[None, :] + dv * (1 + cluster.z[None, :]) / C_KMS
        zs, sv, zt, st = [], [], [], []
        for k in range(len(dv)):
            if given[k].sum() >= 3:
                zz, true = z_fit[k, given[k]], cluster.z[given[k]]
                zs.append(zz.mean()); sv.append(C_KMS * zz.std(ddof=1) / (1 + zz.mean()))
                zt.append(true.mean()); st.append(C_KMS * true.std(ddof=1) / (1 + true.mean()))   # the same galaxies at their true redshifts
        published = (f"published: z {float(info.z):.3f}, sigma_v {float(info.sigma_v):.0f} +- {float(info.sigma_v_err):.0f} km/s" if info is not None
                     else f"catalogue redshift {target_cluster['catalogue_z']:.4f}; no published sigma_v in the repo" if target_cluster["catalogue_z"] is not None
                     else "no published values in the repo")
        recovered = (f"z {np.mean(zs):.4f} +- {np.std(zs):.4f}, sigma_v {np.mean(sv):.0f} +- {np.std(sv):.0f} km/s" if zs else "too few velocities")
        same_true = (f"same galaxies, true: z {np.mean(zt):.4f}, sigma_v {np.mean(st):.0f} km/s" if zt else "")
        ok_52 = bool(zs) and abs(np.mean(sv) - np.mean(st)) <= np.std(sv) and abs(np.mean(zs) - np.mean(zt)) <= np.std(zs)
        if info is not None and sv:
            apart = abs(np.mean(sv) - float(info.sigma_v)) / float(np.hypot(np.std(sv), float(info.sigma_v_err)))
            published += f" ({apart:.1f} combined standard deviations apart in sigma_v)"

        # 5. requirements
        passes = case["training_passes"]()
        train_hit = float(np.mean([measured_of(p, threshold)[1].sum(1).mean() for p in passes]))
        train_rms = float(np.sqrt(np.mean(np.concatenate([p["dv"][measured_of(p, threshold)[1]] for p in passes]) ** 2)))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3 if sys.platform == "darwin" else 1024.0 ** 2)   # GB
        n_other = len(glob.glob(os.path.join(OUT_DIR, "clusters", "*_design*.json")))
        n_assessed = len(set(glob.glob(os.path.join(OUT_DIR, "*_cluster_full_assessment"))) | {BASE})
        line_nm, sigma_nm = LINE_REST_NM[LINE] * (1 + zbar), LINE_REST_NM[LINE] * sigma_z
        c = t["checks"]
        lo_all, hi_all = min([edges[0]] + [b_[0] for b_ in bands_c]), max([edges[-1]] + [b_[1] for b_ in bands_c])
        req = [
            ("1.1-1.3", "physical filter: size, pixel loss, wedge", "not part of the simulation", "for the filter vendor", None),
            ("2.1", "centre of the narrow set minus the line at mean z", f"{abs(0.5 * (edges[0] + edges[-1]) - line_nm):.2f} nm", f"below BW/2 = {widths.mean() / 2:.2f} nm", c["2.1"]),
            ("2.2", "span of the narrow set", f"{edges[-1] - edges[0]:.2f} nm", f"at least 4 sigma = {4 * sigma_nm:.2f} nm", c["2.2"]),
            ("2.3", "narrowest filter (FWHM)", f"{widths.min():.2f} nm", f"at least {MIN_WIDTH_NM} nm", c["2.3"]),
            ("2.4", "number of filters", f"{n_all} ({len(widths)} narrow + {len(bands_c)} break)", f"{MIN_FILTERS} to {MAX_FILTERS}", c["2.4"]),
            ("3.1", "wavelength range of all the filters", f"{lo_all:.1f} to {hi_all:.1f} nm", f"inside {RANGE_NM[0]:.0f} to {RANGE_NM[1]:.0f} nm", c["3.1"]),
            ("3.1", "members with the line measured correctly", f"{100 * t['correct'] / cluster.n:.0f}% ({t['correct']:.1f} of {cluster.n})", "higher is better (no limit set)", None),
            ("3.2", "signal at least 3 x noise", f"applied to every galaxy: {acc['reported_per_observation']:.1f} of {cluster.n} pass", f"feature depth at least {DETECT_SIGMA:.0f} x its noise", None),
            ("3.2", "total exposure", f"{T_TOTAL_H:.0f} h ({T_TOTAL_H / 12:.0f} x 12 h), {t['hours_each']:.1f} h per filter", "at most 48 h (F7)", T_TOTAL_H <= 48),
            ("3.3", "velocity error of the correct ones", f"rms {acc['rms_correct']:.0f} km/s", f"within sigma_v/3 = {tol:.0f} km/s", acc["rms_correct"] <= tol),
            ("3.4", "wrong velocities among those reported", f"{100 * t['wrong_fraction']:.1f}%", f"at most {100 * MAX_WRONG_FRACTION:.0f}%", t["wrong_fraction"] <= MAX_WRONG_FRACTION),
            ("3.5", "members measured correctly", f"{t['correct']:.1f} of {cluster.n}", "more is better (no limit set)", None),
            ("4.1", "filter temperature rating", "not part of the simulation", "for the filter vendor", None),
            ("5.1", "inputs modelled", "exposure time, line, filter bandwidths, real spectra", "all the listed inputs", True),
            ("5.2", "simulated velocities recovered (training clusters)", f"{train_hit:.1f} of {cluster.n} correct, rms {train_rms:.0f} km/s", "agreement within uncertainty (no number set)", None),
            ("5.2", "cluster values from the reported velocities", recovered, same_true, ok_52),
            ("5.3", "the same against published values", recovered, published, None),
            ("5.4", "noise sources in noise.py", "source shot, sky, dark current, read noise", "all 4", True),
            ("5.5", "noise.py against Gia-E", emma_line.replace("worst difference over ", "worst of "), "equal within 0.01 mag", "PASS" in emma),
            ("5.6", "clusters the design process has run on", f"{n_assessed} full assessments and {n_other} saved designs of other clusters", "more is better (no limit set)", None),
            ("6.1", "first-time user needs no help", "not checked by the simulation", "0 times", None),
            ("6.2", "peak memory of this run", f"{peak:.1f} GB", "smaller is better (no limit set)", None),
            ("6.3", "input data publicly available", "SDSS, MUSE and DESI spectra are public", "100%", True),
        ]
        say(f"\n5. Requirements, {case['name'].lower()} ({what}, {T_TOTAL_H:.0f} h):")
        say(f"   {'req':8s} {'what':52s} {'value':52s} {'limit':52s} result")
        for r in req:
            say(f"   {r[0]:8s} {r[1]:52s} {r[2]:52s} {r[3]:52s} {'-' if r[4] is None else 'PASS' if r[4] else 'FAIL'}")
        failed = [f"{r[0]} {r[1]}" for r in req if r[4] is False]
        say(f"\n   {'Every requirement with a limit that the simulation can check passes.' if not failed else 'FAILED: ' + '; '.join(failed)}")
        if st:
            say(f"   Note on 5.3: the galaxies that are measured are the bright ones, and their own true velocity spread ({np.mean(st):.0f} km/s) is smaller than")
            say(f"   that of all {cluster.n} members ({sigma_v:.0f} km/s). The velocities recover the spread of the galaxies measured, not of the whole cluster.")

        # 6. final result: filters with their signal-to-noise, counts, and every galaxy's actual and detected redshift
        times = times_for(n_all, T_TOTAL_H)
        lam, T = prep["lam"], prep["T"]
        e_sky = sky_e_rate(lam, T)
        snr = np.array([SNR_filters(e_rate_local(lam, np.interp(lam, w * (1 + z), f), T), e_sky, times)[0] for (w, f), z in zip(cluster.rest, cluster.z)])   # [galaxy, filter]
        brightest = int(np.argmax(target))
        lower = np.concatenate([edges[:-1], [b[0] for b in bands_c]]); upper = np.concatenate([edges[1:], [b[1] for b in bands_c]])
        centres = 0.5 * (lower + upper)
        filters = pd.DataFrame({"filter": np.arange(1, n_all + 1), "kind": ["narrow"] * len(widths) + ["break"] * len(bands_c), "lower_edge_nm": np.round(lower, 2),
                                "upper_edge_nm": np.round(upper, 2), "centre_nm": np.round(centres, 2), "fwhm_nm": np.round(upper - lower, 2),
                                "hours": t["hours_each"], "throughput_pct": np.round(100 * throughput_at(centres), 0),
                                "snr_median_galaxy": np.round(np.median(snr, axis=0), 2), "snr_brightest_galaxy": np.round(snr[brightest], 1)})
        say(f"\n6. Final result for {cluster.name}, {case['name'].lower()}")
        say(f"   Filter set: {what} = {n_all} filters; {T_TOTAL_H:.0f} h in total, {t['hours_each']:.1f} h per filter")
        say(f"   {'filter':>6s} {'kind':7s} {'from nm':>8s} {'to nm':>8s} {'centre':>8s} {'FWHM':>6s} {'hours':>6s} {'throughput':>10s} {'S/N median galaxy':>18s} {'S/N brightest':>14s}")
        for _, f_ in filters.iterrows():
            say(f"   {int(f_['filter']):6d} {f_['kind']:7s} {f_['lower_edge_nm']:8.2f} {f_['upper_edge_nm']:8.2f} {f_['centre_nm']:8.2f} {f_['fwhm_nm']:6.2f} {f_['hours']:6.1f} "
                f"{f_['throughput_pct']:9.0f}% {f_['snr_median_galaxy']:18.2f} {f_['snr_brightest_galaxy']:14.1f}")
        say("   (S/N = signal-to-noise of the galaxy's light through that filter in its exposure)")
        say(f"\n   Galaxies, per observation of {T_TOTAL_H:.0f} h (average of {N_DRAWS_FINAL} simulated observations):")
        say(f"     in the sample                 {cluster.n}")
        say(f"     given a velocity              {given.sum(1).mean():5.1f}  ({100 * given.mean():.0f}% of the sample)")
        say(f"     velocity correct              {hit.sum(1).mean():5.1f}  ({100 * hit.mean():.0f}% of the sample)")
        say(f"     velocity wrong                {wrong.sum(1).mean():5.1f}  ({100 * t['wrong_fraction']:.1f}% of those given a velocity; limit {100 * MAX_WRONG_FRACTION:.0f}%)")
        say(f"     no velocity                   {cluster.n - given.sum(1).mean():5.1f}")
        say(f"     non-members given a velocity  {t['false_pct']:.2f}% of non-members")
        say(f"   Velocity error of the correct ones: rms {acc['rms_correct']:.0f} km/s; of all given: 68% within {acc['p68']:.0f} km/s")
        say(f"   Longer exposure: {reached[TIMES_H.index(48)] if 48 in TIMES_H else '-'} galaxies at 48 h, "
            + ", ".join(f"{k} at {hours:,} h" for hours, k in zip(TIMES_H, reached) if hours in (192, 960, 4800, 10000)) + f"; at most {most} of {cluster.n}")

        # every galaxy: actual and detected redshift (detected = median over the observations in which it was given a velocity)
        z_det = np.where(given, z_fit, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z_med, z_sd = np.nanmedian(z_det, axis=0), np.nanstd(z_det, axis=0)
            dv_med = np.nanmedian(np.where(given, dv, np.nan), axis=0)
        per = pd.DataFrame({"galaxy": [str(i) for i in cluster.ids], "z_actual": cluster.z, "z_detected": z_med, "z_detected_scatter": z_sd,
                            "velocity_error_kms": dv_med, "given_velocity_pct": 100 * given.mean(0), "correct_pct": 100 * hit.mean(0), "wrong_pct": 100 * wrong.mean(0),
                            "snr_per_narrow_filter": np.median(snr[:, :len(widths)], axis=1), "brightness_vs_median": target / np.median(target),
                            "emission_lines": is_emitter(cluster), "first_measured_at_h": [f if f is not None else np.nan for f in first]})
        unsorted = per.copy()
        per = per.sort_values(["correct_pct", "snr_per_narrow_filter"], ascending=False).reset_index(drop=True)
        shown = per[per["given_velocity_pct"] > 0]
        say(f"\n   Every galaxy given a velocity in at least one of the {N_DRAWS_FINAL} observations ({len(shown)} of {cluster.n}; all {cluster.n} are in galaxies/{tag}_{key}_galaxies.csv):")
        say(f"   {'galaxy':>10s} {'actual z':>9s} {'detected z':>10s} {'+-':>7s} {'error km/s':>10s} {'given a velocity':>16s} {'correct':>8s} {'S/N per filter':>14s}")
        for _, g in shown.iterrows():
            say(f"   {g['galaxy']:>10s} {g['z_actual']:9.4f} {g['z_detected']:10.4f} {g['z_detected_scatter']:7.4f} {g['velocity_error_kms']:+10.0f} "
                f"{g['given_velocity_pct']:15.0f}% {g['correct_pct']:7.0f}% {g['snr_per_narrow_filter']:14.1f}")
        # one simulated observation, as it would come out of one 48 h run
        k0 = 0
        one = pd.DataFrame({"galaxy": [str(i) for i in cluster.ids], "z_actual": cluster.z, "z_detected": np.where(given[k0], z_fit[k0], np.nan),
                            "velocity_error_kms": np.where(given[k0], dv[k0], np.nan),
                            "result": np.where(hit[k0], "correct", np.where(wrong[k0], "wrong", "no velocity"))})
        got = one[one["result"] != "no velocity"].sort_values("z_actual")
        say(f"\n   One simulated observation ({T_TOTAL_H:.0f} h): {len(got)} galaxies given a velocity, {int((got['result'] == 'correct').sum())} correct, {int((got['result'] == 'wrong').sum())} wrong")
        say(f"   {'galaxy':>10s} {'actual z':>9s} {'detected z':>10s} {'error km/s':>10s}  result")
        for _, g in got.iterrows():
            say(f"   {g['galaxy']:>10s} {g['z_actual']:9.4f} {g['z_detected']:10.4f} {g['velocity_error_kms']:+10.0f}  {g['result']}")

        # save this case's tables
        set_dir = f"filter_set/{tag}/{key}"
        filters.to_csv(out_path(set_dir, "filters.csv"), index=False)
        per.to_csv(out_path("galaxies", f"{tag}_{key}_galaxies.csv"), index=False)
        one.to_csv(out_path("galaxies", f"{tag}_{key}_one_observation.csv"), index=False)
        req_table = pd.DataFrame(req, columns=["requirement", "what", "value", "limit", "passed"])
        req_table["result"] = [("not checked by the simulation" if "simulation" in v_ else "no limit set") if r_ is None else "PASS" if r_ else "FAIL"
                               for r_, v_ in zip(req_table.pop("passed"), req_table["value"])]
        req_table.to_csv(out_path(set_dir, "requirements.csv"), index=False)
        sweep_table = pd.DataFrame(sweep).assign(galaxies_measured_in_half_of_observations=reached)
        sweep_table["wrong_limit_3_4"] = np.where(sweep_table["wrong_pct"] <= 100 * MAX_WRONG_FRACTION, "PASS", "FAIL")
        sweep_table.to_csv(out_path("tables", f"{tag}_{key}_exposure_sweep.csv"), index=False)

        # this case's plots
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        ax.plot(TIMES_H, reached, "o-", color="#2563c9", linewidth=2, label="Galaxies Measured Correctly in at Least Half of the Observations")
        ax.plot([s["total_h"] for s in sweep], [s["wrong"] for s in sweep], "s--", color="#d9342b", linewidth=1.5, label="Wrong Velocities per Observation")
        ax.axhline(cluster.n, color="#999999", linewidth=0.8, linestyle=":")
        ax.axvline(T_TOTAL_H, color="#999999", linewidth=0.8)
        ax.text(T_TOTAL_H * 1.08, cluster.n * 0.55, f"{T_TOTAL_H:.0f} h", color=soft, fontsize=9)
        ax.set_xscale("log"); ax.set_ylim(0, cluster.n + 3)
        ax.set_xlabel("Total Exposure Time [h], Shared Equally Between the Filters (Log Scale)", color=ink)
        ax.set_ylabel(f"Galaxies (of {cluster.n})", color=ink)
        ax.set_title(f"{cluster.name}: Galaxies Measured as Exposure Grows\n{What}, Set Not Re-Optimized", fontsize=10.5, color=ink, loc="left")
        ax.grid(color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="center right")
        fig.savefig(out_path("plots/sweeps", f"{tag}_{key}_sweep.png"), dpi=150)

        fig2, ax2 = plt.subplots(figsize=(9, 4.8), layout="constrained")
        edge = max(3 * tol, 1.0)
        ax2.hist(np.clip(dv[given], -edge, edge), bins=np.linspace(-edge, edge, 61), color="#2563c9", edgecolor="white", linewidth=0.4)
        for x in (-tol, tol):
            ax2.axvline(x, color="#d9342b", linewidth=1.2)
        ax2.text(tol, ax2.get_ylim()[1] * 0.93, f"  \u00b1\u03c3$_v$/3 = {tol:.0f} km/s", color="#d9342b", fontsize=9, va="top")
        ax2.set_xlabel("Measured Velocity \u2212 True Velocity [km/s] (Errors Beyond the Axis Are Counted in the End Bins)", color=ink)
        ax2.set_ylabel("Reported Velocities", color=ink)
        ax2.set_title(f"{cluster.name}: Error of Every Reported Velocity at {T_TOTAL_H:.0f} h\n{What}; "
                      f"{cluster.n} Members \u00d7 {N_DRAWS_FINAL} Noise Draws", fontsize=10.5, color=ink, loc="left")
        ax2.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
        fig2.savefig(out_path("plots/velocity_errors", f"{tag}_{key}_velocity_errors.png"), dpi=150)
        # the filter shapes with every member's spectrum within them, as plot_filters.py draws the chosen set
        fig3, ax3 = plt.subplots(figsize=(11, 4.6), layout="constrained")
        draw_layout(ax3, edges, bands_c, cluster,
                    f"{cluster.name}, {case['name']}, Trained on {training_title(tag)}: {t['correct']:.1f} of {cluster.n} Measured Correctly\n"
                    f"{len(widths)} Narrow Filters of {', '.join(f'{w_:.2f}' for w_ in widths)} nm"
                    + (f" + {len(bands_c)} Break Filters of {bands_c[0][1] - bands_c[0][0]:.1f} nm" if bands_c else "") + f" ({t['hours_each']:.1f} h Each)")
        ax3.set_xlabel("Observed Wavelength [nm]")
        ax3.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
        fig3.savefig(out_path(set_dir, "chosen_set.png"), dpi=150)

        # detected against actual redshift
        fig4, ax4 = plt.subplots(figsize=(6.6, 6.2), layout="constrained")
        lim = (zbar - 3.3 * sigma_z, zbar + 3.3 * sigma_z)
        ax4.plot(lim, lim, color="#999999", linewidth=1.0, label="Detected = Actual")
        band = tol * (1 + zbar) / C_KMS
        ax4.fill_between(lim, [lim[0] - band, lim[1] - band], [lim[0] + band, lim[1] + band], color="#e6e6e6", linewidth=0, label=f"Within \u03c3$_v$/3 = {tol:.0f} km/s")
        often = per[per["given_velocity_pct"] >= 100 * HALF]
        rare = per[(per["given_velocity_pct"] > 0) & (per["given_velocity_pct"] < 100 * HALF)]
        ax4.errorbar(rare["z_actual"], rare["z_detected"], yerr=rare["z_detected_scatter"], fmt="o", mfc="white", color="#e6b400", markersize=6, linewidth=1,
                     label="Given a Velocity in Fewer Than Half of the Observations")
        ax4.errorbar(often["z_actual"], often["z_detected"], yerr=often["z_detected_scatter"], fmt="o", color="#2563c9", markersize=7, linewidth=1.2,
                     label="Given a Velocity in at Least Half of the Observations")
        ax4.set_xlim(lim); ax4.set_ylim(lim)
        ax4.set_xlabel("Actual Redshift (From the Galaxy's Spectrum)", color=ink); ax4.set_ylabel("Detected Redshift (Median; Bar = Scatter Between Observations)", color=ink)
        ax4.set_title(f"{cluster.name}: Detected Against Actual Redshift at {T_TOTAL_H:.0f} h\n{What}", fontsize=10.5, color=ink, loc="left")
        ax4.grid(color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax4.spines[side].set_visible(False)
        ax4.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
        fig4.savefig(out_path("plots/redshifts", f"{tag}_{key}_redshifts.png"), dpi=150)
        if key != "with_break":                                               # on screen: the chosen (with break) case and the with-against-without figures
            figures_to_close.extend([fig, fig2, fig3, fig4])

        # values.txt: the layouts tested and this case's numbers, taken from what was printed above
        def block(start, stop, begin=0):
            i = next(k for k in range(begin, len(LOG)) if LOG[k].lstrip().startswith(start))
            j = next((k for k in range(i + 1, len(LOG)) if LOG[k].lstrip().startswith(stop)), len(LOG))
            return LOG[i:j]
        with open(out_path(set_dir, "values.txt"), "w") as f:
            f.write("\n".join([f"{cluster.name}, {case['name'].lower()}, trained on {train_label}", ""] + block("2. Test", "(cost =") + [""]
                              + block("6. Final result", "Every galaxy given a velocity", log_start) + block("5. Requirements", "6. Final result", log_start)) + "\n")
        return dict(layout=case["layout"], n_filters=n_all, n_narrow=len(widths), n_break=len(bands_c), hours_each=t["hours_each"],
                    narrow_edges_nm=[float(x) for x in edges], break_bands_nm=[[float(a), float(b)] for a, b in bands_c], ambiguity_dchi2=float(threshold),
                    correct=t["correct"], wrong=t["wrong"], wrong_fraction=t["wrong_fraction"], rms_kms=t["rms_kms"], non_members_given_velocity_pct=t["false_pct"],
                    given_per_observation=float(given.sum(1).mean()), requirements_failed=failed, sweep=sweep, galaxies_reached=dict(zip(map(str, TIMES_H), reached)),
                    most_reached=int(most), accuracy=acc, recovered_cluster=recovered, recovered_same_galaxies_true=same_true,
                    median_snr_narrow=float(np.median(snr[:, :len(widths)])), _galaxies=unsorted)

    done = {case["key"]: assess(case) for case in cases}
    w, o = done["with_break"], done["without_break"]

    # 7. with against without the break filters: what changed
    def change(a, b, digits=1):
        d_ = round(b - a, digits)
        return "no change" if d_ == 0 else f"{d_:+.{digits}f}"

    # The exposure-sweep row at one total time.
    def at(d_, hours):
        return next(s for s in d_["sweep"] if s["total_h"] == hours)

    same_set = len(o["narrow_edges_nm"]) == len(w["narrow_edges_nm"]) and bool(np.allclose(o["narrow_edges_nm"], w["narrow_edges_nm"]))
    diff = [("layout", o["layout"], w["layout"], ""),
            ("filters", f"{o['n_narrow']} narrow", f"{w['n_narrow']} narrow + {w['n_break']} break", f"{w['n_filters'] - o['n_filters']:+d}"),
            ("hours per filter", f"{o['hours_each']:.1f}", f"{w['hours_each']:.1f}", change(o["hours_each"], w["hours_each"])),
            ("narrow filters from-to [nm]", f"{o['narrow_edges_nm'][0]:.2f}-{o['narrow_edges_nm'][-1]:.2f}", f"{w['narrow_edges_nm'][0]:.2f}-{w['narrow_edges_nm'][-1]:.2f}",
             "same set" if same_set else "different set"),
            ("median S/N per narrow filter", f"{o['median_snr_narrow']:.2f}", f"{w['median_snr_narrow']:.2f}", change(o["median_snr_narrow"], w["median_snr_narrow"], 2)),
            ("given a velocity per observation", f"{o['given_per_observation']:.1f}", f"{w['given_per_observation']:.1f}", change(o["given_per_observation"], w["given_per_observation"])),
            (f"measured correctly per observation (of {cluster.n})", f"{o['correct']:.1f}", f"{w['correct']:.1f}", change(o["correct"], w["correct"])),
            ("wrong, % of those given a velocity (limit 10)", f"{100 * o['wrong_fraction']:.1f}", f"{100 * w['wrong_fraction']:.1f}", change(100 * o["wrong_fraction"], 100 * w["wrong_fraction"])),
            ("non-members given a velocity, %", f"{o['non_members_given_velocity_pct']:.2f}", f"{w['non_members_given_velocity_pct']:.2f}",
             change(o["non_members_given_velocity_pct"], w["non_members_given_velocity_pct"], 2)),
            ("rms error of the correct ones [km/s]", f"{o['rms_kms']:.0f}", f"{w['rms_kms']:.0f}", change(o["rms_kms"], w["rms_kms"], 0)),
            (f"reported velocities within {tol:.0f} km/s, %", f"{o['accuracy']['within_tol_pct']:.1f}", f"{w['accuracy']['within_tol_pct']:.1f}",
             change(o["accuracy"]["within_tol_pct"], w["accuracy"]["within_tol_pct"])),
            ("68% of reported velocities within [km/s]", f"{o['accuracy']['p68']:.0f}", f"{w['accuracy']['p68']:.0f}", change(o["accuracy"]["p68"], w["accuracy"]["p68"], 0)),
            ("95% of reported velocities within [km/s]", f"{o['accuracy']['p95']:.0f}", f"{w['accuracy']['p95']:.0f}", change(o["accuracy"]["p95"], w["accuracy"]["p95"], 0))]
    for hours in (12, 24):
        if hours in TIMES_H:
            diff.append((f"wrong at {hours} h in total, %", f"{at(o, hours)['wrong_pct']:.1f}", f"{at(w, hours)['wrong_pct']:.1f}", change(at(o, hours)["wrong_pct"], at(w, hours)["wrong_pct"])))
    for hours in (48, 192, 960, 10000):
        if hours in TIMES_H:
            a_, b_ = o["galaxies_reached"][str(hours)], w["galaxies_reached"][str(hours)]
            diff.append((f"galaxies measured in half of observations, {hours:,} h", f"{a_}", f"{b_}", change(a_, b_, 0)))
    diff.append((f"most galaxies ever reached (of {cluster.n})", f"{o['most_reached']}", f"{w['most_reached']}", change(o["most_reached"], w["most_reached"], 0)))
    diff.append(("requirements with a limit", "all pass" if not o["requirements_failed"] else "FAIL: " + ", ".join(x.split(" ")[0] for x in o["requirements_failed"]),
                 "all pass" if not w["requirements_failed"] else "FAIL: " + ", ".join(x.split(" ")[0] for x in w["requirements_failed"]), ""))
    say(f"\n{'=' * 110}\n7. WITH AGAINST WITHOUT THE BREAK FILTERS (trained on {train_label.split(' (')[0]}; {T_TOTAL_H:.0f} h in total in both)\n{'=' * 110}")
    say(f"   {'quantity':56s} {'without break':>24s} {'with break':>38s}   change")
    for name, a_, b_, c_ in diff:
        say(f"   {name:56s} {a_:>24s} {b_:>38s}   {c_}")
    go, gw = o.pop("_galaxies"), w.pop("_galaxies")
    both = pd.DataFrame({"galaxy": go["galaxy"], "z_actual": go["z_actual"], "brightness_vs_median": go["brightness_vs_median"],
                         "correct_pct_without_break": go["correct_pct"], "correct_pct_with_break": gw["correct_pct"],
                         "change_in_correct_pct": gw["correct_pct"] - go["correct_pct"],
                         "wrong_pct_without_break": go["wrong_pct"], "wrong_pct_with_break": gw["wrong_pct"],
                         "change_in_wrong_pct": gw["wrong_pct"] - go["wrong_pct"]})
    in_o, in_w = both["correct_pct_without_break"] >= 100 * HALF, both["correct_pct_with_break"] >= 100 * HALF
    both["measured_in_half_of_observations"] = np.where(in_o & in_w, "both", np.where(in_w, "only with break", np.where(in_o, "only without break", "neither")))
    both = both.sort_values("change_in_correct_pct").reset_index(drop=True)
    gained = both[both["measured_in_half_of_observations"] == "only with break"]
    lost = both[both["measured_in_half_of_observations"] == "only without break"]
    say(f"\n   Galaxy by galaxy (measured correctly in at least half of the observations at {T_TOTAL_H:.0f} h):")
    say(f"     with both sets: {int((both['measured_in_half_of_observations'] == 'both').sum())};  only with the break filters: {len(gained)}"
        + (f" ({', '.join(gained['galaxy'])})" if len(gained) else "") + f";  only without them: {len(lost)}" + (f" ({', '.join(lost['galaxy'])})" if len(lost) else ""))
    moved = both[both["change_in_correct_pct"].abs() >= 10]
    if len(moved):
        say("     galaxies whose share of correct observations changes by 10 points or more:")
        say(f"     {'galaxy':>10s} {'brightness / median':>20s} {'correct without':>16s} {'correct with':>13s} {'change':>8s}")
        for _, g in moved.iterrows():
            say(f"     {g['galaxy']:>10s} {g['brightness_vs_median']:20.1f} {g['correct_pct_without_break']:15.0f}% {g['correct_pct_with_break']:12.0f}% {g['change_in_correct_pct']:+8.0f}")
    say("\n   In words:")
    say(f"     The {T_TOTAL_H:.0f} h are shared between {w['n_filters']} filters instead of {o['n_filters']}: {w['hours_each']:.1f} h per filter instead of {o['hours_each']:.1f} h.")
    say(f"     Members measured correctly per observation: {o['correct']:.1f} without the break filters, {w['correct']:.1f} with them.")
    say(f"     Wrong velocities: {100 * o['wrong_fraction']:.1f}% of those reported without, {100 * w['wrong_fraction']:.1f}% with (limit {100 * MAX_WRONG_FRACTION:.0f}%).")
    say(f"     Non-members given a velocity: {o['non_members_given_velocity_pct']:.2f}% without, {w['non_members_given_velocity_pct']:.2f}% with.")
    say(f"     Error of the correct velocities: rms {o['rms_kms']:.0f} km/s without, {w['rms_kms']:.0f} km/s with.")
    pd.DataFrame(diff, columns=["quantity", "without_break", "with_break", "change"]).to_csv(out_path("tables", f"{tag}_with_vs_without_break.csv"), index=False)
    both.to_csv(out_path("galaxies", f"{tag}_with_vs_without_break_galaxies.csv"), index=False)
    i7 = next(k for k, l in enumerate(LOG) if "7. WITH AGAINST WITHOUT" in l)
    with open(out_path("tables", f"{tag}_with_vs_without_break.txt"), "w") as f:
        f.write("\n".join(LOG[i7:]) + "\n")

    # the two filter sets one above the other on the same wavelength axis
    figc, axes_c = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True, layout="constrained")
    x_lo = min([o["narrow_edges_nm"][0], w["narrow_edges_nm"][0], LINE_REST_NM[LINE] * (1 + zbar - 4 * sigma_z)] + [b_[0] for b_ in bands]) - 4
    x_hi = max([o["narrow_edges_nm"][-1], w["narrow_edges_nm"][-1], LINE_REST_NM[LINE] * (1 + zbar + 4 * sigma_z)] + [b_[1] for b_ in bands]) + 4
    for ax_, d_, bands_d, name in ((axes_c[0], o, [], "Without the Break Filters"), (axes_c[1], w, bands, "With the Two Break Filters")):
        e_ = np.array(d_["narrow_edges_nm"]); w_ = np.diff(e_)
        draw_layout(ax_, e_, bands_d, cluster,
                    f"{name}: {len(w_)} Narrow Filters of {', '.join(f'{x:.2f}' for x in w_)} nm (Span {e_[-1] - e_[0]:.2f} nm), {d_['hours_each']:.1f} h Each\n"
                    f"{d_['correct']:.1f} of {cluster.n} Measured Correctly, {100 * d_['wrong_fraction']:.1f}% Wrong, RMS {d_['rms_kms']:.0f} km/s, "
                    f"{d_['non_members_given_velocity_pct']:.2f}% of Non-Members Given a Velocity", x_range=(x_lo, x_hi))
    axes_c[1].set_xlabel("Observed Wavelength [nm]")
    axes_c[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    figc.suptitle(f"{cluster.name}, Trained on {training_title(tag)}: Filter Set Without and With the Break Filters ({T_TOTAL_H:.0f} h)", fontsize=12)
    figc.savefig(out_path("plots/with_vs_without_break", f"{tag}_filter_sets.png"), dpi=150)

    # the two exposure sweeps on the same axes
    figs, axs = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
    for d_, colour, name in ((o, "#d9342b", f"Without Break Filters ({o['n_narrow']} Narrow)"), (w, "#2563c9", f"With Break Filters ({w['n_narrow']} Narrow + {w['n_break']} Break)")):
        axs.plot(TIMES_H, [d_["galaxies_reached"][str(hours)] for hours in TIMES_H], "o-", color=colour, linewidth=2, label=f"{name}: Galaxies Measured Correctly in at Least Half of the Observations")
        axs.plot(TIMES_H, [s["wrong"] for s in d_["sweep"]], "s--", color=colour, linewidth=1.3, markersize=4, label=f"{name}: Wrong Velocities per Observation")
    axs.axhline(cluster.n, color="#999999", linewidth=0.8, linestyle=":")
    axs.axvline(T_TOTAL_H, color="#999999", linewidth=0.8)
    axs.text(T_TOTAL_H * 1.08, cluster.n * 0.55, f"{T_TOTAL_H:.0f} h", color=soft, fontsize=9)
    axs.set_xscale("log"); axs.set_ylim(0, cluster.n + 3)
    axs.set_xlabel("Total Exposure Time [h], Shared Equally Between the Filters (Log Scale)", color=ink)
    axs.set_ylabel(f"Galaxies (of {cluster.n})", color=ink)
    axs.set_title(f"{cluster.name}, Trained on {training_title(tag)}:\nGalaxies Measured as Exposure Grows, Without and With the Break Filters",
                  fontsize=10.5, color=ink, loc="left")
    axs.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        axs.spines[side].set_visible(False)
    axs.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    figs.savefig(out_path("plots/with_vs_without_break", f"{tag}_sweeps.png"), dpi=150)

    # save what is common to both cases
    failed = w["requirements_failed"]
    set_dir = f"filter_set/{tag}"
    pd.DataFrame([dict(layout=l, chosen=(l == label), filters=t["n_filters"], hours_each=t["hours_each"], correct=t["correct"], wrong_pct=100 * t["wrong_fraction"],
                       rms_kms=t["rms_kms"], cost=t["cost"], non_members_given_velocity_pct=t["false_pct"], narrow_from_nm=t["edges_nm"][0], narrow_to_nm=t["edges_nm"][-1],
                       wrong_limit_3_4="PASS" if t["wrong_fraction"] <= MAX_WRONG_FRACTION else "FAIL",
                       requirements_failed=", ".join([k for k, ok in t["checks"].items() if not ok] + ([] if t["wrong_fraction"] <= MAX_WRONG_FRACTION else ["3.4"])) or "none",
                       result="PASS" if all(t["checks"].values()) and t["wrong_fraction"] <= MAX_WRONG_FRACTION else "FAIL")
                  for l, t, _ in rows]).to_csv(out_path(set_dir, "layouts_tested.csv"), index=False)
    with open(out_path("full_output", f"{tag}_run.json"), "w") as f:
        json.dump(dict(cluster=cluster.name, target=target_cluster["name"], members_file=target_cluster["members_file"], source=target_cluster["source"],
                       zbar=zbar, sigma_v=sigma_v, tol_kms=tol, median_brightness_vs_bullet=float(np.median(target) / BULLET_MEDIAN), emitter_fraction=fraction,
                       training_spectra=int(full.n), own_galaxies_left_out=int(left_out), non_member_z_range=[float(z_range[0]), float(z_range[1])],
                       t_total_h=T_TOTAL_H, training=tag, training_label=train_label, line=LINE, chosen=label,
                       n_members=cluster.n, all_members=dict(z=zbar, sigma_v=sigma_v),
                       tested=[dict(set=l, n_filters=t["n_filters"], hours_each=t["hours_each"], correct=t["correct"], wrong=t["wrong"], wrong_fraction=t["wrong_fraction"],
                                    rms_kms=t["rms_kms"], cost=t["cost"], non_members_given_velocity_pct=t["false_pct"], threshold=t["threshold"],
                                    narrow_edges_nm=[float(x) for x in t["edges_nm"]], checks={k: bool(v) for k, v in t["checks"].items()}) for l, t, _ in rows],
                       **{k: v for k, v in w.items() if k not in ("layout",)},              # the chosen set, with the break filters (as before)
                       with_break=w, without_break=o, with_vs_without_break=[dict(quantity=a, without_break=b, with_break=c_, change=d_) for a, b, c_, d_ in diff]), f, indent=1)

    say(f"\nSaved under {BASE}:")
    say(f"  filter_set/{tag}/                layouts_tested.csv, and with_break/ and without_break/ each with chosen_set.png, filters.csv, values.txt, requirements.csv")
    say(f"  plots/                            redshifts/, sweeps/, velocity_errors/: {tag}_with_break_... and {tag}_without_break_...")
    say(f"  plots/with_vs_without_break/      {tag}_filter_sets.png, {tag}_sweeps.png")
    say(f"  galaxies/                         {tag}_with_break_galaxies.csv, {tag}_without_break_galaxies.csv, {tag}_with_vs_without_break_galaxies.csv, and _one_observation.csv for each")
    say(f"  tables/                           {tag}_with_vs_without_break.csv and .txt, {tag}_with_break_exposure_sweep.csv, {tag}_without_break_exposure_sweep.csv")
    say(f"  full_output/                      {tag}_summary.txt, {tag}_run.json")
    say("  README.txt                        what is in each folder, and the headline numbers")
    with open(out_path("full_output", f"{tag}_summary.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    write_readme()
    for fig_ in figures_to_close:
        plt.close(fig_)
    if show:
        plt.show()
    return not failed


def run_all(name="Bullet", members_file=None):
    """The whole run for each training set, at the same time (one process each), then one table comparing them."""
    target_cluster = load_target(name, members_file)                          # stops here, with the reason, if the cluster cannot be found
    set_output(target_cluster["slug"])
    where = os.path.relpath(BASE, config.REPO)
    print(f"{target_cluster['members'].name}: {target_cluster['members'].n} member galaxies, {target_cluster['source']}")
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    t0 = time.time()
    print(f"{len(TRAININGS)} training sets, one process each; each run prints nothing here and saves its full output in {where}/full_output/", flush=True)

    # Run one training set in its own process.
    def one(item):
        path, tag, label = item
        if path and not os.path.exists(os.path.join(config.REPO, path)):
            print(f"  {tag}: {path} not found, skipped", flush=True)
            return None
        code = subprocess.run([sys.executable, "-m", "Phase3_testing.cluster_full_assessment", str(name), "--no-show"] + (["--train", path] if path else [])
                              + (["--members", members_file] if members_file else []),
                              cwd=config.REPO, env=env, capture_output=True, text=True)
        print(f"  [{time.time() - t0:4.0f} s] {tag}: {'done' if code.returncode in (0, 1) and os.path.exists(run_json(tag)) else 'FAILED'}", flush=True)
        if not os.path.exists(run_json(tag)):
            print(code.stdout[-1500:] + code.stderr[-1500:])
            return None
        return tag

    with ThreadPoolExecutor(len(TRAININGS)) as pool:
        list(pool.map(one, TRAININGS))
    print(f"all done in {time.time() - t0:.0f} s")
    compare_trainings(name, members_file)
    from Phase3_testing import training_bins                                  # the three training sets in bins of line flux, side by side
    training_bins.compare(name, members_file)


def compare_trainings(name="Bullet", members_file=None):
    """One table and one figure of the saved run of each training set."""
    target_cluster = load_target(name, members_file)
    set_output(target_cluster["slug"])
    cluster = target_cluster["members"]
    tags = [tag for _, tag, _ in TRAININGS if os.path.exists(run_json(tag))]
    if not tags:
        sys.exit(f"no saved runs: run  python3 -m Phase3_testing.cluster_full_assessment {name} all  first")
    runs = {}
    for tag in tags:
        with open(run_json(tag)) as f:
            runs[tag] = json.load(f)
    # Requirement result of one case as text: all pass, or the numbers of those that failed.
    def req_of(c):
        return "all pass" if not c["requirements_failed"] else "FAILED: " + ", ".join(x.split(" ")[0] for x in c["requirements_failed"])

    rows = []
    for tag, d in runs.items():
        for key, name in CASES:
            c = d[key]
            rows.append({"training set": tag.replace("_", " "), "case": key.replace("_", " "), "layout": c["layout"],
                         "narrow range nm": f"{c['narrow_edges_nm'][0]:.2f}-{c['narrow_edges_nm'][-1]:.2f}", "h per filter": round(c["hours_each"], 1),
                         "correct": round(c["correct"], 1), "wrong %": round(100 * c["wrong_fraction"], 1), "rms km/s": round(c["rms_kms"]),
                         "non-members %": round(c["non_members_given_velocity_pct"], 2), "68% within km/s": round(c["accuracy"]["p68"]),
                         "galaxies at 48 h": c["galaxies_reached"].get("48"), "at 960 h": c["galaxies_reached"].get("960"),
                         "at 10,000 h": c["galaxies_reached"].get("10000"), "most": c["most_reached"], "requirements": req_of(c)})
    table = pd.DataFrame(rows)
    text = [f"{cluster.name} with each training set, without and with the two break filters",
            f"(test galaxies: the same {cluster.n} members; non-members: the same SDSS field galaxies; {runs[tags[0]]['t_total_h']:.0f} h in total in every case)", ""]
    for key, name in CASES:
        part = table[table["case"] == key.replace("_", " ")]
        text.append(f"{name}:")
        text.append(part[["training set", "layout", "narrow range nm", "h per filter", "correct", "wrong %", "rms km/s", "non-members %", "68% within km/s"]].to_string(index=False))
        text.append(part[["training set", "galaxies at 48 h", "at 960 h", "at 10,000 h", "most", "requirements"]].to_string(index=False))
        text.append("")
    text.append("Change from adding the break filters (with minus without):")
    change = []
    for tag, d in runs.items():
        o, w = d["without_break"], d["with_break"]
        change.append({"training set": tag.replace("_", " "), "correct": round(w["correct"] - o["correct"], 1),
                       "wrong % points": round(100 * (w["wrong_fraction"] - o["wrong_fraction"]), 1), "rms km/s": round(w["rms_kms"] - o["rms_kms"]),
                       "non-members % points": round(w["non_members_given_velocity_pct"] - o["non_members_given_velocity_pct"], 2),
                       "galaxies at 48 h": w["galaxies_reached"]["48"] - o["galaxies_reached"]["48"], "at 960 h": w["galaxies_reached"]["960"] - o["galaxies_reached"]["960"],
                       "at 10,000 h": w["galaxies_reached"]["10000"] - o["galaxies_reached"]["10000"]})
    text.append(pd.DataFrame(change).to_string(index=False))
    text += ["", f"correct = members measured correctly per observation (of {cluster.n}); wrong % = share of the reported velocities that are wrong (limit 10);",
             "non-members % = share of non-member galaxies given a velocity; galaxies at ... h = measured correctly in at least half of the observations."]
    print("\n" + "\n".join(text))
    table.to_csv(out_path("tables", "training_comparison.csv"), index=False)
    with open(out_path("tables", "training_comparison.txt"), "w") as f:
        f.write("\n".join(text) + "\n")

    # every set drawn like each run's own filter figure: one row per training set, without break on the left, with break on the right
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(runs), 2, figsize=(17, 3.5 * len(runs) + 1.0), sharex=True, sharey=True, layout="constrained", squeeze=False)
    every = [d[key] for d in runs.values() for key, _ in CASES]
    lo = min(min([c["narrow_edges_nm"][0]] + [b_[0] for b_ in c["break_bands_nm"]]) for c in every) - 4
    hi = max(max([c["narrow_edges_nm"][-1]] + [b_[1] for b_ in c["break_bands_nm"]]) for c in every) + 4
    for row_axes, (tag, d) in zip(axes, runs.items()):
        for ax, (key, name) in zip(row_axes, CASES):
            c = d[key]
            e = np.array(c["narrow_edges_nm"]); w_ = np.diff(e)
            draw_layout(ax, e, [tuple(b_) for b_ in c["break_bands_nm"]], cluster,
                        f"Trained on {training_title(tag)}, {name}\n"
                        f"{len(w_)} Narrow Filters of {', '.join(f'{x:.2f}' for x in w_)} nm (Span {e[-1] - e[0]:.2f} nm), {c['hours_each']:.1f} h Each\n"
                        f"{c['correct']:.1f} of {d['n_members']} Measured Correctly, {100 * c['wrong_fraction']:.1f}% Wrong, RMS {c['rms_kms']:.0f} km/s, "
                        f"{c['non_members_given_velocity_pct']:.2f}% of Non-Members Given a Velocity", x_range=(lo, hi), title_size=9)
            if ax is not row_axes[0]:
                ax.set_ylabel("")
    for ax in axes[-1]:
        ax.set_xlabel("Observed Wavelength [nm]")
    handles, names = axes[0][1].get_legend_handles_labels()
    names = [n_.split(" (")[0] if "Filters (" in n_ else n_ for n_ in names]          # the filter counts differ between panels: they are in each title
    fig.legend(handles, names, loc="outside lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle(f"{cluster.name}: The Filter Set for Each Training Set, Without and With the Break Filters ({runs[tags[0]]['t_total_h']:.0f} h)", fontsize=13)
    tidy_old_layout()
    fig.savefig(out_path("plots", "training_comparison.png"), dpi=150)
    write_readme()

    print(f"\nWHERE THE OUTPUTS ARE: {BASE}")
    print("  README.txt                     start here: what is in each folder, and the headline numbers")
    for folder in FOLDERS:
        here = os.path.join(BASE, folder)
        names = sorted(n for n in os.listdir(here) if not os.path.isdir(os.path.join(here, n))) if os.path.isdir(here) else []
        subs = sorted(n for n in os.listdir(here) if os.path.isdir(os.path.join(here, n))) if os.path.isdir(here) else []
        if folder == "filter_set":
            print(f"  {folder + '/':30s} " + ", ".join(f"{x}/" for x in subs) + "   each with layouts_tested.csv, with_break/ and without_break/")
        else:
            print(f"  {folder + '/':30s} " + ", ".join(names))
    print(f"  To open the folder:   open {os.path.relpath(BASE, config.REPO)}")
    if "--no-show" not in sys.argv:
        plt.show()


def list_targets():
    """Every cluster that can be assessed now, with the values that change from cluster to cluster. Saves outputs/cluster_full_assessment_targets.csv."""
    from sim_package import clusters
    rows, missing = [], []

    # One row of the list: the values that change from cluster to cluster, worked out from the cluster's members.
    def row(name, members, source, published_z=None, published_sigma_v=None, note=""):
        z, sv = members.zbar, members.sigma_v
        line = LINE_REST_NM[LINE] * (1 + z)
        b = [(lo * (1 + z), hi * (1 + z)) for lo, hi in xf.BREAK_BANDS_REST_NM]
        covered = np.isfinite(feature_ew(members, "Halpha"))
        return {"cluster": name, "spectra": source, "members": members.n, "z (members)": round(z, 4), "sigma_v km/s (members)": round(sv),
                "accuracy limit sigma_v/3 km/s": round(VERR_FRAC * sv), f"{LINE} observed nm": round(line, 2),
                "min span of narrow set nm (4 sigma)": round(4 * LINE_REST_NM[LINE] * members.sigma_z, 2),
                "break filter 1 nm": f"{b[0][0]:.1f}-{b[0][1]:.1f}", "break filter 2 nm": f"{b[1][0]:.1f}-{b[1][1]:.1f}",
                "throughput at line %": round(100 * float(throughput_at(np.array([line]))[0])),
                "emission-line share": round(float(is_emitter(members)[covered].mean()), 2) if covered.any() else "set by hand",
                "brightness vs Bullet": round(float(np.median(brightness(members)) / BULLET_MEDIAN), 1),
                "published z": published_z, "published sigma_v km/s": published_sigma_v, "note": note}

    for n in clusters.names():
        info = clusters.get(n)
        if not os.path.exists(os.path.join(info.dataset_dir, "objects.parquet")):
            missing.append(n)
            continue
        members, _ = clusters.load_members(n)
        rows.append(row(n, members, "MUSE", info.z, round(info.sigma_v), "" if info.halpha_in_muse else "spectra do not reach Halpha: set emitter_fraction in data/clusters.csv"))
    seen = set()
    for rel in MEMBER_FILES:
        path = os.path.join(config.REPO, rel)
        if not os.path.exists(path):
            continue
        data = np.load(path)
        if "cluster" not in data:
            continue
        names, pool = pool_names(data), load_sdss(path)
        for n in pd.unique(names):
            idx = np.flatnonzero(names == n)
            if len(idx) < MIN_MEMBERS:
                continue
            note = "" if n not in seen else f"also in an earlier file: add  --members {rel}  to use these spectra"
            seen.add(n)
            rows.append(row(n, select(pool, idx), f"{survey_of(path)} ({rel})", round(float(np.median(data["cluster_z"][idx])), 4) if "cluster_z" in data else None, None, note))
    t = pd.DataFrame(rows)
    t = t.sort_values(["spectra", "z (members)"], key=lambda col: col.map(lambda v: (0 if v == "MUSE" else 1, v)) if col.name == "spectra" else col, kind="stable").reset_index(drop=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t.to_csv(os.path.join(OUT_DIR, "cluster_full_assessment_targets.csv"), index=False)
    added = update_cluster_table(t)
    print(f"Clusters that can be assessed now ({len(t)}): python3 -m Phase3_testing.cluster_full_assessment <cluster> all\n")
    show = t.drop(columns=["note", "published sigma_v km/s"]).rename(columns={"z (members)": "z", "sigma_v km/s (members)": "sigma_v", "accuracy limit sigma_v/3 km/s": "sigma_v/3",
                  f"{LINE} observed nm": "line nm", "min span of narrow set nm (4 sigma)": "min span nm", "break filter 1 nm": "break 1 nm", "break filter 2 nm": "break 2 nm",
                  "throughput at line %": "thru %", "emission-line share": "emitters", "brightness vs Bullet": "x Bullet"})
    print(show.to_string(index=False))
    for _, r in t[t["note"] != ""].iterrows():
        print(f"  note, {r['cluster']} ({r['spectra']}): {r['note']}")
    if missing:
        print(f"\nIn data/clusters.csv but not downloaded ({len(missing)}): {', '.join(missing)}.  To get one:  python3 data_scripts/export_muse_cluster.py <name>")
    print(f"\nWHAT CHANGES FROM CLUSTER TO CLUSTER (everything else is the same for every cluster)")
    print(f"  {'what':52s} {'where its value comes from':92s} where to change it")
    for what, source, where in WHAT_CHANGES:
        print(f"  {what:52s} {source:92s} {where}")
    print(f"\nSAME FOR EVERY CLUSTER: {SAME_FOR_EVERY_CLUSTER}")
    pd.DataFrame(WHAT_CHANGES, columns=["what", "where its value comes from", "where to change it"]).to_csv(os.path.join(OUT_DIR, "cluster_full_assessment_what_changes.csv"), index=False)
    print(f"\nsaved outputs/cluster_full_assessment_targets.csv and outputs/cluster_full_assessment_what_changes.csv")
    print(f"usable_clusters.csv: {added} cluster(s) added; rows already there were left as they are")


def by_redshift(t, show=False):
    """From the summary table: one row per cluster in order of redshift, with the number of member galaxies measured correctly in
    one observation, without and with the break filters, for each training set. Saves
    outputs/cluster_full_assessment_by_redshift.csv and .txt, and one figure per training set (_by_redshift_<training set>.png)."""
    import matplotlib.pyplot as plt
    hours = T_TOTAL_H
    clusters_ = t.drop_duplicates("cluster").sort_values(["z", "cluster"], kind="stable")
    rows = []
    for _, c in clusters_.iterrows():
        row = {"cluster": c["cluster"], "z": c["z"], "members": int(c["members"]), "sigma_v km/s": c["sigma_v"], "brightness vs Bullet": c["x Bullet"]}
        for training in pd.unique(t["training"]):
            for case, short in (("without break", "without"), ("with break", "with")):
                m = t[(t["cluster"] == c["cluster"]) & (t["training"] == training) & (t["case"] == case)]
                row[f"{training}, {short}"] = float(m["correct"].iloc[0]) if len(m) else float("nan")
        rows.append(row)
    wide = pd.DataFrame(rows)
    wide.to_csv(os.path.join(OUT_DIR, "cluster_full_assessment_by_redshift.csv"), index=False)
    first = pd.unique(t["training"])[0] if "sdss field" not in set(t["training"]) else "sdss field"
    text = [f"Member galaxies measured correctly in one {hours:.0f} h observation, cluster by cluster in order of redshift",
            f"(average over the simulated observations; training set: {first}; the other training sets are in the .csv)", "",
            f"{'cluster':22s} {'z':>6s} {'members':>8s} {'x Bullet':>9s} {'without break':>18s} {'with break':>18s} {'change':>7s}"]
    for _, r in wide.iterrows():
        a, b = r[f"{first}, without"], r[f"{first}, with"]
        text.append(f"{r['cluster']:22s} {r['z']:6.3f} {r['members']:8d} {r['brightness vs Bullet']:9.1f} {a:9.1f} ({100 * a / r['members']:3.0f}%)   {b:9.1f} ({100 * b / r['members']:3.0f}%)  {b - a:+6.1f}")
    print("\n" + "\n".join(text))
    with open(os.path.join(OUT_DIR, "cluster_full_assessment_by_redshift.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    ink, soft = "#191919", "#666666"
    for training in pd.unique(t["training"]):
        a, b, n = wide[f"{training}, without"].to_numpy(), wide[f"{training}, with"].to_numpy(), wide["members"].to_numpy()
        y = np.arange(len(wide))[::-1].astype(float)                           # lowest redshift at the top
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 0.42 * len(wide) + 2.4), sharey=True, layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
        h = 0.36
        for axis, top, va, vb, label in ((ax, n, a, b, lambda v, k: f"{v:.1f} of {k}"), (ax2, np.full(len(n), 100.0), 100 * a / n, 100 * b / n, lambda v, k: f"{v:.0f}%")):
            axis.barh(y, top, height=2 * h + 0.08, color="#eeeeee", edgecolor="none", label="All Member Galaxies With Spectra" if axis is ax else None)
            axis.barh(y + h / 2, va, height=h, color="#d9342b", edgecolor="white", linewidth=0.6, label="Measured Without the Break Filters")
            axis.barh(y - h / 2, vb, height=h, color="#2563c9", edgecolor="white", linewidth=0.6, label="Measured With the Two Break Filters")
            pad = 0.008 * float(np.max(top))
            for yy, v1, v2, k in zip(y, va, vb, n):
                axis.text(v1 + pad, yy + h / 2, label(v1, k), va="center", ha="left", fontsize=8, color=ink)
                axis.text(v2 + pad, yy - h / 2, label(v2, k), va="center", ha="left", fontsize=8, color=ink)
            axis.grid(axis="x", color="#e2e2e2", linewidth=0.8); axis.set_axisbelow(True)
            for side in ("top", "right", "left"):
                axis.spines[side].set_visible(False)
            axis.tick_params(axis="y", length=0)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}   z = {z:.3f}   {x:.1f}\u00d7" for c, z, x in zip(wide["cluster"], wide["z"], wide["brightness vs Bullet"])], fontsize=9, color=ink)
        ax.set_ylim(-0.8, len(wide) - 0.2)
        ax.set_xlim(0, 1.16 * float(n.max())); ax2.set_xlim(0, 116)
        ax.set_xlabel(f"Member Galaxies Measured Correctly in One {hours:.0f} h Observation", color=ink)
        ax2.set_xlabel("Share of the Cluster's Member Galaxies [%]", color=ink)
        ax.set_title("Number of Galaxies", fontsize=10.5, color=ink, loc="left"); ax2.set_title("Share of Members", fontsize=10.5, color=ink, loc="left")
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"Galaxies Measured in {hours:.0f} h, Cluster by Cluster in Order of Redshift ({LINE}; Trained on {training_title(training.replace(' ', '_'))})\n"
                     "Label: Cluster (Spectra), Redshift, Median Member Brightness Against the Bullet's", fontsize=11.5, color=ink)
        fig.savefig(os.path.join(OUT_DIR, f"cluster_full_assessment_by_redshift_{training.replace(' ', '_')}.png"), dpi=150)
        if not (show and training == first):
            plt.close(fig)
    if show:
        plt.show()
    return wide


def summary(show=False):
    """One table of every cluster assessed so far (every saved run): outputs/cluster_full_assessment_summary.csv and .txt,
    and the galaxies measured in one observation cluster by cluster in order of redshift (by_redshift)."""
    import glob
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT_DIR, "*_cluster_full_assessment", "full_output", "*_run.json"))):
        with open(path) as f:
            d = json.load(f)
        for key, _ in CASES:
            c = d[key]
            line = LINE_REST_NM[d.get("line", LINE)] * (1 + d["zbar"])
            rows.append({"cluster": d["cluster"], "members": d["n_members"], "z": round(d["zbar"], 4), "sigma_v": round(d["sigma_v"]), "limit km/s": round(d.get("tol_kms", VERR_FRAC * d["sigma_v"])),
                         "line nm": round(line, 1), "x Bullet": round(d.get("median_brightness_vs_bullet", float("nan")), 1), "training": d["training"].replace("_", " "),
                         "case": key.replace("_", " "), "filters": f"{c['n_narrow']}+{c['n_break']}", "narrow nm": f"{c['narrow_edges_nm'][0]:.1f}-{c['narrow_edges_nm'][-1]:.1f}",
                         "correct": round(c["correct"], 1), "correct %": round(100 * c["correct"] / d["n_members"]), "wrong %": round(100 * c["wrong_fraction"], 1),
                         "rms km/s": round(c["rms_kms"]), "non-members %": round(c["non_members_given_velocity_pct"], 2),
                         "requirements": "all pass" if not c["requirements_failed"] else "FAIL " + ", ".join(x.split(" ")[0] for x in c["requirements_failed"])})
    if not rows:
        sys.exit("no saved assessments yet: run  python3 -m Phase3_testing.cluster_full_assessment <cluster> all")
    t = pd.DataFrame(rows).sort_values(["z", "cluster", "training", "case"], kind="stable").reset_index(drop=True)
    text = [f"Every cluster assessed so far ({t['cluster'].nunique()} clusters, {len(t)} runs; {T_TOTAL_H:.0f} h in total each)", "", t.to_string(index=False), "",
            "correct = members measured correctly per observation; wrong % = share of reported velocities that are wrong (limit 10); limit km/s = sigma_v/3;",
            "x Bullet = median member brightness against the Bullet's; filters = narrow + break; non-members % = share of non-member galaxies given a velocity."]
    print("\n".join(text))
    t.to_csv(os.path.join(OUT_DIR, "cluster_full_assessment_summary.csv"), index=False)
    with open(os.path.join(OUT_DIR, "cluster_full_assessment_summary.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    by_redshift(t, show)
    print("\nsaved outputs/cluster_full_assessment_summary.csv and .txt, cluster_full_assessment_by_redshift.csv and .txt,")
    print("      and cluster_full_assessment_by_redshift_<training set>.png (one figure per training set).   open outputs")


# Read the command line and run the command asked for.
def cli(argv, default="Bullet"):
    options = {}
    for flag in ("--train", "--members"):
        if flag in argv:
            k = argv.index(flag)
            options[flag] = argv[k + 1]
            argv = argv[:k] + argv[k + 2:]
    words = [a for a in argv if not a.startswith("--")]
    commands = [a for a in words if a in ("all", "table", "list", "summary")]
    names = [a for a in words if a not in commands]
    name = " ".join(names) if names else default
    if "list" in commands:
        return list_targets()
    if "summary" in commands:
        return summary(show="--show" in argv)
    if "all" in commands:
        return run_all(name, options.get("--members"))
    if "table" in commands:                                                   # the comparison again from the saved runs, without re-running
        return compare_trainings(name, options.get("--members"))
    passed = main(name, train=options.get("--train"), show="--no-show" not in argv, members_file=options.get("--members"))
    from Phase3_testing import training_bins                                  # the training galaxies in bins of line flux, from the run just saved
    training_bins.run(name, options.get("--train"), options.get("--members"), show="--no-show" not in argv)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    cli(sys.argv[1:])
