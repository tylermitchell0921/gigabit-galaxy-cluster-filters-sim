"""training_bins.py - the training galaxies in bins of their Ca H+K line flux: how many are in each bin, and what share of each
bin the chosen filter set measures correctly. Made at the end of every full assessment; can also be run again on its own:
    python3 -m Phase3_testing.training_bins <cluster>                       the SDSS field training set
    python3 -m Phase3_testing.training_bins <cluster> --train data/desi_clusters_training.npz
    python3 -m Phase3_testing.training_bins <cluster> compare               one figure of every training set done so far
Needs the saved run of that cluster and training set (outputs/<cluster>_cluster_full_assessment/full_output/<training>_run.json).

What is binned: every galaxy of the training file (the cluster's own galaxies left out), placed at simulated redshifts that follow
the cluster's mean and spread, and observed for the same total time through the filter set that the run chose with that training
set, without and with the two break filters. Three samples:
  training galaxies, own brightness               each galaxy as bright as the survey measured it
  training galaxies, at the members' brightness   the same galaxies rescaled to the cluster members' brightness, as in training
  cluster members                                 the cluster's real galaxies (a check: this reproduces the run's own count)
Line flux = rest equivalent width x (1 + z) x continuum under the feature, in 1e-17 erg/s/cm^2 (run_pool_cluster.line_flux_1e17).
Bin edges are FLUX_BIN_EDGES in run_pool_cluster.py. A bin with fewer than MIN_IN_BIN galaxies is flagged.
Saves, under outputs/<cluster>_cluster_full_assessment/:
  tables/<training>_training_bins.csv              one row per sample, case and bin
  galaxies/<training>_training_bins_galaxies.csv   one row per galaxy: its line flux, bin, and share of observations correct
  plots/bins/<training>_training_bins.png
  tables/training_bins_comparison.csv, plots/training_bins_comparison.png     the training sets side by side (from "compare")"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sim_package import config
from sim_package import spectra as _spectra
from Phase3_testing import cluster_full_assessment as cfa
from Phase2_full_model import extra_filters_test as xf
from Phase2_full_model import run_pool_cluster as rp
from sim_package.filters import C_KMS
from sim_package.spectra import load_sdss, with_redshifts, build_templates, brightness, scaled_to, gaussian_redshifts, mix_population
from sim_package.pipeline import prepare, run_pass
from Phase2_full_model.run_bullet import T_TOTAL_H, NOISE_CASE, N_DRAWS_FINAL, FINAL_SEED, TRAIN_SEED

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
N_DRAWS_BINS = 60             # simulated observations of each training galaxy (the cluster members get N_DRAWS_FINAL, as in the run)
MIN_IN_BIN = 10               # a bin with fewer galaxies than this is flagged: its percentage rests on too few galaxies
# ===================== END OF USER INPUTS =====================

OWN, DIMMED, MEMBERS = "training galaxies, own brightness", "training galaxies, at the members' brightness", "cluster members"
CASE_TITLES = {"without_break": "Without the Break Filters", "with_break": "With the Two Break Filters"}
COLOURS = ["#d9342b", "#e8b21e", "#2e9e4f", "#2563c9"]       # red, yellow, green, blue


def bin_label(name):
    """Bin name for the figure: 'abs 20-50' -> 'Absorption\\n20\u201350'."""
    if name == "none":
        return "No\nFeature"
    kind, span = name.split(" ")
    return ("Absorption" if kind == "abs" else "Emission") + "\n" + span.replace("-", "\u2013")


def run(name="Bullet", train=None, members_file=None, show=False):
    """Bin one training set for one cluster, through the filter sets its saved run chose. Returns the table of bins."""
    target = cfa.load_target(name, members_file)
    cfa.set_output(target["slug"])
    tag, train_label = cfa.training_tag(train)
    if not os.path.exists(cfa.run_json(tag)):
        sys.exit(f"no saved run for {name} with the {tag} training set: run the full assessment first")
    with open(cfa.run_json(tag)) as f:
        saved = json.load(f)
    cluster = target["members"]
    zbar, sigma_z = cluster.zbar, cluster.sigma_z
    set_z, set_sigma_v, _ = cfa.set_values(target)                             # the same redshift and spread as the run used
    if set_z is not None or set_sigma_v is not None:
        zbar = cluster.zbar if set_z is None else set_z
        sigma_z = (cluster.sigma_v if set_sigma_v is None else set_sigma_v) * (1.0 + zbar) / C_KMS

    # the same templates as the run: from the training file, mixed to the cluster's share of emission-line galaxies
    rng = np.random.default_rng(TRAIN_SEED)
    fraction, _ = cfa.emitter_fraction_of(target)
    full = load_sdss() if train is None else cfa.without_own(os.path.join(config.REPO, train), target)[0]
    library = mix_population(full, fraction, rng)
    templates = build_templates(library, cfa.LINE)[0]
    wide_pad, _spectra.TEMPLATE_PAD_NM = _spectra.TEMPLATE_PAD_NM, cfa.NARROW_PAD_NM
    templates_narrow = build_templates(library, cfa.LINE)[0]
    _spectra.TEMPLATE_PAD_NM = wide_pad
    without, with_ = saved["without_break"], saved["with_break"]
    bands = [tuple(b) for b in with_["break_bands_nm"]]
    prep = {"without_break": prepare(np.array(without["narrow_edges_nm"]), templates_narrow, zbar, sigma_z),
            "with_break": xf.prepare(np.array(with_["narrow_edges_nm"]), bands, templates, zbar, sigma_z)}
    n_with = with_["n_filters"]
    times_with = np.full(n_with, T_TOTAL_H * 3600.0 / n_with)

    rng2 = np.random.default_rng(FINAL_SEED)
    own = with_redshifts(full, gaussian_redshifts(full.n, zbar, sigma_z, rng2))
    dimmed = with_redshifts(scaled_to(full, rng2.choice(brightness(cluster), size=full.n)), gaussian_redshifts(full.n, zbar, sigma_z, rng2))
    print(f"\nTraining bins, {cluster.name}, {train_label.split(' (')[0]}: {full.n} training galaxies, {cfa.LINE} line flux in 1e-17 erg/s/cm^2")
    galaxies, check = [], []
    for sample_name, sample, n_draws in ((OWN, own, N_DRAWS_BINS), (DIMMED, dimmed, N_DRAWS_BINS), (MEMBERS, cluster, N_DRAWS_FINAL)):
        half = np.arange(sample.n) % 2
        flux = rp.line_flux_1e17(sample, cfa.LINE)
        t = pd.DataFrame({"sample": sample_name, "galaxy": [str(i) for i in sample.ids], "line_flux_1e17": flux, "bin": [rp.flux_bin(f) for f in flux],
                          "brightness_vs_bullet_median": brightness(sample) / cfa.BULLET_MEDIAN})
        for case in ("without_break", "with_break"):
            r = (run_pass(sample, prep[case], half, T_TOTAL_H, NOISE_CASE, n_draws, seed=FINAL_SEED) if case == "without_break"
                 else xf.run(sample, prep[case], half, times_with, n_draws, seed=FINAL_SEED))
            given, hit, wrong = cfa.measured_of(r, saved[case]["ambiguity_dchi2"])
            t[f"correct_pct_{case}"], t[f"wrong_pct_{case}"] = 100 * hit.mean(0), 100 * wrong.mean(0)
            if sample_name == MEMBERS:
                check.append(abs(float(hit.sum(1).mean()) - saved[case]["correct"]) < 0.05)
        galaxies.append(t)
    galaxies = pd.concat(galaxies, ignore_index=True)
    galaxies.to_csv(cfa.out_path("galaxies", f"{tag}_training_bins_galaxies.csv"), index=False)

    rows = []
    for sample_name in (OWN, DIMMED, MEMBERS):
        g = galaxies[galaxies["sample"] == sample_name]
        for case in ("without_break", "with_break"):
            for b in [x for x in rp.FLUX_BIN_ORDER if (g["bin"] == x).any()] + ["all"]:
                sub = g if b == "all" else g[g["bin"] == b]
                rows.append({"training": tag, "sample": sample_name, "case": case, "bin": b, "galaxies": len(sub),
                             "correct_pct": float(sub[f"correct_pct_{case}"].mean()), "wrong_pct": float(sub[f"wrong_pct_{case}"].mean()),
                             "few_galaxies": bool(len(sub) < MIN_IN_BIN)})
    table = pd.DataFrame(rows)
    table.to_csv(cfa.out_path("tables", f"{tag}_training_bins.csv"), index=False)
    for sample_name in (OWN, DIMMED, MEMBERS):
        wide = table[table["sample"] == sample_name].pivot(index="bin", columns="case", values="correct_pct")
        counts = table[(table["sample"] == sample_name) & (table["case"] == "without_break")].set_index("bin")["galaxies"]
        print(f"  {sample_name}")
        print(f"    {'bin':12s} {'galaxies':>8s} {'correct % without break':>24s} {'with break':>11s}")
        for b in [x for x in rp.FLUX_BIN_ORDER + ['all'] if x in wide.index]:
            print(f"    {b:12s} {int(counts[b]):8d} {wide.loc[b, 'without_break']:24.0f} {wide.loc[b, 'with_break']:11.0f}"
                  + (f"   fewer than {MIN_IN_BIN} galaxies" if counts[b] < MIN_IN_BIN else ""))
    print(f"  check: the cluster members here give the run's own count ({'yes' if all(check) else 'NO: the saved run and this code differ'})")
    figure(table, [OWN, DIMMED, MEMBERS], ["Training Galaxies, Own Brightness", "Training Galaxies, at the Members' Brightness", "Cluster Members"],
           "sample", f"{cluster.name}: {cfa.training_title(tag)} in Bins of {cfa.LINE} Line Flux", cfa.out_path("plots/bins", f"{tag}_training_bins.png"), show)
    print(f"  saved tables/{tag}_training_bins.csv, galaxies/{tag}_training_bins_galaxies.csv, plots/bins/{tag}_training_bins.png")
    return table


def figure(table, groups, names, column, title, path, show=False):
    """Bars of the share measured correctly in each bin, one colour per group, one panel per case. The number of galaxies is
    written on each bar; a bin with fewer than MIN_IN_BIN galaxies is drawn pale."""
    import matplotlib.pyplot as plt
    table = table[table["bin"] != "all"]
    bins = [b for b in rp.FLUX_BIN_ORDER if (table["bin"] == b).any()]
    width, gap = 0.8 / len(groups), 0.35                               # the same bar width everywhere; a gap between bins
    fig, axes = plt.subplots(2, 1, figsize=(max(10.0, 1.9 * len(bins) + 3), 8.6), sharex=True)
    for ax, case in zip(axes, ("without_break", "with_break")):
        for k, (group, label) in enumerate(zip(groups, names)):
            sub = table[(table[column] == group) & (table["case"] == case)].set_index("bin")
            for j, b in enumerate(bins):
                if b not in sub.index:
                    continue
                x = j * (0.8 + gap) + (k - (len(groups) - 1) / 2) * width
                few = bool(sub.loc[b, "few_galaxies"])
                ax.bar(x, sub.loc[b, "correct_pct"], width * 0.92, color=COLOURS[k], alpha=0.45 if few else 1.0, zorder=3)
                ax.text(x, sub.loc[b, "correct_pct"] + 1.5, f"{int(sub.loc[b, 'galaxies'])}", ha="center", va="bottom", fontsize=8, color="#333333")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Measured Correctly (%)", fontsize=11)
        ax.set_title(CASE_TITLES[case], fontsize=12, loc="left")
        ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_xticks([j * (0.8 + gap) for j in range(len(bins))], [bin_label(b) for b in bins], fontsize=10)
    axes[1].set_xlim(-0.65, (len(bins) - 1) * (0.8 + gap) + 0.65)
    axes[1].set_xlabel(cfa.LINE + r" Line Flux (10$^{-17}$ erg s$^{-1}$ cm$^{-2}$)", fontsize=11)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLOURS[k], label=label) for k, label in enumerate(names)], fontsize=10, frameon=False,
               loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=len(groups))
    fig.suptitle(title, fontsize=14, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.005, f"Number on Each Bar = Galaxies in the Bin; Pale Bars = Fewer Than {MIN_IN_BIN} Galaxies. {T_TOTAL_H:.0f} h in Total.", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.915))
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def compare(name="Bullet", members_file=None, show=False):
    """One table and one figure of every training set binned so far for this cluster (own brightness). Each training set goes
    through the filter set chosen with it; the cluster members are shown through the set of the first training set."""
    target = cfa.load_target(name, members_file)
    cfa.set_output(target["slug"])
    parts, groups, names, members = [], [], [], None
    for _, tag, _ in cfa.TRAININGS:
        path = os.path.join(cfa.BASE, "tables", f"{tag}_training_bins.csv")
        if not os.path.exists(path):
            continue
        t = pd.read_csv(path)
        parts.append(t[t["sample"] == OWN].assign(group=tag))
        groups.append(tag)
        names.append(cfa.training_title(tag))
        if members is None:                                # the members through the set of the first training set listed
            members = t[t["sample"] == MEMBERS].assign(group="members")
            members_from = cfa.training_title(tag)
    if not parts:
        return print(f"no training bins saved yet for {name}")
    parts.append(members)
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(cfa.out_path("tables", "training_bins_comparison.csv"), index=False)
    figure(table, groups + ["members"], names + [f"{target['members'].name} Members (Set From {members_from})"], "group",
           f"{target['members'].name}: Training Sets in Bins of {cfa.LINE} Line Flux (Own Brightness)", cfa.out_path("plots", "training_bins_comparison.png"), show)
    print(f"\nTraining sets side by side ({', '.join(groups)}): saved tables/training_bins_comparison.csv and plots/training_bins_comparison.png")
    return table


if __name__ == "__main__":
    argv = sys.argv[1:]
    options = {}
    for flag in ("--train", "--members"):
        if flag in argv:
            k = argv.index(flag)
            options[flag] = argv[k + 1]
            argv = argv[:k] + argv[k + 2:]
    words = [a for a in argv if not a.startswith("--")]
    cluster_name = " ".join(a for a in words if a != "compare") or "Bullet"
    if "compare" in words:
        compare(cluster_name, options.get("--members"), show="--show" in argv)
    else:
        run(cluster_name, options.get("--train"), options.get("--members"), show="--show" in argv)
