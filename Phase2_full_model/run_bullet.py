"""run_bullet.py - choose the filter set for the Bullet Cluster.     Run: python3 -m Phase2_full_model.run_bullet
1. Load the 48 MUSE members (the test set).
2. Make training clusters at redshifts that follow the predicted Gaussian N(mean z, sigma_z):
     TRAIN_ON = "sdss"   : SDSS field-galaxy spectra (data/sdss_training.npz), mixed to the cluster's fraction of Halpha
                           emitters (EMITTER_FRACTION) and scaled to the members' brightnesses. Templates also come from
                           SDSS, so no Bullet spectrum is used to design the filters. Only three facts about the target
                           are used: its mean redshift and spread, its emitter fraction, and its members' brightnesses.
     TRAIN_ON = "bullet" : the Bullet members' own spectra at simulated redshifts (the first version).
3. optimizer.optimize_all scores filter sets on the training clusters.
4. The best few are re-scored on the REAL Bullet spectra and redshifts with fresh noise: these are the numbers to report.
"""
import os
import json
import time
import numpy as np
import pandas as pd
from sim_package import config
from sim_package.filters import LINE_REST_NM, MIN_WIDTH_NM, edges_to_nm, check_requirements
from sim_package.spectra import (load_bullet, load_sdss, with_redshifts, build_templates, brightness, select, scaled_to,
                                 gaussian_redshifts, feature_ew, is_emitter, mix_population)
from sim_package.pipeline import prepare, run_pass, rescore, calibrate_ambiguity, wrong_fraction, MAX_WRONG_FRACTION, VERR_FRAC
from sim_package.optimizer import optimize_all

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
TRAIN_ON = "sdss"                         # "sdss" or "bullet": where the training spectra and templates come from
from sim_package.spectra import TRAINING_FILE       # which file TRAIN_ON = 'sdss' reads (set in spectra.py)
EMITTER_FRACTION = None                   # fraction of members with Halpha in emission. None = measure it from the target's spectra.
                                          # For a cluster with no spectra yet, set it from the literature (0 = all passive, 1 = all star-forming).
QUICK = False                             # True: 2 lines, 3 filter counts (about a minute). False: everything.
# LINES = ["Ca H+K", "Halpha"] if QUICK else list(LINE_REST_NM)
LINES = ["Ca H+K"]
# N_LIST = [4, 6, 8] if QUICK else [2, 4, 6, 8, 10]
N_LIST = [6, 8, 10]
VARY_WIDTHS = True                       # True: also let Nelder-Mead vary the individual widths
T_TOTAL_H = 48.0                          # total exposure (Barth: units of 12 h; 60 h is "pushing it")
NOISE_CASE = "as_coded"                   # one readout per filter exposure, values from config.py (see pipeline.NOISE_CASES)
N_TRAIN = 4                               # training clusters (redshift draws)
N_DRAWS_TRAIN = 10                        # noise draws per training cluster
TRAIN_SEED = 11                           # fixed, so every filter set sees the same redshifts and noise
N_DRAWS_FINAL = 120                       # noise draws for the reported numbers
FINAL_SEED = 999                          # different from every training seed
N_FINAL = 5                               # how many of the best sets to re-score on the real redshifts
OUTPUT_DIR = os.path.join(config.REPO, "outputs")   # results are saved here, so plots do not need a rerun
PLOT_AT_SETS = (50, 100, 150, 200, 250)   # show the filter set being tried at these points (this run scores about 253 sets); () = no plots
# ===================== END OF USER INPUTS =====================


# Steps 1 to 5 at the top of this file: design filter sets on the training clusters, test the best on the real members, choose one and save it.
def main():
    cluster = load_bullet()
    zbar, sigma_z = cluster.zbar, cluster.sigma_z
    print(f"{cluster.name}: {cluster.n} galaxies, mean z {zbar:.4f}, sigma_v {cluster.sigma_v:.0f} km/s")
    print(f"noise case {NOISE_CASE}, {T_TOTAL_H:.0f} h total, lines {LINES}, filter counts {N_LIST}")
    print(f"rules: line detected at 3 sigma (Req 3.2); correct = within sigma_v/3 = {VERR_FRAC * cluster.sigma_v:.0f} km/s; "
          f"wrong velocities at most {100 * MAX_WRONG_FRACTION:.0f}% of measured\n")

    rng = np.random.default_rng(TRAIN_SEED)
    test_half = np.arange(cluster.n) % 2                      # which of the two templates each Bullet galaxy is fitted with
    if TRAIN_ON == "sdss":
        fraction = float(is_emitter(cluster).mean()) if EMITTER_FRACTION is None else float(EMITTER_FRACTION)
        full_library = load_sdss()
        print(f"training spectra: data/{TRAINING_FILE}")
        library = mix_population(full_library, fraction, rng)
        library_half = np.arange(library.n) % 2
        print(f"emitter fraction {fraction:.2f} ({'measured from the target' if EMITTER_FRACTION is None else 'set by hand'}); "
              f"SDSS file has {int(is_emitter(full_library).sum())} emitters of {full_library.n}")
        target_brightness = brightness(cluster)               # stands in for a catalogue of member magnitudes
        print(f"training on {library.name}: {library.n} spectra, median brightness {np.median(brightness(library)) / np.median(target_brightness):.1f}x the Bullet members' (rescaled to match)")
        for line in LINES:
            print(f"  {line}: median feature strength (EW) SDSS {np.nanmedian(feature_ew(library, line)):.2f} nm, Bullet {np.nanmedian(feature_ew(cluster, line)):.2f} nm")
        training = []
        for _ in range(N_TRAIN):                              # each training cluster: 48 SDSS spectra, Bullet-like brightnesses, Gaussian redshifts
            index = rng.choice(library.n, size=cluster.n, replace=library.n < cluster.n)
            sample = scaled_to(select(library, index), rng.permutation(target_brightness))
            training.append((with_redshifts(sample, gaussian_redshifts(cluster.n, zbar, sigma_z, rng)), library_half[index]))
        templates = {line: build_templates(library, line)[0] for line in LINES}
    elif TRAIN_ON == "bullet":
        print("training on the Bullet members' own spectra at simulated redshifts")
        training = [(with_redshifts(cluster, zbar + sigma_z * rng.standard_normal(cluster.n)), test_half) for _ in range(N_TRAIN)]
        templates = {line: build_templates(cluster, line)[0] for line in LINES}
    else:
        raise ValueError(f"TRAIN_ON must be 'sdss' or 'bullet', not {TRAIN_ON!r}")
    print()

    def train(edges_z, line):
        """Score one filter set on the training clusters. The ambiguity threshold is set so that wrong velocities
        stay within the reliability requirement, so every filter set is judged under the same rule.
        Returns (mean cost, ambiguity threshold)."""
        prep = prepare(edges_to_nm(edges_z, line), templates[line], zbar, sigma_z)
        passes = [run_pass(c, prep, half, T_TOTAL_H, NOISE_CASE, N_DRAWS_TRAIN, seed=k) for k, (c, half) in enumerate(training)]
        threshold = calibrate_ambiguity(passes)
        return float(np.mean([rescore(p, threshold)["cost"] for p in passes])), threshold

    history = []                                          # every filter set the optimizer scores: (line, edges_z, cost)

    def cost_fn(edges_z, line):
        """What the optimizer calls. Also records each set, and shows a progress plot at the set numbers in PLOT_AT_SETS."""
        cost = train(edges_z, line)[0]
        history.append((line, np.array(edges_z, float), cost))
        if len(history) in PLOT_AT_SETS:
            show_progress(history, cluster)
        return cost

    t0 = time.time()
    results = optimize_all(cost_fn, LINES, N_LIST, zbar, sigma_z, lambda line: MIN_WIDTH_NM / LINE_REST_NM[line], vary_widths=VARY_WIDTHS)
    print(f"optimizer: {sum(r['passes'] for r in results)} filter sets scored in {time.time() - t0:.0f} s\n")

    print("Optimizer work per line and filter count (each filter set scored is one possible plot):")
    print(f"  {'line':7s} {'n':>2s} {'scan sets':>9s} {'NM iterations':>13s} {'NM sets':>7s} {'NM converged':>12s} {'total sets':>10s}")
    for r in sorted(results, key=lambda r: (r["line"], r["n"])):
        conv = "-" if r["nm_converged"] is None else ("yes" if r["nm_converged"] else "no (hit limit)")
        print(f"  {r['line']:7s} {r['n']:2d} {r['scan_sets']:9d} {r['nm_iterations']:13d} {r['nm_sets']:7d} {conv:>12s} {r['passes']:10d}")
    print(f"  {'total':10s} {sum(r['scan_sets'] for r in results):9d} {sum(r['nm_iterations'] for r in results):13d} "
          f"{sum(r['nm_sets'] for r in results):7d} {'':12s} {sum(r['passes'] for r in results):10d}\n")

    print("All results (training score, simulated redshifts):")
    print(f"  {'line':7s} {'n':>2s} {'cost':>7s}  {'half-span':>9s}  widths [nm], centre outward")
    for r in results:
        w_nm = r["widths_z"] * LINE_REST_NM[r["line"]]
        print(f"  {r['line']:7s} {r['n']:2d} {r['cost']:7.1f}  {r['widths_z'].sum() / sigma_z:7.2f} s  {np.round(w_nm, 2)}")

    print(f"\nBest {N_FINAL} re-scored on the REAL Bullet spectra and redshifts, fresh noise ({N_DRAWS_FINAL} draws):")
    print(f"  {'line':7s} {'n':>2s} {'cost':>7s} {'hits':>5s} {'wrong':>5s} {'wrong %':>7s} {'rms km/s':>8s} {'ambiguity':>9s}  requirements")
    final = []
    for r in results[:N_FINAL]:
        edges_nm = edges_to_nm(r["edges_z"], r["line"])
        threshold = train(r["edges_z"], r["line"])[1]              # from the training clusters only
        result = run_pass(cluster, prepare(edges_nm, templates[r["line"]], zbar, sigma_z), test_half, T_TOTAL_H, NOISE_CASE,
                          N_DRAWS_FINAL, seed=FINAL_SEED, ambiguity_dchi2=threshold)
        s = dict(result["score"], ambiguity_dchi2=threshold, wrong_fraction=float(wrong_fraction([result], threshold)))
        failed = [name[:3].strip() for name, ok in check_requirements(edges_nm, r["line"], zbar, sigma_z).items() if not ok]
        print(f"  {r['line']:7s} {r['n']:2d} {s['cost']:7.1f} {s['n_hit']:5.1f} {s['n_wrong']:5.1f} {100 * s['wrong_fraction']:6.1f}% {s['rms_kms']:8.0f} {threshold:9.2f}  {'all pass' if not failed else 'FAILS ' + ', '.join(failed)}")
        final.append((s["cost"], r, s, edges_nm))

    save_results(results, final, cluster)
    # Reliability is a requirement (wrong velocities at most MAX_WRONG_FRACTION of measured), so the chosen set is the
    # lowest-cost one among the tested sets that meet it; only if none does is the lowest cost taken (added Dec 19).
    reliable = [item for item in final if item[2]["wrong_fraction"] <= MAX_WRONG_FRACTION]
    cost, r, s, edges_nm = min(reliable or final, key=lambda item: item[0])
    if not reliable:
        print("\nNo tested set meets the reliability requirement; the lowest-cost set is taken.")
    print(f"\nChosen: {r['line']}, {r['n']} filters, edges [nm]: {np.round(edges_nm, 2)}")
    out_dir = os.path.join(config.REPO, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "chosen_filter_set.csv")
    pd.DataFrame({"line": r["line"], "filter": np.arange(1, r["n"] + 1),
                  "lower_edge_nm": np.round(edges_nm[:-1], 2), "upper_edge_nm": np.round(edges_nm[1:], 2),
                  "centre_nm": np.round(0.5 * (edges_nm[:-1] + edges_nm[1:]), 2), "fwhm_nm": np.round(np.diff(edges_nm), 2)}).to_csv(out_csv, index=False)
    print(f"        saved to {out_csv}")
    print(f"        {s['n_hit']:.1f} of {cluster.n} galaxies measured correctly, {s['n_wrong']:.1f} wrong "
          f"({100 * s['wrong_fraction']:.0f}% of measured; limit {100 * MAX_WRONG_FRACTION:.0f}%), rms error {s['rms_kms']:.0f} km/s")
    return results, final


def show_progress(history, cluster):
    """Two panels over the 48 Bullet spectra: the first filter set the optimizer tried (top) and the one it is trying now
    (bottom), with the best so far. Opens a window without pausing the run, and saves outputs/progress_set_<k>.png."""
    import matplotlib.pyplot as plt
    from Phase2_full_model.plot_filters import draw
    k = len(history)
    first_line, first_edges, first_cost = history[0]
    line, edges, cost = history[-1]
    best_line, best_edges, best_cost = min(history, key=lambda h: h[2])
    first_nm, now_nm = edges_to_nm(first_edges, first_line), edges_to_nm(edges, line)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    draw(axes[0], first_nm, cluster, first_line, f"Set 1 (first tried): {len(first_nm) - 1} filters, training cost {first_cost:.0f}")
    draw(axes[1], now_nm, cluster, line, f"Set {k} (now): {len(now_nm) - 1} filters, widths {np.round(np.diff(now_nm), 2)} nm, "
         f"training cost {cost:.0f}  |  best so far {best_cost:.0f} ({len(best_edges) - 1} filters)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set_xlabel("observed wavelength [nm]")
    fig.suptitle(f"Optimizer progress: filter set {k} scored so far", fontsize=11)
    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"progress_set_{k:03d}.png")
    fig.savefig(path, dpi=120)
    print(f"  [progress plot: set {k}, {line} {len(now_nm) - 1} filters, cost {cost:.0f}, best so far {best_cost:.0f} -> {path}]", flush=True)
    plt.show(block=False)
    plt.pause(0.5)                                         # lets the window draw; the run carries on


def save_results(results, final, cluster):
    """Write every result to outputs/bullet_run.json so plots and tables can be made later without rerunning."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    real = {(r["line"], r["n"]): s for _, r, s, _ in final}
    rows = []
    for r in results:
        s = real.get((r["line"], r["n"]))
        rows.append(dict(line=r["line"], n=r["n"], training_cost=r["cost"], converged=r["converged"], passes=r["passes"],
                         scan_sets=r["scan_sets"], nm_iterations=r["nm_iterations"], nm_sets=r["nm_sets"],
                         widths_z=r["widths_z"].tolist(), edges_z=r["edges_z"].tolist(),
                         edges_nm=edges_to_nm(r["edges_z"], r["line"]).tolist(),
                         real=None if s is None else dict(cost=s["cost"], hits=s["n_hit"], wrong=s["n_wrong"], rms_kms=s["rms_kms"],
                                                          wrong_fraction=s["wrong_fraction"], ambiguity_dchi2=s["ambiguity_dchi2"],
                                                          p_hit=s["p_hit"].tolist())))
    run = dict(cluster=cluster.name, n_galaxies=cluster.n, zbar=cluster.zbar, sigma_z=cluster.sigma_z, sigma_v=cluster.sigma_v,
               galaxy_ids=list(cluster.ids), train_on=TRAIN_ON, training_file=TRAINING_FILE if TRAIN_ON == 'sdss' else None, emitter_fraction_setting=EMITTER_FRACTION, t_total_h=T_TOTAL_H, noise_case=NOISE_CASE, vary_widths=VARY_WIDTHS,
               lines=LINES, n_list=N_LIST, results=rows)
    path = os.path.join(OUTPUT_DIR, f"bullet_run_trained_on_{TRAIN_ON}.json")
    with open(path, "w") as f:
        json.dump(run, f, indent=1)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()