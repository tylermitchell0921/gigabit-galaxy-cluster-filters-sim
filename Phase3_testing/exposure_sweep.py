"""exposure_sweep.py - how many Bullet galaxies the chosen filter set measures as the total exposure time grows.
Run from the repo root, after run_bullet.py:   python3 -m Phase3_testing.exposure_sweep

The filter set is NOT re-optimized for each time (it is the one chosen for 48 h in outputs/chosen_filter_set.csv), and the
ambiguity threshold is the one it was given in that run, so the counts are a conservative guide.
Prints, for each total time, the galaxies measured correctly (and wrong), and each galaxy's estimated time to be measured
correctly in at least half of the observations. Saves outputs/exposure_sweep.png.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sim_package import config
from sim_package.spectra import load_bullet, load_sdss, build_templates, is_emitter, mix_population
from sim_package.pipeline import prepare, run_pass
from Phase2_full_model.run_bullet import NOISE_CASE, TRAIN_SEED, EMITTER_FRACTION, TRAIN_ON, FINAL_SEED

OUT_DIR = os.path.join(config.REPO, "outputs")
# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
TIMES_H = [12, 24, 48, 96, 192, 480, 960, 2400, 4800, 10000, 50000, 1000000]   # total hours, shared equally between the filters
N_DRAWS = 60                               # noise draws per time (fewer than run_bullet's 120, to keep this to a minute or two)
HALF = 0.5                                 # "measured" = correct in at least this share of the observations
# ===================== END OF USER INPUTS =====================


# Line, filter edges and ambiguity threshold of the set chosen by run_bullet.py.
def chosen():
    c = pd.read_csv(os.path.join(OUT_DIR, "chosen_filter_set.csv"))
    line = c["line"].iloc[0]
    edges = np.append(c["lower_edge_nm"].to_numpy(float), c["upper_edge_nm"].iloc[-1])
    with open(os.path.join(OUT_DIR, f"bullet_run_trained_on_{TRAIN_ON}.json")) as f:
        run = json.load(f)
    for r in run["results"]:
        if (r["line"] == line and r["real"] is not None and len(r["edges_nm"]) == len(edges)
                and np.allclose(r["edges_nm"], edges, atol=0.01)):
            return line, edges, r["real"]["ambiguity_dchi2"]
    raise RuntimeError("chosen_filter_set.csv does not match the saved run: rerun run_bullet.py")


# Observe the Bullet through the chosen set at each total exposure time, and report how many galaxies are measured.
def main():
    line, edges, threshold = chosen()
    cluster = load_bullet()
    rng = np.random.default_rng(TRAIN_SEED)                          # the same templates as run_bullet.py
    fraction = float(is_emitter(cluster).mean()) if EMITTER_FRACTION is None else float(EMITTER_FRACTION)
    templates = build_templates(mix_population(load_sdss(), fraction, rng), line)[0]
    prep = prepare(edges, templates, cluster.zbar, cluster.sigma_z)
    half = np.arange(cluster.n) % 2
    print(f"{line}, {len(edges) - 1} filters ({edges[0]:.2f}-{edges[-1]:.2f} nm), not re-optimized; {N_DRAWS} noise draws per time")
    print(f"  {'total h':>9s} {'h per filter':>12s} {'correct':>8s} {'wrong':>6s} {'wrong %':>8s}")
    p_hits, rows = [], []
    for t in TIMES_H:
        r = run_pass(cluster, prep, half, float(t), NOISE_CASE, N_DRAWS, seed=FINAL_SEED, ambiguity_dchi2=threshold)
        hit = r["measured"] & (np.abs(r["dv"]) <= r["tol_kms"])
        wrong = r["measured"] & ~hit
        n_hit, n_wrong, n_meas = hit.sum(1).mean(), wrong.sum(1).mean(), r["measured"].sum(1).mean()
        p_hits.append(hit.mean(0))
        rows.append((t, n_hit, n_wrong))
        print(f"  {t:9,.0f} {t / (len(edges) - 1):12,.0f} {n_hit:8.1f} {n_wrong:6.1f} {100 * n_wrong / max(n_meas, 1e-9):7.0f}%")
    p_hits = np.array(p_hits)                                        # [time, galaxy]

    first = [next((TIMES_H[k] for k in range(len(TIMES_H)) if p_hits[k, i] >= HALF), None) for i in range(cluster.n)]
    never = [cluster.ids[i] for i in range(cluster.n) if first[i] is None]
    done = sorted(f for f in first if f is not None)
    print(f"\nTime at which each galaxy is first measured correctly in at least {100 * HALF:.0f}% of observations:")
    for t in TIMES_H:
        print(f"  by {t:9,.0f} h: {sum(f <= t for f in done):2d} of {cluster.n}")
    if never:
        print(f"  never within {TIMES_H[-1]:,} h ({len(never)}): {', '.join(map(str, never))}")
        print("  These fail even with almost no noise: their measured velocity is off for another reason (for example a spectrum")
        print("  that does not match the template, or the H and K dips being confused), not because they are too faint.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", color="C2", label="measured correctly")
    ax.plot([r[0] for r in rows], [r[2] for r in rows], "s--", color="C3", label="wrong")
    ax.axhline(cluster.n, color="0.4", lw=0.8, ls=":")
    ax.axvline(48, color="0.6", lw=0.8)
    ax.text(48, cluster.n * 0.5, " 48 h", color="0.4", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("total exposure time [h], shared between the filters (log scale)")
    ax.set_ylabel(f"galaxies (of {cluster.n})"); ax.set_ylim(0, cluster.n + 2)
    ax.set_title(f"Bullet galaxies measured by the chosen {line} set as exposure grows (set not re-optimized)", fontsize=10)
    ax.legend()
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, "exposure_sweep.png"), dpi=150)
    print(f"\nsaved {os.path.join(OUT_DIR, 'exposure_sweep.png')}")
    plt.show()


if __name__ == "__main__":
    main()