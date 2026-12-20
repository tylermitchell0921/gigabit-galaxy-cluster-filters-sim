"""plot_filters.py - draw the chosen filter set next to the starting set, over the cluster's galaxies.
Run after run_bullet.py:   python3 -m Phase2_full_model.plot_filters        (reads outputs/chosen_filter_set.csv)
Starting set = same line and number of filters, equal widths, the narrowest span that meets Req 2.2.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sim_package import config
from sim_package.filters import LINE_REST_NM, edges_to_nm, local_grid, transmission, check_requirements
from sim_package.spectra import load_bullet
from sim_package.lines import CONTINUUM_WINDOWS_NM
from sim_package.optimizer import params_to_edges, start_widths

OUT_DIR = os.path.join(config.REPO, "outputs")


def starting_edges(line, n, zbar, sigma_z):
    """Equal widths with the narrowest half-span (0.1 sigma steps) that passes Req 2.2: what you would pick from the requirements alone."""
    for span_sigma in np.arange(2.0, 6.01, 0.1):
        edges = edges_to_nm(params_to_edges(start_widths(n, sigma_z, span_sigma), zbar), line)
        if check_requirements(edges, line, zbar, sigma_z)["2.2 span >= 4 sigma + BW"]:
            return edges, span_sigma
    raise ValueError("no span up to 6 sigma meets Req 2.2")


def draw(ax, edges, cluster, line, title):
    """One panel: filter curves (blue), every member's spectrum at its own redshift (grey), with its line feature in red; ticks mark each member's line centre."""
    lam = local_grid(edges)
    lam = np.linspace(min(lam[0], LINE_REST_NM[line] * (1 + cluster.zbar - 4 * cluster.sigma_z) - 3),
                      max(lam[-1], LINE_REST_NM[line] * (1 + cluster.zbar + 4 * cluster.sigma_z) + 3), 3000)
    for T in transmission(edges, lam):
        ax.fill_between(lam, T, alpha=0.25, color="C0")
        ax.plot(lam, T, color="C0", lw=1)
    (_, feature_lo), (feature_hi, _) = CONTINUUM_WINDOWS_NM[line]         # the feature lies between the two continuum windows
    for i in range(cluster.n):                                          # every member, at its own redshift
        wave_rest, flux = cluster.rest[i]
        spec = np.interp(lam, wave_rest * (1 + cluster.z[i]), flux, left=np.nan, right=np.nan)
        spec = 0.95 * spec / np.nanmax(spec)
        ax.plot(lam, spec, color="0.3", lw=0.5, alpha=0.25,
                label=f"member spectra ({cluster.n}), each scaled to its own maximum" if i == 0 else None)
        in_feature = (lam > feature_lo * (1 + cluster.z[i])) & (lam < feature_hi * (1 + cluster.z[i]))
        ax.plot(lam[in_feature], spec[in_feature], color="C3", lw=0.7, alpha=0.5,
                label=f"{line} feature of each member" if i == 0 else None)
    line_obs = LINE_REST_NM[line] * (1 + cluster.z)                    # where each member's line sits
    ax.plot(line_obs, np.full_like(line_obs, 1.02), "|", color="C3", ms=10, label=f"{line} centre of each member ({cluster.n})")
    ax.set_xlim(lam[0], lam[-1]); ax.set_ylim(0, 1.08)
    ax.set_ylabel("transmission"); ax.set_title(title, fontsize=10)


TRAINING_NAMES = {"sdss": "SDSS field galaxies", "desi": "DESI field galaxies",
                  "sdss_clusters": "SDSS galaxies in clusters", "desi_clusters": "DESI galaxies in clusters"}


def main(csv=os.path.join(OUT_DIR, "chosen_filter_set.csv")):
    """csv: a chosen-set file, or just the name of a training set whose saved Bullet result to plot
    (python3 -m Phase2_full_model.plot_filters desi_clusters). With no argument: the run_bullet.py result."""
    if not os.path.exists(csv):
        csv = os.path.join(OUT_DIR, "clusters", f"Bullet_chosen_filter_set_trained_on_{csv}.csv")
    name = os.path.basename(csv)
    tag = name.split("_trained_on_")[1][:-4] if "_trained_on_" in name else ""          # training set, from the file name
    if tag:
        trained, source = TRAINING_NAMES.get(tag, tag), "saved run"
    else:
        from sim_package import spectra
        default = getattr(spectra, "TRAINING_FILE", "sdss_training.npz").replace("_training.npz", "")
        trained, source = TRAINING_NAMES.get(default, default), "run_bullet.py"
    chosen = pd.read_csv(csv)
    line, n = chosen["line"].iloc[0], len(chosen)
    final = np.append(chosen["lower_edge_nm"].to_numpy(), chosen["upper_edge_nm"].iloc[-1])
    cluster = load_bullet()
    start, span_sigma = starting_edges(line, n, cluster.zbar, cluster.sigma_z)

    for name, e in (("starting", start), ("chosen", final)):
        print(f"{name:8s}: span {e[-1] - e[0]:.2f} nm, widths {np.round(np.diff(e), 2)} nm, edges {np.round(e, 2)}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    draw(axes[0], start, cluster, line, f"Starting set: {n} equal filters of {np.diff(start)[0]:.2f} nm, "
         f"narrowest span meeting Req 2.2 ({start[-1] - start[0]:.2f} nm)")
    w = np.diff(final)
    widths_text = f"of {w[0]:.2f} nm" if np.ptp(w) < 0.02 else "of " + ", ".join(f"{x:.2f}" for x in w) + " nm"
    draw(axes[1], final, cluster, line, f"Chosen set, trained on {trained} ({source})\n{n} filters {widths_text} (span {final[-1] - final[0]:.2f} nm)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set_xlabel("observed wavelength [nm]")
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"filter_sets{'_trained_on_' + tag if tag else ''}.png")   # one file per training set
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")
    plt.show()


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])