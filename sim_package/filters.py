"""filters.py - turn the optimizer's filter edges into transmission curves, and check them against the requirements.
Filters touch (side by side)."""
import numpy as np

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
FILTER_PEAK = 0.80            # peak transmission (Materion meeting: 80-85% for narrow filters). Datasheet 2 nm part: 0.97
FILTER_SHAPE = "3cavity"      # Materion MJO 009 PE, Fig. 3 (BP 532, 2 nm): flat top, steep sides, fits 1/(1+|2x|^6).
                              # "gaussian" = what Materion said in the meeting; "tophat" = flat between the edges, zero outside
MIN_WIDTH_NM = 0.5            # narrowest realistic filter (Materion meeting). Req 2.3 as submitted says 0.15 nm
from run_simulation import MAX_FILTERS   # F2 (Netterfield): the most filters allowed, set in run_simulation.py (top folder)
RANGE_NM = (300.0, 1000.0)    # F4 / Req 3.1
GRID_STEP_NM = 0.025          # wavelength step of the local grid
GRID_PAD_WIDTHS = 2.5         # the local grid extends this many filter widths past the outer edges
C_KMS = 299792.458

# Rest wavelengths in vacuum [nm] (the MUSE spectra are in vacuum). Ca H+K = midpoint of K 393.48 and H 396.96.
LINE_REST_NM = {"Halpha": 656.46, "Ca H+K": 395.22, "G band": 430.56, "Mg b": 517.60, "Na D": 589.46, "Hbeta": 486.27}
# Rest width of each feature [nm] = W in Req 2.3. The continuum windows either side are not from a published source; move to lines.py later.
LINE_WIDTH_REST_NM = {"Halpha": 6.00, "Ca H+K": 6.00, "G band": 3.63, "Mg b": 3.00, "Na D": 4.65, "Hbeta": 2.87}
# ===================== END OF USER INPUTS =====================
# The team's four extra features of Dec 19 (OII, OIII, NII, SII; continuum windows in lines.py). These lines only fill in a
# rest wavelength or width that is not already in the two dictionaries above, so anything typed there wins.
# Vacuum wavelengths from the SDSS redshift line list: [O II] = midpoint of 372.71 and 372.99, [O III] 500.82, [N II] 658.53,
# [S II] = midpoint of 671.83 and 673.27. Width = gap between the feature's two continuum windows in lines.py.
for _name, _rest, _width in (("OII", 372.85, 3.50), ("OIII", 500.82, 2.50), ("NII", 658.53, 4.00), ("SII", 672.55, 4.00)):
    LINE_REST_NM.setdefault(_name, _rest)
    LINE_WIDTH_REST_NM.setdefault(_name, _width)


def edges_to_nm(edges_z, line):
    """Filter edges in redshift -> filter edges in wavelength [nm] for this line."""
    return LINE_REST_NM[line] * (1.0 + np.asarray(edges_z, float))


def local_grid(edges_nm):
    """Fine wavelength grid [nm] covering the filter set plus a margin. Used for every integral over these filters."""
    edges_nm = np.asarray(edges_nm, float)
    pad = GRID_PAD_WIDTHS * np.diff(edges_nm).max()
    return np.arange(edges_nm.min() - pad, edges_nm.max() + pad, GRID_STEP_NM)


def transmission(edges_nm, lam_nm, shape=FILTER_SHAPE, peak=FILTER_PEAK):
    """Transmission of every filter on the grid lam_nm. Returns an array (n_filters, n_wavelengths).
    Each filter is centred in its bin, with FWHM = bin width. shape: "3cavity", "gaussian" or "tophat"."""
    edges_nm = np.asarray(edges_nm, float)
    centres = 0.5 * (edges_nm[:-1] + edges_nm[1:])
    widths = np.diff(edges_nm)
    x = (lam_nm[None, :] - centres[:, None]) / widths[:, None]        # offset from the centre, in filter widths
    if shape == "3cavity":                                           # 3-cavity interference filter (Materion datasheet fit)
        return peak / (1.0 + np.abs(2.0 * x)**6)
    if shape == "gaussian":
        return peak * np.exp(-4.0 * np.log(2.0) * x**2)
    if shape == "tophat":
        return peak * (np.abs(x) <= 0.5)
    raise ValueError(f"unknown filter shape: {shape}")


def check_requirements(edges_nm, line, zbar, sigma_z):
    """True/False for each requirement a filter set must meet. For reporting the chosen set."""
    edges_nm = np.asarray(edges_nm, float)
    widths = np.diff(edges_nm)
    bw = widths.mean()
    line_nm = LINE_REST_NM[line] * (1.0 + zbar)                       # the line at the cluster mean redshift
    sigma_nm = LINE_REST_NM[line] * sigma_z                           # cluster spread in wavelength
    feature_nm = LINE_WIDTH_REST_NM[line] * (1.0 + zbar)              # W in Req 2.3
    set_centre = 0.5 * (edges_nm[0] + edges_nm[-1])
    return {
        f"F2  at most {MAX_FILTERS} filters":  len(widths) <= MAX_FILTERS,
        "2.1 centre offset < BW/2":           abs(set_centre - line_nm) < bw / 2,
        "2.2 span >= 4 sigma + BW":           edges_nm[-1] - edges_nm[0] >= 4 * sigma_nm + bw - 1e-9,
        "2.3 width >= 0.5 nm (Materion)":     widths.min() >= MIN_WIDTH_NM - 1e-9,
        "2.3 spacing <= BW/2 + W/2":          widths.max() <= bw / 2 + feature_nm / 2,
        "3.1 inside 300-1000 nm":             edges_nm[0] >= RANGE_NM[0] and edges_nm[-1] <= RANGE_NM[1],
    }


if __name__ == "__main__":                                            # run: python3 -m sim_package.filters
    from sim_package.optimizer import params_to_edges, start_widths
    zbar, sigma_z = 0.2970, 0.00527                                   # Bullet
    for span_sigma in (2.0, 3.0):
        edges = edges_to_nm(params_to_edges(start_widths(6, sigma_z, span_sigma), zbar), "Ca H+K")
        lam = local_grid(edges)
        T = transmission(edges, lam)
        print(f"\nCa H+K, 6 filters, half-span {span_sigma} sigma")
        print("  edges [nm]:", np.round(edges, 2))
        print("  width [nm]:", round(float(np.diff(edges)[0]), 3), "| grid points:", len(lam), "| T shape:", T.shape, "| peak:", round(float(T.max()), 3))
        for name, ok in check_requirements(edges, "Ca H+K", zbar, sigma_z).items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")