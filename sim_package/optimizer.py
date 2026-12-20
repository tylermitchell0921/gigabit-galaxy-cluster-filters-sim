"""optimizer.py - choose the filter set.
Brute force over line, number of filters and common width; Nelder-Mead on the individual widths.
Works in redshift (z). Needs only cost_fn(edges_z, line) -> float (lower is better).
"""
import numpy as np
from scipy.optimize import minimize

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
MIN_SPAN_SIGMA = 1.0                     # lower limit of the scan; below Req 2.2 (2.0) on purpose, to check it
MAX_SPAN_SIGMA = 6.0                     # upper limit of the scan
SPAN_STEP_SIGMA = 0.5                    # scan resolution, in units of sigma_z
N_SPAN_STEPS = int(round((MAX_SPAN_SIGMA - MIN_SPAN_SIGMA) / SPAN_STEP_SIGMA)) + 1 
SPAN_SIGMAS = np.linspace(MIN_SPAN_SIGMA, MAX_SPAN_SIGMA, N_SPAN_STEPS)   # half-spans to scan, in units of sigma_z
SIMPLEX_STEP = 0.15                      # Nelder-Mead starting step, as a fraction of the mean width
XATOL = 2e-5                             # stop when widths change by less than this in z (about 6 km/s)
FATOL = 2.0                              # stop when the cost changes by less than this [km/s]
MAXFEV = 300                             # most passes Nelder-Mead may use
PENALTY = 1e6                            # cost of a filter set that breaks a limit
# ===================== END OF USER INPUTS =====================


def params_to_edges(half_widths_z, zbar):
    """Filter widths -> filter edges, in redshift.

    half_widths_z : n/2 widths in z, listed from the centre outward
    zbar          : cluster mean redshift (the set is mirrored about it)
    returns       : n+1 edges in z, lowest to highest; the filters touch
    """
    right = np.cumsum(half_widths_z)                     # distance of each edge from the centre
    left = -right[::-1]
    return zbar + np.concatenate([left, [0.0], right])


def start_widths(n, sigma_z, span_sigma=MIN_SPAN_SIGMA):
    """n/2 equal widths that together reach span_sigma * sigma_z from the centre."""
    return np.full(n // 2, span_sigma * sigma_z / (n // 2))


def scan_equal(cost_fn, line, n, zbar, sigma_z, min_w_z):
    """Brute force over the common width (all filters equal). Returns the best set as a dict, or None if none is allowed."""
    best = None
    passes = 0
    for span_sigma in SPAN_SIGMAS:
        widths = start_widths(n, sigma_z, span_sigma)
        if widths[0] < min_w_z:                          # narrower than the manufacturer can make
            continue
        edges = params_to_edges(widths, zbar)
        cost = cost_fn(edges, line)
        passes += 1
        if best is None or cost < best["cost"]:
            best = dict(line=line, n=n, widths_z=widths, edges_z=edges, cost=float(cost),
                        converged=True, iterations=0)
    if best is not None:
        best["passes"] = passes
    return best


def optimize_one(cost_fn, line, n, zbar, sigma_z, min_w_z, start):
    """Nelder-Mead on the n/2 individual widths, for one line and one number of filters.

    start : n/2 widths to start from (use the result of scan_equal)
    """
    # Cost of the set with these widths; a large penalty if a width or the span is outside its limits.
    def f(widths):
        widths = np.asarray(widths, float)
        half_span = widths.sum()
        if widths.min() < min_w_z or half_span < MIN_SPAN_SIGMA * sigma_z or half_span > MAX_SPAN_SIGMA * sigma_z:
            return PENALTY
        return cost_fn(params_to_edges(widths, zbar), line)

    start = np.asarray(start, float)
    step = SIMPLEX_STEP * start.mean()
    simplex = np.vstack([start] + [start + step * np.eye(len(start))[i] for i in range(len(start))])   # n/2 + 1 starting sets

    res = minimize(f, start, method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, xatol=XATOL, fatol=FATOL, maxfev=MAXFEV))
    widths = np.asarray(res.x, float)
    return dict(line=line, n=n, widths_z=widths, edges_z=params_to_edges(widths, zbar), cost=float(res.fun),
                converged=bool(res.success), iterations=int(res.nit), passes=int(res.nfev))


def optimize_all(cost_fn, lines, n_list, zbar, sigma_z, min_w_z_of_line, vary_widths=False):
    """Loop over every line and number of filters. Returns one result dict per (line, n), best first.

    min_w_z_of_line : function line -> smallest allowed width in z (0.5 nm / rest wavelength in nm)
    vary_widths     : False = equal widths only; True = also let Nelder-Mead vary the individual widths

    Each result also records how much work it took (for every filter count, whichever step won):
      scan_sets     : filter sets scored by the equal-width scan
      nm_iterations : Nelder-Mead iterations (0 if vary_widths is False)
      nm_sets       : filter sets scored by Nelder-Mead (one iteration scores 1 to n/2 + 2 sets)
      passes        : scan_sets + nm_sets = every filter set run through the simulation
    """
    results = []
    for line in lines:
        min_w_z = min_w_z_of_line(line)
        for n in n_list:
            calls = [0]

            def counted(edges_z, line_):                      # counts every filter set the simulation actually scores
                calls[0] += 1
                return cost_fn(edges_z, line_)

            best = scan_equal(counted, line, n, zbar, sigma_z, min_w_z)
            if best is None:
                continue
            scan_sets = calls[0]
            work = dict(nm_iterations=0, nm_sets=0, nm_converged=None)
            if vary_widths:
                varied = optimize_one(counted, line, n, zbar, sigma_z, min_w_z, start=best["widths_z"])
                work = dict(nm_iterations=varied["iterations"], nm_sets=calls[0] - scan_sets, nm_converged=varied["converged"])
                if varied["cost"] < best["cost"]:
                    best = varied
            best.update(scan_sets=scan_sets, passes=calls[0], **work)
            results.append(best)
    return sorted(results, key=lambda r: r["cost"])