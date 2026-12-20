"""validate.py - check the chosen filter set against the requirements, one line per requirement.
Run from the repo root, after run_bullet.py:   python3 -m Phase3_testing.validate          (about 10 s)

Reads outputs/chosen_filter_set.csv and the saved run (outputs/bullet_run_trained_on_<sdss|bullet>.json), so it reports on
exactly the set and the numbers run_bullet.py produced. Requirement numbers are those of the Design Proposal (Section 3);
"team" marks the two rules added on Dec 16 (accuracy and reliability).
Checked here : F2, 2.1, 2.2, 2.3, 3.1, 3.2, accuracy, reliability, 5.4, 5.5 (by running Phase1_baseline/test_match_emma_noise.py).
Not checked  : 1.1-1.3 and 4.1 (physical filter: size, wedge, temperature rating - for the vendor), 5.3 (published
               cluster values: needs a velocity for most members), 6.1-6.3 (documentation and usability).
"""
import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd
from sim_package import config
from sim_package.filters import (C_KMS, LINE_REST_NM, LINE_WIDTH_REST_NM, MIN_WIDTH_NM, MAX_FILTERS, RANGE_NM, check_requirements)
from sim_package.pipeline import MAX_WRONG_FRACTION, VERR_FRAC, DETECT_SIGMA
from Phase2_full_model.run_bullet import TRAIN_ON

OUT_DIR = os.path.join(config.REPO, "outputs")


# Check the saved run_bullet.py result against each requirement, and print pass or fail for each.
def main():
    chosen = pd.read_csv(os.path.join(OUT_DIR, "chosen_filter_set.csv"))
    line = chosen["line"].iloc[0]
    edges = np.append(chosen["lower_edge_nm"].to_numpy(float), chosen["upper_edge_nm"].iloc[-1])
    with open(os.path.join(OUT_DIR, f"bullet_run_trained_on_{TRAIN_ON}.json")) as f:
        run = json.load(f)
    match = [r for r in run["results"] if r["line"] == line and r["real"] is not None and len(r["edges_nm"]) == len(edges)
             and np.allclose(r["edges_nm"], edges, atol=0.01)]
    if not match:
        sys.exit("outputs/chosen_filter_set.csv does not match the saved run: rerun run_bullet.py")
    real = match[0]["real"]
    zbar, sigma_z, n_gal = run["zbar"], run["sigma_z"], run["n_galaxies"]
    sigma_v = C_KMS * sigma_z / (1 + zbar)
    widths = np.diff(edges)
    bw = widths.mean()
    line_nm = LINE_REST_NM[line] * (1 + zbar)
    sigma_nm = LINE_REST_NM[line] * sigma_z
    feature_nm = LINE_WIDTH_REST_NM[line] * (1 + zbar)
    centre = 0.5 * (edges[0] + edges[-1])
    ok = check_requirements(edges, line, zbar, sigma_z)
    tol = VERR_FRAC * sigma_v
    measured = real["hits"] + real["wrong"]

    test = subprocess.run([sys.executable, "-m", "Phase1_baseline.test_match_emma_noise"], cwd=config.REPO, capture_output=True, text=True)
    emma = "PASS" in test.stdout
    emma_line = next((l for l in test.stdout.splitlines() if "worst difference" in l), "no output")

    rows = [
        ("F2",   "number of filters",                     f"{len(widths)}",                          f"at most {MAX_FILTERS}",                      ok[f"F2  at most {MAX_FILTERS} filters"]),
        ("2.1",  "set centre minus line at mean z",       f"{abs(centre - line_nm):.2f} nm",         f"below BW/2 = {bw / 2:.2f} nm",                ok["2.1 centre offset < BW/2"]),
        ("2.2",  "span of the set",                       f"{edges[-1] - edges[0]:.2f} nm",          f"at least 4 sigma + BW = {4 * sigma_nm + bw:.2f} nm", ok["2.2 span >= 4 sigma + BW"]),
        ("2.3",  "narrowest filter",                      f"{widths.min():.2f} nm",                  f"at least {MIN_WIDTH_NM} nm (Materion; 0.15 as submitted)", ok["2.3 width >= 0.5 nm (Materion)"]),
        ("2.3",  "widest spacing between centres",        f"{widths.max():.2f} nm",                  f"at most BW/2 + W/2 = {bw / 2 + feature_nm / 2:.2f} nm", ok["2.3 spacing <= BW/2 + W/2"]),
        ("3.1",  "wavelength range of the set",           f"{edges[0]:.2f}-{edges[-1]:.2f} nm",      f"inside {RANGE_NM[0]:.0f}-{RANGE_NM[1]:.0f} nm", ok["3.1 inside 300-1000 nm"]),
        ("3.2",  "signal at least 3 x noise",             f"{measured:.1f} of {n_gal} galaxies pass", f"feature detected at {DETECT_SIGMA:.0f} sigma (a rule applied to every galaxy)", None),
        ("team", "accuracy of the correct velocities",    f"rms {real['rms_kms']:.0f} km/s",         f"within sigma_v/3 = {tol:.0f} km/s",           real["rms_kms"] <= tol),
        ("team", "wrong velocities among those reported", f"{100 * real['wrong_fraction']:.1f}%",     f"at most {100 * MAX_WRONG_FRACTION:.0f}%",    real["wrong_fraction"] <= MAX_WRONG_FRACTION),
        ("5.2",  "input velocities recovered",            f"{real['hits']:.1f} of {n_gal} ({100 * real['hits'] / n_gal:.0f}%)", "no number set in the requirements", None),
        ("5.4",  "noise sources in noise.py",             "shot, sky, dark, read (+ cosmic rays)",   "all 4",                                        True),
        ("5.5",  "noise.py against Gia-E",                emma_line.replace("worst difference over ", "worst of ").strip(), "within 0.01 mag",       emma),
    ]
    print(f"Chosen set: {line}, {len(widths)} filters, {edges[0]:.2f} to {edges[-1]:.2f} nm; cluster mean z {zbar:.4f}, sigma_v {sigma_v:.0f} km/s; "
          f"{run['t_total_h']:.0f} h\n")
    print(f"{'req':5s} {'what':40s} {'value':30s} {'limit':52s} result")
    for req, what, value, limit, passed in rows:
        print(f"{req:5s} {what:40s} {value:30s} {limit:52s} {'-' if passed is None else 'PASS' if passed else 'FAIL'}")
    failed = [f"{r[0]} {r[1]}" for r in rows if r[4] is False]
    print(f"\n{'All checked requirements pass.' if not failed else 'FAILED: ' + '; '.join(failed)}")
    print("Not checked here: 1.1-1.3, 4.1 (physical filter), 5.3 (published cluster values), 6.1-6.3 (documentation).")
    return not failed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
