"""run_pool_cluster.py - design and test a filter set for a cluster whose members come from a survey pool (no MUSE data needed).
Run from the repo root:
    python3 -m Phase2_full_model.run_pool_cluster list                      clusters in the pool with enough members, with redshift and brightness
    python3 -m Phase2_full_model.run_pool_cluster 234                       design and test (Ca H+K) for one of them (the number is the redMaPPer ID)
    python3 -m Phase2_full_model.run_pool_cluster 234 --pool data/sdss_clusters_training.npz
    python3 -m Phase2_full_model.run_pool_cluster 20 --min 15               allow a cluster with fewer members (the z ~ 0.4 ones have 15 to 18)
    python3 -m Phase2_full_model.run_pool_cluster batch --min 15            every cluster with enough members, several at once
    python3 -m Phase2_full_model.run_pool_cluster summary                   one table and figure of every run so far
  every spectral feature instead of Ca H+K only (one design per feature; all processor cores are used):
    python3 -m Phase2_full_model.run_pool_cluster 4057 --lines all          one cluster (several names can be given)
    python3 -m Phase2_full_model.run_pool_cluster 4057 --lines "Ca H+K,OII" chosen features
    python3 -m Phase2_full_model.run_pool_cluster batch --min 15 --lines all    every cluster with enough members
    python3 -m Phase2_full_model.run_pool_cluster lines-summary             one table and figure of every --lines run so far
    python3 -m Phase2_full_model.run_pool_cluster bins                      the same runs galaxy by galaxy, in bins of each feature's own flux
                                                                      (all clusters together, and a grid of cluster x feature)
    python3 -m Phase2_full_model.run_pool_cluster bins 234 4057 A1758       the same for chosen clusters only
    python3 -m Phase2_full_model.run_pool_cluster compare                   ten panels, one per line, galaxies in bins of that line's flux: the 2 best
                                                                      clusters, the Bullet, and the 1,122 SDSS galaxies (after bins)
    python3 -m Phase2_full_model.run_pool_cluster compare A2034 A1758       the same with the clusters you name
  members from another file (the named merging clusters of export_desi_mergers.py), training still from the pool:
    python3 -m Phase2_full_model.run_pool_cluster list --members data/desi_mergers.npz
    python3 -m Phase2_full_model.run_pool_cluster batch --members data/desi_mergers.npz --lines all
  the same clusters with their galaxies made as faint as the Bullet's (is the Bullet's low result its brightness, or a fluke?):
    python3 -m Phase2_full_model.run_pool_cluster 234 4057 --brightness bullet --lines "Ca H+K"     each galaxy takes the brightness of the Bullet member of the same rank
    python3 -m Phase2_full_model.run_pool_cluster 4057 --brightness 1 --lines "Ca H+K"              one factor for all: median = 1x the Bullet members' median
  --jobs N sets how many run at once (default: number of cores minus one). Results do not depend on it.

Why: the MUSE atlas only has clusters at z 0.3 to 0.5, all with faint members. The pools made by export_desi_clusters.py and
export_sdss_clusters.py hold spectra of galaxies inside rich clusters at z 0.08 to 0.47, so the same procedure can be tried on
clusters at other redshifts and brightnesses.
How: the same steps as run_bullet.py.
  members   the pool galaxies of that cluster (within 1.5 Mpc and 3,000 km/s of it), with their own spectra, redshifts and brightness
  design    from the members' mean redshift and velocity spread
  training  the pool galaxies of every OTHER cluster, mixed to the members' share of emission-line galaxies, scaled to the
            members' brightness and placed at simulated redshifts; the cluster's own galaxies are never used for training
  test      the chosen set on the cluster's real members
Limits: the pool holds at most 30 galaxies per cluster, and only those the survey chose to observe (the brighter ones); their
brightness is the light in the survey's fibre (DESI 1.5 arcsec, SDSS 2-3 arcsec), not in GigaBIT's 3 arcsec aperture; the
velocity spread comes from at most 30 redshifts cut at 3,000 km/s.
Saves outputs/clusters/pool_<pool>_<id>_design.json."""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sim_package import config, spectra
from sim_package.filters import C_KMS, LINE_REST_NM, MIN_WIDTH_NM, edges_to_nm, check_requirements
from sim_package.spectra import (load_sdss, with_redshifts, build_templates, brightness, select, scaled_to, gaussian_redshifts,
                                 is_emitter, mix_population)
from sim_package.pipeline import prepare, run_pass, rescore, calibrate_ambiguity, wrong_fraction, MAX_WRONG_FRACTION, VERR_FRAC
from sim_package.optimizer import optimize_all
from Phase2_full_model.run_bullet import (LINES, N_LIST, VARY_WIDTHS, T_TOTAL_H, NOISE_CASE, N_TRAIN, N_DRAWS_TRAIN, TRAIN_SEED,
                                    N_DRAWS_FINAL, FINAL_SEED, N_FINAL)

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
POOL = os.path.join("data", "desi_clusters_training.npz")
MIN_MEMBERS = 20                           # fewer members than this is too few to test on
# ===================== END OF USER INPUTS =====================
OUT_DIR = os.path.join(config.REPO, "outputs", "clusters")
BULLET_MEDIAN = 0.478e-10                  # median brightness() of the Bullet's 48 MUSE members, for comparison only


# The spectra of a cluster file, and the cluster name of each galaxy.
def load_pool(path):
    data = np.load(os.path.join(config.REPO, path))
    if "cluster" not in data:
        sys.exit(f"{path} has no cluster names: use a pool made by export_desi_clusters.py or export_sdss_clusters.py")
    names = np.array([n[:-2] if n.endswith(".0") else n for n in data["cluster"].astype(str)])     # "234.0" -> "234"
    return load_sdss(os.path.join(config.REPO, path)), names


# Table of the clusters in a file that have enough members: members, redshift, velocity spread, emitters, brightness against the Bullet.
def candidates(path, min_members=MIN_MEMBERS):
    pool, names = load_pool(path)
    b = brightness(pool)
    rows = []
    for name in pd.unique(names):
        idx = np.flatnonzero(names == name)
        if len(idx) < min_members:
            continue
        z = pool.z[idx]
        rows.append(dict(cluster=name, members=len(idx), z=float(z.mean()), sigma_v_kms=float(C_KMS * z.std(ddof=1) / (1 + z.mean())),
                         emitters=int(is_emitter(select(pool, idx)).sum()), brightness_vs_bullet=float(np.median(b[idx]) / BULLET_MEDIAN)))
    return pd.DataFrame(rows).sort_values("z").reset_index(drop=True)


def at_brightness(members, level):
    """The same galaxies made fainter or brighter, to ask what a cluster would give if its members were as faint as another's.
    level "bullet": each galaxy takes the brightness of the Bullet MUSE member of the same rank (brightest to brightest, and
                    so on), so the cluster has the Bullet members' whole spread of brightness.
    level a number: every galaxy is scaled by one factor so that the median is that many times the Bullet members' median."""
    b = brightness(members)
    if str(level).lower() == "bullet":
        rank = (np.argsort(np.argsort(b)) + 0.5) / members.n
        target = np.quantile(brightness(spectra.load_bullet()), rank)
        label = "Bullet brightness"
    else:
        target = b * float(level) * BULLET_MEDIAN / np.median(b)
        label = f"median {float(level):g}x Bullet"
    out = scaled_to(members, target)
    out.name = f"{members.name}, {label}"
    return out, label


def members_and_others(name, path=POOL, min_members=MIN_MEMBERS, members_path=None, level=None):
    """members_only(...) with the members put at another brightness when level is given (see at_brightness)."""
    members, others, tag = members_only(name, path, min_members, members_path)
    if level is None:
        return members, others, tag, str(name)
    members, label = at_brightness(members, level)
    return members, others, tag + "_at_" + ("bullet" if str(level).lower() == "bullet" else f"{float(level):g}x") + "_brightness", f"{name} ({label})"


def members_only(name, path=POOL, min_members=MIN_MEMBERS, members_path=None):
    """The cluster's galaxies, the galaxies that may be used for training, and a short tag for file names.
    Without members_path both come from the pool: the cluster's own galaxies are the members and every other cluster's are the
    training candidates. With members_path (a file made by export_desi_mergers.py) the members come from that file, and the pool
    galaxies of the same cluster (by redMaPPer ID or by galaxy id) are left out of training."""
    pool, names = load_pool(path)
    ptag = os.path.splitext(os.path.basename(path))[0].replace("_clusters_training", "").replace("_training", "")
    if members_path is None:
        idx = np.flatnonzero(names == str(name))
        if len(idx) < min_members:
            sys.exit(f"cluster {name} has {len(idx)} galaxies in {path}; at least {min_members} are needed (--min N lowers this). Try: python3 -m Phase2_full_model.run_pool_cluster list")
        return select(pool, idx, f"cluster {name}"), select(pool, np.flatnonzero(names != str(name))), ptag
    own, own_names = load_pool(members_path)
    idx = np.flatnonzero(own_names == str(name))
    if len(idx) < min_members:
        sys.exit(f"{name} has {len(idx)} galaxies in {members_path}; at least {min_members} are needed (--min N lowers this)")
    members = select(own, idx, str(name))
    data = np.load(os.path.join(config.REPO, members_path))
    same = set(data["redmapper"].astype(str)[idx]) - {"", "nan"} if "redmapper" in data else set()
    taken = set(members.ids)
    keep = np.array([n not in same and g not in taken for n, g in zip(names, pool.ids)])
    return members, select(pool, np.flatnonzero(keep)), os.path.splitext(os.path.basename(members_path))[0] + "_vs_" + ptag


def design(members, others, lines, template_from="library", say=print, fixed_edges_nm=None):
    """Design filters from training galaxies and test the best sets on the members: the steps shared by every mode.
    template_from "library": each feature's template is the median of the training library (the standard procedure).
    template_from "emitters": the template is the median of the emission-line galaxies among the training candidates. This is
        needed for emission lines, because the median of a library that is mostly galaxies without lines has no line in it.
        The training galaxies and the reliability threshold are the same mixed library either way.
    fixed_edges_nm: grade this one filter set (edges in nm) instead of searching; everything else is the same, so a set that
        came from an earlier search gets exactly the numbers it got then.
    Returns (rows of the tested sets, facts about the run)."""
    zbar, sigma_z = members.zbar, members.sigma_z
    target = brightness(members)
    rng = np.random.default_rng(TRAIN_SEED)
    fraction = float(is_emitter(members).mean())
    library = mix_population(others, fraction, rng)
    lib_half, test_half = np.arange(library.n) % 2, np.arange(members.n) % 2
    source = library
    if template_from == "emitters":
        position = {g: i for i, g in enumerate(others.ids)}
        lib_half = np.array([position[g] for g in library.ids]) % 2          # halves by position among the training candidates
        e = np.flatnonzero(is_emitter(others))
        e0, e1 = e[e % 2 == 0], e[e % 2 == 1]
        m = min(len(e0), len(e1))
        source = select(others, np.column_stack([e0[:m], e1[:m]]).ravel())   # even places hold half 0, odd places half 1, as build_templates expects
    training = []
    for _ in range(N_TRAIN):
        index = rng.choice(library.n, size=members.n, replace=library.n < members.n)
        sample = scaled_to(select(library, index), rng.permutation(target))
        training.append((with_redshifts(sample, gaussian_redshifts(members.n, zbar, sigma_z, rng)), lib_half[index]))
    used, templates = [], {}
    for line in lines:
        try:
            if source.n < 2:
                raise ValueError("no emission-line galaxies to make a template from")
            templates[line] = build_templates(source, line)[0]
            used.append(line)
        except ValueError as e:
            say(f"  {line}: skipped ({e})")
    facts = dict(library_n=library.n, emitter_fraction=fraction, lines=used, template_n=source.n, sets_scored=0, seconds=0.0)
    if not used:
        return [], facts

    # Cost and ambiguity threshold of one filter set, from all the training clusters.
    def train(edges_z, line):
        prep = prepare(edges_to_nm(edges_z, line), templates[line], zbar, sigma_z)
        passes = [run_pass(c, prep, half, T_TOTAL_H, NOISE_CASE, N_DRAWS_TRAIN, seed=k) for k, (c, half) in enumerate(training)]
        threshold = calibrate_ambiguity(passes)
        return float(np.mean([rescore(p, threshold)["cost"] for p in passes])), threshold

    t0 = time.time()
    if fixed_edges_nm is not None:
        e = np.asarray(fixed_edges_nm, float) / LINE_REST_NM[used[0]] - 1.0
        results = [dict(line=used[0], n=len(e) - 1, edges_z=e, passes=0)]
    else:
        results = optimize_all(lambda e, line: train(e, line)[0], used, N_LIST, zbar, sigma_z, lambda line: MIN_WIDTH_NM / LINE_REST_NM[line], vary_widths=VARY_WIDTHS)
    facts.update(sets_scored=int(sum(r["passes"] for r in results)), seconds=time.time() - t0)
    rows = []
    for r in results[:N_FINAL]:
        edges_nm = edges_to_nm(r["edges_z"], r["line"])
        threshold = train(r["edges_z"], r["line"])[1]
        res = run_pass(members, prepare(edges_nm, templates[r["line"]], zbar, sigma_z), test_half, T_TOTAL_H, NOISE_CASE, N_DRAWS_FINAL,
                       seed=FINAL_SEED, ambiguity_dchi2=threshold)
        s, wf = res["score"], float(wrong_fraction([res], threshold))
        failed = [k[:3].strip() for k, ok in check_requirements(edges_nm, r["line"], zbar, sigma_z).items() if not ok]
        rows.append(dict(line=r["line"], n=int(r["n"]), edges_nm=[float(x) for x in edges_nm], cost=s["cost"], correct=s["n_hit"], wrong=s["n_wrong"],
                         rms_kms=s["rms_kms"], wrong_fraction=wf, ambiguity_dchi2=threshold, reliable=bool(wf <= MAX_WRONG_FRACTION),
                         requirements_failed=failed, p_hit=[float(x) for x in s["p_hit"]]))
        if fixed_edges_nm is not None:                                        # galaxy-by-galaxy detail, for the bins
            rows[-1]["p_measured"] = [float(x) for x in res["measured"].mean(axis=0)]
    return rows, facts


def choose(rows):
    """The lowest-cost tested set that keeps wrong velocities within the limit and passes every filter requirement; if none
    does, the lowest-cost set within the limit; if none, the lowest-cost set. Returns (set, True if both rules are met)."""
    reliable = [x for x in rows if x["reliable"]]
    complete = [x for x in reliable if not x["requirements_failed"]]
    return min(complete or reliable or rows, key=lambda x: x["cost"]), bool(complete)


# Design a filter set for one cluster, test it on the cluster's members, print the result and save it.
def run(name, path=POOL, min_members=MIN_MEMBERS, members_path=None, level=None):
    members, others, tag, label = members_and_others(name, path, min_members, members_path, level)
    zbar, sigma_v, tol_kms = members.zbar, members.sigma_v, VERR_FRAC * members.sigma_v
    target, fraction = brightness(members), float(is_emitter(members).mean())
    print(f"\n=== {members.name} ({tag.split('_')[0].upper()} spectra) ===")
    print(f"members : {members.n} galaxies, mean z {zbar:.4f}, sigma_v {sigma_v:.0f} km/s; {int(is_emitter(members).sum())} emitters; "
          f"median brightness {np.median(target) / BULLET_MEDIAN:.1f}x the Bullet members'")
    print(f"design  : from the members' values; correct = within sigma_v/3 = {tol_kms:.0f} km/s; wrong at most {100 * MAX_WRONG_FRACTION:.0f}% of measured")
    rows, facts = design(members, others, LINES)
    print(f"training: {facts['library_n']} pool galaxies from the other clusters (emitter fraction {fraction:.2f}); lines {LINES}, filter counts {N_LIST}, {T_TOTAL_H:.0f} h")
    if not rows:
        sys.exit("no feature could be designed for")
    print(f"          {facts['lines'][0]} observed at {LINE_REST_NM[facts['lines'][0]] * (1 + zbar):.1f} nm")
    print(f"optimizer: {facts['sets_scored']} filter sets scored in {facts['seconds']:.0f} s")
    print(f"\nBest {len(rows)} tested on the cluster's real members ({N_DRAWS_FINAL} noise draws):")
    print(f"  {'line':7s} {'n':>2s} {'correct':>7s} {'wrong %':>7s} {'rms km/s':>8s}  requirements")
    for x in rows:
        print(f"  {x['line']:7s} {x['n']:2d} {x['correct']:7.1f} {100 * x['wrong_fraction']:6.1f}% {x['rms_kms']:8.0f}  "
              f"{'all pass' if not x['requirements_failed'] else 'FAILS ' + ', '.join(x['requirements_failed'])}")
    chosen, complete = choose(rows)
    e = np.array(chosen["edges_nm"])
    print(f"\nChosen: {chosen['line']}, {chosen['n']} filters, {e[0]:.2f} to {e[-1]:.2f} nm")
    print(f"        {chosen['correct']:.1f} of {members.n} measured correctly ({100 * chosen['correct'] / members.n:.0f}%), {100 * chosen['wrong_fraction']:.1f}% of measured wrong, "
          f"rms error {chosen['rms_kms']:.0f} km/s" + ("" if complete else "   NOTE: no tested set meets both the reliability rule and every filter requirement"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = dict(cluster=label, pool=path, n_members=members.n, z=zbar, sigma_v=sigma_v, tol_kms=tol_kms, emitter_fraction=fraction,
               median_brightness_vs_bullet=float(np.median(target) / BULLET_MEDIAN), t_total_h=T_TOTAL_H, candidates=rows, chosen=chosen,
               all_requirements_met=bool(complete))
    if members_path:
        out["members_file"] = members_path
    path_out = os.path.join(OUT_DIR, f"pool_{tag}_{name}_design.json")
    with open(path_out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved {path_out}")
    return out


# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
ALL_LINES = ["OII", "Ca H+K", "G band", "Hbeta", "OIII", "Mg b", "Na D", "Halpha", "NII", "SII"]
# ===================== END OF USER INPUTS =====================
# Where each feature's template comes from (see design()). Absorption features use the standard procedure. The forbidden lines
# only exist in emission. The Balmer lines are tried both ways: in absorption (old galaxies) and in emission (star-forming ones).
LINE_TEMPLATES = {"OII": ["emitters"], "OIII": ["emitters"], "NII": ["emitters"], "SII": ["emitters"], "Halpha": ["library", "emitters"],
                  "Hbeta": ["library", "emitters"], "Ca H+K": ["library"], "G band": ["library"], "Mg b": ["library"], "Na D": ["library"]}


def feature_job(job):
    """One cluster, one feature, one template choice: the full design (scan, then Nelder-Mead) and the test on the members.
    Runs in its own process. Returns one table row."""
    name, path, min_members, members_path, line, template_from, level = job
    from sim_package.flux import throughput_at
    members, others, tag, label = members_and_others(name, path, min_members, members_path, level)
    emit = is_emitter(members)
    lam = LINE_REST_NM[line] * (1 + members.zbar)
    row = dict(cluster=str(name), label=label, tag=tag, z=members.zbar, sigma_v=members.sigma_v, n_members=members.n, n_emitters=int(emit.sum()),
               median_brightness_vs_bullet=float(np.median(brightness(members)) / BULLET_MEDIAN), line=line, template_from=template_from,
               observed_nm=lam, throughput=float(throughput_at(np.array([lam]))[0]) if config.WAVELENGTH_MIN_NM <= lam <= config.WAVELENGTH_MAX_NM else 0.0)
    if not config.WAVELENGTH_MIN_NM <= lam <= config.WAVELENGTH_MAX_NM:
        return dict(row, reason=f"outside GigaBIT's {config.WAVELENGTH_MIN_NM} to {config.WAVELENGTH_MAX_NM} nm")
    if template_from == "emitters" and not emit.any():
        return dict(row, reason="no member has emission lines")
    notes = []
    rows, facts = design(members, others, [line], template_from, say=notes.append)
    if not rows:
        return dict(row, reason=notes[0].split("(", 1)[-1].rstrip(")")[:90] if notes else "no filter set allowed")
    c, complete = choose(rows)
    p = np.array(c["p_hit"])
    return dict(row, n_filters=c["n"], correct=c["correct"], correct_pct=100 * c["correct"] / members.n,
                emitters_pct=100 * p[emit].mean() if emit.any() else float("nan"), others_pct=100 * p[~emit].mean() if (~emit).any() else float("nan"),
                wrong_pct=100 * c["wrong_fraction"], rms_kms=c["rms_kms"], reliable=c["reliable"], all_requirements=complete, edges_nm=c["edges_nm"],
                sets_scored=facts["sets_scored"], seconds=facts["seconds"])


# Feature name for tables and figures; Halpha and Hbeta are marked emission or absorption.
def feature_label(line, template_from):
    return line + ((" (emission)" if template_from == "emitters" else " (absorption)") if line in ("Halpha", "Hbeta") else "")


def quiet_worker():
    """Worker processes leave Ctrl-C to the main process, which then stops them."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def save_lines(name, rows, path, members_path, announce=True):
    """Print one cluster's table of features and save it. Features of an earlier run that were not redone are kept."""
    rows = sorted(rows, key=lambda r: (r["observed_nm"], r["template_from"]))
    head = rows[0]
    out = os.path.join(OUT_DIR, f"pool_{head['tag']}_{name}_lines.json")
    if os.path.exists(out):
        with open(out) as f:
            rows += [r for r in json.load(f)["rows"] if (r["line"], r["template_from"]) not in {(x["line"], x["template_from"]) for x in rows}]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "w") as f:
        json.dump(dict(cluster=head["label"], pool=path, members_file=members_path, n_members=head["n_members"], n_emitters=head["n_emitters"], z=head["z"],
                       sigma_v=head["sigma_v"], median_brightness_vs_bullet=head["median_brightness_vs_bullet"], rows=rows), f, indent=1)
    if not announce:
        return
    print(f"\n=== {head['label']} ({head['tag'].split('_')[0].upper()} spectra): every feature ===")
    print(f"members: {head['n_members']} ({head['n_emitters']} with emission lines), mean z {head['z']:.4f}, sigma_v {head['sigma_v']:.0f} km/s, "
          f"median brightness {head['median_brightness_vs_bullet']:.1f}x the Bullet members'")
    print(f"  {'feature':20s} {'at nm':>6s} {'thru':>5s} {'filters':>7s} {'correct':>8s} {'of emitters':>11s} {'of others':>9s} {'wrong':>6s} {'rms':>5s}")
    for r in rows:
        start = f"  {feature_label(r['line'], r['template_from']):20s} {r['observed_nm']:6.0f} {100 * r['throughput']:4.0f}%"
        if "reason" in r:
            print(f"{start}   not possible: {r['reason']}")
        else:
            print(f"{start} {r['n_filters']:7d} {r['correct_pct']:7.0f}% {r['emitters_pct']:10.0f}% {r['others_pct']:8.0f}% {r['wrong_pct']:5.1f}% {r['rms_kms']:5.0f}"
                  + ("" if r["reliable"] else "  (over the 10% limit)") + ("" if r["all_requirements"] or not r["reliable"] else "  (fails a filter requirement)"))
    ok = [r for r in rows if r.get("reliable")]
    if ok:
        best = max(ok, key=lambda r: r["correct_pct"])
        print(f"best feature within the 10% limit: {feature_label(best['line'], best['template_from'])} ({best['correct_pct']:.0f}% of members, {best['wrong_pct']:.1f}% wrong)")
    else:
        print("no feature keeps wrong velocities within the 10% limit")
    print(f"saved {out}")


def run_lines(names, path=POOL, min_members=MIN_MEMBERS, lines=None, jobs=None, members_path=None, level=None):
    """Every feature for every cluster in names, as many at once as there are processor cores. Each (cluster, feature) is an
    independent job with fixed random seeds, so the numbers do not depend on how many run at once. Clusters with the fewest
    galaxies go first (they are the quickest), and each cluster is saved as soon as its last feature is done, so stopping with
    Ctrl-C keeps everything finished so far."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from Phase2_full_model import run_pool_cluster as module                        # so the worker processes can import the job by name
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                                         # one thread per process: the processes are the parallelism
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    names = [str(n) for n in names]
    sizes = pd.Series(load_pool(members_path or path)[1]).value_counts().to_dict()
    names = sorted(names, key=lambda n: sizes.get(n, 0))
    todo = [(name, path, min_members, members_path, line, tf, level) for name in names for line in (lines or ALL_LINES) for tf in LINE_TEMPLATES.get(line, ["library"])]
    per_cluster = len(todo) // max(1, len(names))
    print(f"{len(todo)} designs ({len(names)} clusters x features), {jobs} at a time; filter counts {N_LIST}, {T_TOTAL_H:.0f} h; full optimizer for each")
    print(f"galaxies per cluster: " + ", ".join(f"{n} {sizes.get(n, '?')}" for n in names) + ". A line is printed as each design finishes; "
          "time per design grows with the number of galaxies. Ctrl-C stops and keeps what is finished.", flush=True)
    t0, done, saved = time.time(), [], set()
    ex = ProcessPoolExecutor(max_workers=jobs, initializer=module.quiet_worker)
    try:
        for k, fut in enumerate(as_completed([ex.submit(module.feature_job, j) for j in todo])):
            r = fut.result()
            done.append(r)
            what = r["reason"] if "reason" in r else f"{r['correct_pct']:.0f}% correct, {r['wrong_pct']:.1f}% wrong"
            print(f"  [{time.time() - t0:5.0f} s] {k + 1:3d}/{len(todo)}  {r['cluster']:>8s}  {feature_label(r['line'], r['template_from']):20s} {what}", flush=True)
            rows = [x for x in done if x["cluster"] == r["cluster"]]
            if len(rows) == per_cluster:                                      # this cluster is complete: keep it now
                save_lines(r["cluster"], rows, path, members_path, announce=False)
                saved.add(r["cluster"])
    except KeyboardInterrupt:
        for proc in list(getattr(ex, "_processes", {}).values()):
            proc.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
        for name in names:
            rows = [x for x in done if x["cluster"] == name]
            if rows and name not in saved:
                save_lines(name, rows, path, members_path, announce=False)
        sys.exit(f"\nstopped after {len(done)} of {len(todo)} designs. Everything finished is saved; run the same command again for the rest "
                 "(finished clusters are redone too), or  python3 -m Phase2_full_model.run_pool_cluster lines-summary  to see what there is.")
    ex.shutdown()
    for name in names:
        save_lines(name, [x for x in done if x["cluster"] == name], path, members_path)
    print(f"\nall done in {time.time() - t0:.0f} s")


# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
FLUX_BIN_EDGES = [0, 20, 50, 100, 200, 300]     # |line flux| in 1e-17 erg/s/cm^2: the bin edges of data/cahk_flux_bins.csv (Kate's)
# ===================== END OF USER INPUTS =====================


def line_flux_1e17(cluster, line):
    """Flux of the feature in each galaxy [1e-17 erg/s/cm^2, observed; negative = absorption, positive = emission; NaN if not
    covered] = rest equivalent width x (1 + z) x continuum under the feature. For Ca H+K on the SDSS training galaxies this
    reproduces the fluxes in data/cahk_flux_bins.csv to 0.2% (checked Dec 19)."""
    from sim_package.spectra import feature_ew, split_line, CONTINUUM_WINDOWS_NM
    (b0, b1), (r0, r1) = CONTINUUM_WINDOWS_NM[line]
    ew_nm = feature_ew(cluster, line)                                         # nm, rest, > 0 = absorption
    out = np.full(cluster.n, np.nan)
    for i, (wave, flux) in enumerate(cluster.rest):
        if not np.isfinite(ew_nm[i]):
            continue
        near = (wave > b0 - 1) & (wave < r1 + 1)
        continuum = split_line(wave[near], flux[near], line)[0]
        level = np.mean(continuum[(wave[near] >= b1) & (wave[near] <= r0)])   # W/m^2/m
        out[i] = -ew_nm[i] * 10.0 * (1 + cluster.z[i]) * level * 1e-7 / 1e-17  # nm -> A; W/m^2/m -> erg/s/cm^2/A
    return out


def flux_bin(f):
    """Name of the flux bin, in the style of data/cahk_flux_bins.csv ('abs 50-100', 'em 0-20', 'none')."""
    if not np.isfinite(f) or f == 0:
        return "none"
    kind, a = ("em", f) if f > 0 else ("abs", -f)
    for lo, hi in zip(FLUX_BIN_EDGES[:-1], FLUX_BIN_EDGES[1:]):
        if a < hi:
            return f"{kind} {lo}-{hi}"
    return f"{kind} {FLUX_BIN_EDGES[-1]}+"


FLUX_BIN_ORDER = ([f"em {FLUX_BIN_EDGES[-1]}+"] + [f"em {lo}-{hi}" for lo, hi in zip(FLUX_BIN_EDGES[:-1], FLUX_BIN_EDGES[1:])][::-1] + ["none"]
                  + [f"abs {lo}-{hi}" for lo, hi in zip(FLUX_BIN_EDGES[:-1], FLUX_BIN_EDGES[1:])] + [f"abs {FLUX_BIN_EDGES[-1]}+"])


def grade_job(job):
    """One saved design (cluster, feature): grade its filter set again on the members and return, for every member, the chance
    of a correct velocity and the feature's flux. Runs in its own process."""
    name, path, min_members, members_path, row = job
    members, others, tag, label = members_and_others(name, path, min_members, members_path)
    rows, _ = design(members, others, [row["line"]], row["template_from"], say=lambda *a: None, fixed_edges_nm=row["edges_nm"])
    r = rows[0]
    centre = LINE_REST_NM[row["line"]] * (1 + members.z)                      # where each galaxy's line falls [nm]
    return dict(cluster=str(name), line=row["line"], template_from=row["template_from"], feature=feature_label(row["line"], row["template_from"]),
                p_hit=r["p_hit"], flux=[float(x) for x in line_flux_1e17(members, row["line"])], emitter=[bool(x) for x in is_emitter(members)],
                p_measured=r["p_measured"], v_sigma=[float(x) for x in (members.z - members.zbar) / members.sigma_z],
                in_filters=[bool(x) for x in (centre >= row["edges_nm"][0]) & (centre <= row["edges_nm"][-1])],
                correct_pct=100 * r["correct"] / members.n, saved_correct_pct=row["correct_pct"], reliable=bool(row["reliable"]))


def bins(jobs=None, show=True, only=None):
    """Every (cluster, feature) design saved by --lines, graded galaxy by galaxy and put in bins of that feature's own flux:
    of the galaxies with this much of the line, what share gets a correct velocity? Each cluster has ONE filter set per feature,
    designed for all its galaxies; the bins only sort the galaxies afterwards. only: a list of cluster names, or None for all.
    Saves in outputs/clusters/: pool_lines_flux_bins.png and .csv (all clusters together, one panel per feature) and
    pool_lines_flux_bins_by_cluster.png and .csv (one panel per cluster and feature)."""
    import glob
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from Phase2_full_model import run_pool_cluster as module
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    todo, n_members = [], {}
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "pool_*_lines.json"))):
        if "_brightness_" in os.path.basename(f):                             # runs at another cluster's brightness are left out
            continue
        with open(f) as fh:
            d = json.load(fh)
        if only and d["cluster"] not in only:
            continue
        n_members[d["cluster"]] = d["n_members"]
        z_of = locals().setdefault("z_of", {}); z_of[d["cluster"]] = d["z"]
        todo += [(d["cluster"], d["pool"], 1, d.get("members_file"), r) for r in d["rows"] if "edges_nm" in r]
    if not todo:
        sys.exit("no --lines runs yet")
    print(f"{len(todo)} saved designs in {len(n_members)} clusters to grade galaxy by galaxy, {jobs} at a time (a minute or two)", flush=True)
    t0, got = time.time(), []
    ex = ProcessPoolExecutor(max_workers=jobs, initializer=module.quiet_worker)
    try:
        for k, fut in enumerate(as_completed([ex.submit(module.grade_job, j) for j in todo])):
            got.append(fut.result())
            if (k + 1) % 20 == 0 or k + 1 == len(todo):
                print(f"  [{time.time() - t0:4.0f} s] {k + 1}/{len(todo)}", flush=True)
    except KeyboardInterrupt:
        for proc in list(getattr(ex, "_processes", {}).values()):
            proc.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit("\nstopped: nothing saved")
    ex.shutdown()
    worst = max(abs(g["correct_pct"] - g["saved_correct_pct"]) for g in got)
    print(f"check: the re-graded share of members matches the saved one for every design (largest difference {worst:.2g} percentage points)")
    rows = []
    for g in got:
        for p, f, e, m, v, inside in zip(g["p_hit"], g["flux"], g["emitter"], g["p_measured"], g["v_sigma"], g["in_filters"]):
            why = ("measured correctly" if p >= 0.5 else "its line falls outside the filter set" if not inside
                   else "given a velocity, but a wrong one" if m - p >= 0.5 else "no velocity given (not detected, not precise enough, or ambiguous)")
            rows.append(dict(cluster=g["cluster"], feature=g["feature"], line=g["line"], template_from=g["template_from"], flux_1e17=f, bin=flux_bin(f),
                             emitter=e, p_correct=p, p_given_a_velocity=m, velocity_in_sigma=v, line_inside_filters=inside, outcome=why,
                             design_within_limit=g["reliable"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT_DIR, "pool_lines_flux_bins_galaxies.csv"), index=False)
    feats = list(dict.fromkeys(t.assign(rest=t["line"].map(LINE_REST_NM)).sort_values(["rest", "template_from"], ascending=[True, False])["feature"]))
    table = (t.groupby(["feature", "bin"]).agg(galaxies=("p_correct", "size"), correct_pct=("p_correct", lambda x: 100 * x.mean()),
                                               median_flux_1e17=("flux_1e17", "median")).reset_index())
    table["feature"] = pd.Categorical(table["feature"], feats); table["bin"] = pd.Categorical(table["bin"], FLUX_BIN_ORDER)
    table = table.sort_values(["feature", "bin"]).reset_index(drop=True)
    table.to_csv(os.path.join(OUT_DIR, "pool_lines_flux_bins.csv"), index=False)
    used_bins = [b for b in FLUX_BIN_ORDER if (table["bin"] == b).any()]
    print(f"\nshare of galaxies measured correctly [%] by the flux of the feature the filters were designed for (number of galaxies in brackets)")
    print(f"{len(n_members)} clusters together, each at its own brightness, {T_TOTAL_H:.0f} h; flux in 1e-17 erg/s/cm^2; em = emission, abs = absorption")
    print(f"{'feature':20s} " + " ".join(f"{b:>13s}" for b in used_bins))
    for feat in feats:
        cells = []
        for b in used_bins:
            x = table[(table["feature"] == feat) & (table["bin"] == b)]
            cells.append(f"{x['correct_pct'].iloc[0]:3.0f} ({int(x['galaxies'].iloc[0])})" if len(x) else "-")
        print(f"{feat:20s} " + " ".join(f"{c:>13s}" for c in cells))

    # galaxies with more of the line than others that were measured, yet not measured themselves: why?
    missed = []
    for (c, feat), grp in t.groupby(["cluster", "feature"]):
        for sign in (1, -1):
            side = grp[np.sign(grp["flux_1e17"]) == sign]
            got_it = side[side["p_correct"] >= 0.9]
            if not len(got_it):
                continue
            floor = np.abs(got_it["flux_1e17"]).min()                         # weakest line that was still measured
            missed.append(side[(np.abs(side["flux_1e17"]) > floor) & (side["p_correct"] < 0.5)])
    missed = pd.concat(missed) if missed else t.iloc[:0]
    missed.to_csv(os.path.join(OUT_DIR, "pool_lines_flux_bins_missed.csv"), index=False)
    print(f"\nGalaxies not measured although a galaxy of the same cluster with LESS of the line was (at least 90% of the time): {len(missed)} of {len(t)} galaxy-feature pairs")
    if len(missed):
        counts = missed["outcome"].value_counts()
        for what, k in counts.items():
            print(f"  {k:4d}  {what}")
        emit = missed[missed["outcome"] != "its line falls outside the filter set"]
        print(f"  of those inside the filters, {int(emit['emitter'].sum())} of {len(emit)} are emission-line galaxies; the list is in pool_lines_flux_bins_missed.csv")

    import matplotlib.pyplot as plt
    ink, soft, bar = "#191919", "#666666", "#257de0"
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 2.9 * nrow), sharey=True, squeeze=False)
    for ax, feat in zip(axes.ravel(), feats):
        sub = table[(table["feature"] == feat) & (table["galaxies"] > 0)]
        x = np.arange(len(sub))
        ax.bar(x, sub["correct_pct"], 0.7, color=bar, zorder=3)
        for xi, (v, n) in enumerate(zip(sub["correct_pct"], sub["galaxies"])):
            ax.text(xi, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=ink)
            ax.text(xi, -0.02, f"n={int(n)}", ha="center", va="top", fontsize=6.5, color=soft, transform=ax.get_xaxis_transform())
        ax.set_xticks(x, [str(b).replace(" ", "\n") for b in sub["bin"]], fontsize=7)
        ax.tick_params(axis="x", length=0, pad=11, colors=soft); ax.tick_params(axis="y", colors=soft, labelsize=8)
        ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b3b3b3")
        ax.set_title(feat, fontsize=10, color=ink, loc="left")
    for ax in axes.ravel()[len(feats):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("measured correctly [%]", fontsize=9, color=ink)
    fig.suptitle(f"Galaxies measured correctly, by the flux of the feature the filters were designed for "
                 f"({len(n_members)} clusters, {int(sum(n_members.values()))} galaxies, {T_TOTAL_H:.0f} h)\n"
                 r"bins of line flux [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$]: em = emission, abs = absorption; n = galaxies in the bin", fontsize=11, color=ink, x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(OUT_DIR, "pool_lines_flux_bins.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nsaved {out}, pool_lines_flux_bins.csv (the table) and pool_lines_flux_bins_galaxies.csv (one row per galaxy and feature)")

    # one panel per cluster (rows, by redshift) and feature (columns); the same bins in the same places in every panel
    order = sorted(n_members, key=lambda c: z_of[c])
    per = (t.groupby(["cluster", "feature", "bin"]).agg(galaxies=("p_correct", "size"), correct_pct=("p_correct", lambda x: 100 * x.mean()),
                                                          median_flux_1e17=("flux_1e17", "median")).reset_index())
    per["z"] = per["cluster"].map(z_of)
    per.sort_values(["z", "feature", "bin"]).to_csv(os.path.join(OUT_DIR, "pool_lines_flux_bins_by_cluster.csv"), index=False)
    place = {b: k for k, b in enumerate(used_bins)}
    colour = {"em": "#f47230", "abs": "#257de0", "non": "#999999"}
    fig2, axes2 = plt.subplots(len(order), len(feats), figsize=(2.15 * len(feats), 1.45 * len(order) + 1.2), sharex=True, sharey=True, squeeze=False)
    for i, c in enumerate(order):
        for j, feat in enumerate(feats):
            ax = axes2[i, j]
            sub = per[(per["cluster"] == c) & (per["feature"] == feat)]
            for _, r in sub.iterrows():
                ax.bar(place[r["bin"]], r["correct_pct"], 0.75, color=colour[str(r["bin"])[:3].strip()], zorder=3)
                ax.text(place[r["bin"]], r["correct_pct"] + 3, f"{int(r['galaxies'])}", ha="center", va="bottom", fontsize=5.5, color=soft)
            if not len(sub):
                ax.text(0.5, 0.5, "no design", transform=ax.transAxes, ha="center", va="center", fontsize=7, color=soft)
            ax.set_ylim(0, 125); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.6, len(used_bins) - 0.4)
            ax.set_xticks(range(len(used_bins)), [str(b).replace("em ", "e").replace("abs ", "a") for b in used_bins], fontsize=5.5, rotation=90)
            ax.tick_params(axis="x", length=0, colors=soft); ax.tick_params(axis="y", colors=soft, labelsize=6.5, length=0)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#b3b3b3")
            if i == 0:
                ax.set_title(feat, fontsize=8.5, color=ink)
            if j == 0:
                ax.set_ylabel(f"{c}\nz {z_of[c]:.2f}\n{n_members[c]} gal.", fontsize=7.5, color=ink, rotation=0, ha="right", va="center", labelpad=6)
    from matplotlib.patches import Patch
    fig2.tight_layout()
    top = axes2[0, 0].get_position().y1 + 0.42 / fig2.get_figheight()        # 0.42 inch above the top row: clear of the column titles
    fig2.legend(handles=[Patch(color=colour["em"], label="line in emission (e): strongest at the left"),
                         Patch(color=colour["abs"], label="line in absorption (a): strongest at the right")],
                loc="lower right", bbox_to_anchor=(0.995, top), ncol=2, frameon=False, fontsize=8)
    fig2.text(0.01, top, f"Galaxies measured correctly [%] in each cluster, by the flux of the feature the filters were designed for ({T_TOTAL_H:.0f} h)\n"
              r"bars: bins of line flux [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$]; small number above a bar = galaxies in that bin; rows in order of redshift",
              fontsize=10, color=ink, ha="left", va="bottom")
    out2 = os.path.join(OUT_DIR, "pool_lines_flux_bins_by_cluster.png")
    fig2.savefig(out2, dpi=130, bbox_inches="tight")
    print(f"saved {out2} and pool_lines_flux_bins_by_cluster.csv (one panel / row per cluster and feature)")
    if show:
        plt.show()


def chosen_set():
    """Line, edges [nm] and ambiguity threshold of the filter set run_bullet.py chose."""
    from Phase2_full_model.run_bullet import TRAIN_ON
    chosen_csv = os.path.join(config.REPO, "outputs", "chosen_filter_set.csv")
    run_json = os.path.join(config.REPO, "outputs", f"bullet_run_trained_on_{TRAIN_ON}.json")
    chosen = pd.read_csv(chosen_csv)
    line = chosen["line"].iloc[0]
    edges = np.append(chosen["lower_edge_nm"].to_numpy(float), chosen["upper_edge_nm"].iloc[-1])
    with open(run_json) as f:
        run = json.load(f)
    for r in run["results"]:
        if (r["line"] == line and r["real"] is not None and len(r["edges_nm"]) == len(edges)
                and np.allclose(r["edges_nm"], edges, atol=0.01)):
            return line, edges, r["real"]["ambiguity_dchi2"]
    raise RuntimeError(f"the chosen set in {chosen_csv} is not in {run_json}: rerun run_bullet.py so the two match")


def bullet_and_sdss():
    """The Bullet's chosen filter set (run_bullet.py) graded galaxy by galaxy on two samples, with every line's flux per galaxy:
    'Bullet'  the 48 MUSE members, as in run_bullet.py's final test;
    'SDSS'    the 1,122 SDSS field galaxies of data/sdss_training.npz at their own brightness, placed at Bullet-like redshifts,
    Returns a table with one row per galaxy: sample, p_correct, and flux_<line> for every line."""
    from sim_package.spectra import load_bullet
    from Phase2_full_model.run_bullet import EMITTER_FRACTION
    N_DRAWS_TEST, TEST_SEED = N_DRAWS_FINAL, FINAL_SEED               # the same draws and seed as run_bullet.py's final test
    bullet = load_bullet()
    zbar, sigma_z = bullet.zbar, bullet.sigma_z
    line, edges, threshold = chosen_set()
    sdss = load_sdss()
    rng = np.random.default_rng(TRAIN_SEED)                                   # the same templates as run_bullet.py
    fraction = float(is_emitter(bullet).mean()) if EMITTER_FRACTION is None else float(EMITTER_FRACTION)
    templates = build_templates(mix_population(sdss, fraction, rng), line)[0]
    prep = prepare(edges, templates, zbar, sigma_z)
    out = []
    r = run_pass(bullet, prep, np.arange(bullet.n) % 2, T_TOTAL_H, NOISE_CASE, N_DRAWS_FINAL, seed=FINAL_SEED, ambiguity_dchi2=threshold)
    out.append(("Bullet", bullet, (r["measured"] & (np.abs(r["dv"]) <= r["tol_kms"])).mean(axis=0)))
    rng = np.random.default_rng(TEST_SEED)
    observed = with_redshifts(sdss, gaussian_redshifts(sdss.n, zbar, sigma_z, rng))
    r = run_pass(observed, prep, np.arange(sdss.n) % 2, T_TOTAL_H, NOISE_CASE, N_DRAWS_TEST, seed=TEST_SEED, ambiguity_dchi2=threshold)
    out.append(("SDSS", sdss, (r["measured"] & (np.abs(r["dv"]) <= r["tol_kms"])).mean(axis=0)))
    tables = []
    for name, sample, p in out:
        d = {"sample": name, "p_correct": p}
        for l in ALL_LINES:
            d[f"flux_{l}"] = line_flux_1e17(sample, l)
        tables.append(pd.DataFrame(d))
        print(f"  {name}: {sample.n} galaxies through the Bullet's {line} set ({len(edges) - 1} filters, {edges[0]:.2f} to {edges[-1]:.2f} nm): "
              f"{p.sum():.1f} measured correctly ({100 * p.mean():.1f}%)")
    return pd.concat(tables, ignore_index=True), line, len(edges) - 1


LINE_NAMES = {"OII": "[O II]", "OIII": "[O III]", "NII": "[N II]", "SII": "[S II]", "Halpha": "H\u03b1", "Hbeta": "H\u03b2",
              "Ca H+K": "Ca H+K", "G band": "G Band", "Mg b": "Mg b", "Na D": "Na D"}     # how each line is written in figure titles


def compare(names=None, n=2, show=True):
    """One figure, ten panels (one per line). In each panel the galaxies are sorted into bins by how much of THAT line they
    have, and every bin has one bar per series:
      - the n best-performing clusters (or the clusters named), each through its own filter set for the best feature;
      - the Bullet's 48 MUSE members through the Bullet's chosen filter set;
      - the 1,122 SDSS field galaxies through the same Bullet set, at their own brightness.
    Best-performing = largest share of members measured correctly with the best feature (the feature that measures the most
    galaxies over all clusters). The number on each bar is the number of galaxies in it.
    Reads the galaxy-by-galaxy file that `bins` saved. Saves outputs/clusters/pool_lines_compare_binned.png and .csv."""
    path = os.path.join(OUT_DIR, "pool_lines_flux_bins_galaxies.csv")
    if not os.path.exists(path):
        sys.exit("run  python3 -m Phase2_full_model.run_pool_cluster bins  first: it saves the galaxy-by-galaxy file this plot reads")
    t = pd.read_csv(path, dtype={"cluster": str})
    feature = t.groupby("feature")["p_correct"].mean().idxmax()               # the best feature over all clusters
    per = (t[t["feature"] == feature].groupby("cluster")["p_correct"].agg(share=lambda x: 100 * x.mean(), galaxies="size")
           .sort_values("share", ascending=False))
    print(f"clusters by share of members measured correctly with their {feature} filter set:")
    for c, r in per.iterrows():
        print(f"  {c:>8s} {r['share']:5.1f}%   ({int(r['galaxies'])} galaxies)")
    chosen = [str(x) for x in names] if names else list(per.index[:n])
    missing = [c for c in chosen if c not in per.index]
    if missing:
        sys.exit(f"no saved run for {missing}; clusters available: {list(per.index)}")
    print(f"plotted: {chosen}" + ("" if names else f" (the {n} best; to choose others:  python3 -m Phase2_full_model.run_pool_cluster compare <name> <name>)"))
    t["galaxy"] = t.groupby(["cluster", "feature"]).cumcount()                # rows are in member order, so this numbers the galaxies
    flux = t.drop_duplicates(["cluster", "galaxy", "line"]).pivot(index=["cluster", "galaxy"], columns="line", values="flux_1e17")
    hit = t[t["feature"] == feature].set_index(["cluster", "galaxy"])["p_correct"]
    print("the Bullet's chosen set on the Bullet and on the SDSS field galaxies:")
    other, bullet_line, bullet_n = bullet_and_sdss()
    series = [(f"Cluster {c} ({int(per.loc[c, 'galaxies'])} DESI Galaxies, {per.loc[c, 'share']:.0f}% Measured), Its Own {LINE_NAMES.get(feature, feature)} Set", "desi", c) for c in chosen]
    series += [(f"Bullet (48 MUSE Members, {100 * other.loc[other['sample'] == 'Bullet', 'p_correct'].mean():.0f}% Measured), the Bullet's {LINE_NAMES.get(bullet_line, bullet_line)} Set", "Bullet", None),
               (f"SDSS (1,122 Field Galaxies at Own Brightness, {100 * other.loc[other['sample'] == 'SDSS', 'p_correct'].mean():.0f}% Measured), the Bullet's {LINE_NAMES.get(bullet_line, bullet_line)} Set", "SDSS", None)]
    colours = ["#d9342b", "#e6b400", "#1f9d55", "#2563c9", "#8b5cf6", "#e0457b"]      # red, yellow, green, blue (then spares)

    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    lines = [l for l in ALL_LINES if l in flux.columns]
    rows, binned = [], {}
    for line in lines:
        desi = pd.DataFrame({"p": hit, "flux": flux[line]}).dropna().reset_index()
        desi = desi[desi["cluster"].isin(chosen)]
        desi["bin"] = [flux_bin(f) for f in desi["flux"]]
        binned[line] = (desi, other.assign(bin=[flux_bin(f) for f in other[f"flux_{line}"]]))
    # the same bins in the same places in every panel, so every bar has the same width
    present = [b for b in FLUX_BIN_ORDER if any((d["bin"] == b).any() or (o["bin"] == b).any() for d, o in binned.values())]
    ncol = 2
    nrow = int(np.ceil(len(lines) / ncol))
    # 16 x 10 inches is the shape of a laptop screen. The layout engine keeps every title, label and legend clear of the
    # others and redoes it when the window is resized or made full screen; the legend has its own strip at the top.
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    grid = fig.add_gridspec(nrow + 1, ncol, height_ratios=[0.32] + [1.0] * nrow)
    head = fig.add_subplot(grid[0, :])                                        # a strip of its own for the legend
    head.axis("off")
    fig.suptitle(f"Galaxies Measured Correctly, Sorted by How Much of Each Line They Have ({T_TOTAL_H:.0f} h)", fontsize=12, color=ink, x=0.005, ha="left")
    fig.supxlabel(r"Bins of Line Flux [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$]: Em = Emission, Abs = Absorption.   Number Above a Bar = Galaxies in It.",
                  fontsize=8.5, color=soft)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in zip(colours, series)]
    head.legend(handles, [s_[0] for s_ in series], loc="center left", bbox_to_anchor=(0.0, 0.5), ncol=2, frameon=False, fontsize=9,
                columnspacing=2.5, handlelength=1.4, borderaxespad=0)
    group = 0.80                                                              # share of each bin's slot taken by its bars; the rest is the gap
    width = group / len(series)
    first = None
    for k_ax, line in enumerate(lines):
        ax = fig.add_subplot(grid[1 + k_ax // ncol, k_ax % ncol], sharey=first)
        first = first or ax
        desi, oth = binned[line]
        for k, b in enumerate(present):
            ax.axvspan(k - group / 2 - 0.04, k + group / 2 + 0.04, color="#f1f1f1", zorder=0, linewidth=0)   # a band behind each bin's group of bars
            if k:
                ax.axvline(k - 0.5, color="#b3b3b3", linewidth=0.8, zorder=1)                               # and a line between bins
            for j, ((label, kind, which), c) in enumerate(zip(series, colours)):
                p = desi.loc[(desi["bin"] == b) & (desi["cluster"] == which), "p"] if kind == "desi" else oth.loc[(oth["sample"] == kind) & (oth["bin"] == b), "p_correct"]
                if not len(p):
                    continue
                v, x = 100 * p.mean(), k + (j - (len(series) - 1) / 2) * width
                rows.append(dict(binned_by=line, bin=b, series=label, galaxies=len(p), correct_pct=v))
                ax.bar(x, v, width * 0.9, color=c, zorder=3)
                ax.text(x, v + 2.5, f"{len(p)}", ha="center", va="bottom", fontsize=6, color=ink, rotation=90)   # upright numbers never run into the next bar
        ax.set_xticks(range(len(present)), [b.replace("em ", "Em\n").replace("abs ", "Abs\n").replace("none", "None").replace("-", "\u2013") for b in present], fontsize=7)
        ax.tick_params(axis="x", length=0, colors=soft); ax.tick_params(axis="y", colors=soft, labelsize=7.5)
        ax.set_ylim(0, 138); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.5, len(present) - 0.5)
        ax.grid(axis="y", color="#dcdcdc", linewidth=0.8, zorder=1)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b3b3b3")
        ax.set_title(f"Binned by {LINE_NAMES.get(line, line)} Flux", fontsize=9.5, color=ink, loc="left", pad=3)
        if k_ax % ncol == 0:
            ax.set_ylabel("Measured\nCorrectly [%]", fontsize=8, color=ink)
        else:
            ax.tick_params(axis="y", labelleft=False)
    out = os.path.join(OUT_DIR, "pool_lines_compare_binned.png")
    fig.savefig(out, dpi=140)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "pool_lines_compare_binned.csv"), index=False)
    print(f"saved {out} and pool_lines_compare_binned.csv")
    if show:
        plt.show()


def lines_summary(show=True):
    """Share of members measured, for every cluster and feature run with --lines so far. Saves outputs/clusters/pool_lines_summary.csv and .png."""
    import glob
    rows, meta = [], {}
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "pool_*_lines.json"))):
        with open(f) as fh:
            d = json.load(fh)
        meta[d["cluster"]] = d
        rows += d["rows"]
    if not rows:
        sys.exit("no --lines runs yet")
    t = pd.DataFrame(rows)
    t["feature"] = [feature_label(a, b) for a, b in zip(t["line"], t["template_from"])]
    for col in ("correct_pct", "wrong_pct", "reliable"):
        if col not in t:
            t[col] = np.nan
    order = sorted(meta, key=lambda c: meta[c]["z"])
    feats = list(dict.fromkeys(t.assign(rest=t["line"].map(LINE_REST_NM)).sort_values(["rest", "template_from"], ascending=[True, False])["feature"]))
    grid = t.pivot_table(index="feature", columns="cluster", values="correct_pct", aggfunc="first", dropna=False).reindex(index=feats, columns=order)
    ok = t.assign(r=(t["reliable"] == True).astype(float)).pivot_table(index="feature", columns="cluster", values="r", aggfunc="first", dropna=False).reindex(index=feats, columns=order)

    # One cell of the cluster-by-feature grid as text: the percentage, * where the set is not reliable, - where there is no run.
    def cell(feat, c):
        v = grid.loc[feat, c]
        return "-" if not np.isfinite(v) else f"{v:.0f}{'' if ok.loc[feat, c] == 1 else '*'}"

    width = max(12, max(len(c) for c in order) + 2)
    print("share of members measured correctly [%]; * = wrong velocities over the 10% limit; - = not possible")
    print(f"{'feature':20s} " + " ".join(f"{c:>{width}s}" for c in order))
    print(f"{'  redshift':20s} " + " ".join(f"{meta[c]['z']:>{width}.3f}" for c in order))
    for feat in feats:
        print(f"{feat:20s} " + " ".join(f"{cell(feat, c):>{width}s}" for c in order))
    print(f"{'emitters / members':20s} " + " ".join(f"{str(meta[c]['n_emitters']) + ' / ' + str(meta[c]['n_members']):>{width}s}" for c in order))
    t.drop(columns=[c for c in ("edges_nm",) if c in t]).to_csv(os.path.join(OUT_DIR, "pool_lines_summary.csv"), index=False)

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    cmap.set_bad("#f2f2f2")
    fig, ax = plt.subplots(figsize=(2.2 + 0.95 * len(order), 1.2 + 0.42 * len(feats)))
    im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(float)), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, feat in enumerate(feats):
        for j, c in enumerate(order):
            v = grid.loc[feat, c]
            ax.text(j, i, cell(feat, c).replace("-", "–"), ha="center", va="center", fontsize=8, color="white" if np.isfinite(v) and v >= 55 else "#191919")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{c}\nz {meta[c]['z']:.2f}" for c in order], fontsize=8)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True); ax.set_yticks(np.arange(-0.5, len(feats)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("cluster and redshift", fontsize=9)
    ax.set_title(f"Members measured correctly [%], filters designed on one spectral feature at a time, {T_TOTAL_H:.0f} h\n"
                 "(features in order of rest wavelength; * = more than 10% of velocities wrong; – = not possible)", fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=8)
    out = os.path.join(OUT_DIR, "pool_lines_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out} and pool_lines_summary.csv")
    if show:
        plt.show()


def summary():
    """Table and figure of every pool-cluster run so far, with the MUSE clusters (Bullet, SMACS2031) for comparison where
    single-cluster design files trained on the same kind of pool exist in outputs/clusters/. Saves outputs/clusters/pool_clusters_summary.csv and .png."""
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "pool_*_design.json"))):
        with open(f) as fh:
            d = json.load(fh)
        c = d["chosen"]
        rows.append(dict(cluster=d["cluster"], members_from=os.path.basename(d.get("members_file") or d["pool"]).split("_")[0].upper() + " survey", z=d["z"], sigma_v=d["sigma_v"],
                         members=d["n_members"], brightness_vs_bullet=d["median_brightness_vs_bullet"], filters=c["n"], correct=c["correct"],
                         correct_pct=100 * c["correct"] / d["n_members"], wrong_pct=100 * c["wrong_fraction"], rms_kms=c["rms_kms"]))
    from sim_package import clusters as cl
    for name, design in (("Bullet", "members"), ("SMACS2031", "table")):
        f = os.path.join(OUT_DIR, f"{name}_design_{design}_trained_on_desi_clusters.json")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            d = json.load(fh)
        c = d["chosen"]
        members, _ = cl.load_members(name)
        rows.append(dict(cluster=name, members_from="MUSE", z=d["z_members"], sigma_v=d["sigma_v_members"], members=d["n_galaxies"],
                         brightness_vs_bullet=float(np.median(brightness(members)) / BULLET_MEDIAN), filters=c["n"], correct=c["correct"],
                         correct_pct=100 * c["correct"] / d["n_galaxies"], wrong_pct=100 * c["wrong_fraction"], rms_kms=c["rms_kms"]))
    if not rows:
        sys.exit("no runs yet")
    t = pd.DataFrame(rows).sort_values("z").reset_index(drop=True)
    print(t.to_string(index=False, formatters={"z": "{:.3f}".format, "sigma_v": "{:.0f}".format, "brightness_vs_bullet": "{:.1f}".format, "correct": "{:.1f}".format,
                                               "correct_pct": "{:.0f}%".format, "wrong_pct": "{:.1f}%".format, "rms_kms": "{:.0f}".format}))
    t.to_csv(os.path.join(OUT_DIR, "pool_clusters_summary.csv"), index=False)

    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    colours = {"DESI survey": "#257de0", "SDSS survey": "#00b894", "MUSE": "#f47230"}
    labels = {"DESI survey": "members with DESI spectra (the brighter galaxies of each cluster)",
              "SDSS survey": "members with SDSS spectra (the brighter galaxies of each cluster)", "MUSE": "members with MUSE spectra (faint galaxies of the core)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, x, xlabel in ((axes[0], "z", "cluster redshift"), (axes[1], "brightness_vs_bullet", "median member brightness (Bullet MUSE members = 1)")):
        for kind in colours:
            sub = t[t.members_from == kind]
            if len(sub):
                ax.scatter(sub[x], sub["correct_pct"], s=70, color=colours[kind], edgecolor="white", linewidth=1.5, zorder=3, label=labels[kind])
        for _, r in t.iterrows():
            if x == "z" or r.members_from != "DESI survey":                  # in the brightness panel the DESI points sit too close to label each
                ax.annotate(f"{r.correct_pct:.0f}%", (r[x], r.correct_pct), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=ink)
        ax.set_xlabel(xlabel, color=ink)
        ax.grid(color="#e6e6e6", linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b3b3b3")
        ax.tick_params(colors=soft)
    axes[1].set_xscale("log")
    axes[1].set_xticks([0.5, 1, 2, 5, 10, 20, 40]); axes[1].set_xticklabels(["0.5", "1", "2", "5", "10", "20", "40"])
    axes[0].set_ylabel("members measured correctly [%]", color=ink)
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02))
    fig.suptitle(f"Ca H+K filters designed for each cluster, {T_TOTAL_H:.0f} h: share of members measured correctly", fontsize=11, color=ink, y=1.08)
    out = os.path.join(OUT_DIR, "pool_clusters_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out} and pool_clusters_summary.csv")
    plt.show()


def batch(path, min_members, jobs, members_path=None, level=None):
    """The standard (Ca H+K) run for every cluster with enough members, several at once (one process per cluster), then the summary."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    names = list(candidates(members_path or path, min_members)["cluster"])
    log_dir = os.path.join(OUT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    print(f"{len(names)} clusters with at least {min_members} galaxies; {jobs} at a time; each run's printout is kept in {log_dir}")
    t0 = time.time()

    # Run one cluster in its own process, keep its output in a log file, and print its last result line.
    def one(name):
        log = os.path.join(log_dir, f"pool_{name}{'' if level is None else '_at_' + str(level)}.txt")
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, "-m", "Phase2_full_model.run_pool_cluster", str(name), "--pool", path, "--min", str(min_members)]
                                  + (["--members", members_path] if members_path else []) + (["--brightness", str(level)] if level is not None else []), cwd=config.REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with open(log) as f:
            lines = f.read().strip().splitlines()
        last = next((l for l in reversed(lines) if l.startswith("        ")), lines[-1] if lines else "")
        print(f"  [{time.time() - t0:5.0f} s] {name}: {'done' if code == 0 else 'FAILED'}  {last.strip()[:120]}", flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, names))
    print(f"all done in {time.time() - t0:.0f} s\n")
    summary()


# Read the command line and run the command asked for.
def main(argv):
    # The value that follows a flag on the command line, or the default.
    def option(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default

    path, members_path = option("--pool", POOL), option("--members")
    min_members = int(option("--min", MIN_MEMBERS))
    jobs = int(option("--jobs", max(1, (os.cpu_count() or 2) - 1)))
    level = option("--brightness")
    lines = option("--lines")
    lines = None if lines in (None, "all") else [x.strip() for x in lines.split(",")]
    skip = {i + 1 for i, a in enumerate(argv) if a in ("--pool", "--min", "--lines", "--jobs", "--members", "--brightness")}
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
    if not args:
        sys.exit("usage: python3 -m Phase2_full_model.run_pool_cluster <list | batch | summary | lines-summary | cluster name> [--lines all] [--pool file] [--members file] [--min N] [--jobs N]")
    if args[0] == "list":
        t = candidates(members_path or path, min_members)
        print(f"clusters in {members_path or path} with at least {min_members} galaxies (brightness = median, relative to the Bullet's MUSE members):")
        print(t.to_string(index=False, formatters={"z": "{:.3f}".format, "sigma_v_kms": "{:.0f}".format, "brightness_vs_bullet": "{:.1f}".format}))
    elif args[0] == "summary":
        summary()
    elif args[0] == "lines-summary":
        lines_summary()
    elif args[0] == "compare":
        compare(args[1:] or None)
    elif args[0] == "bins":
        bins(jobs, only=args[1:] or None)
    elif "--lines" in argv:
        names = list(candidates(members_path or path, min_members)["cluster"]) if args[0] == "batch" else args
        run_lines(names, path, min_members, lines, jobs, members_path, level)
        if len(names) > 1:
            print()
            lines_summary(show=False)
    elif args[0] == "batch":
        batch(path, min_members, jobs, members_path, level)
    else:
        for name in args:
            run(name, path, min_members, members_path, level)


if __name__ == "__main__":
    main(sys.argv[1:])
