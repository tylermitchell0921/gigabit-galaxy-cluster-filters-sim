# gigabit-galaxy-cluster-filters-sim

Given a galaxy cluster, the simulation chooses a set of narrowband filters for GigaBIT and reports how many of the
cluster's galaxies would get a correct radial velocity from images through those filters.
All commands are run from the top folder of the repo.

The user manual, [GigaBIT_Filter_Simulation_User_Manual.pdf](GigaBIT_Filter_Simulation_User_Manual.pdf), takes a new user from installation to a full result.

## Contributors

ESC471 Engineering Science Capstone, University of Toronto, Fall 2026.

- Michael Atkinson
- Kate Dong
- Taketsugu Kawashima
- Tyler Mitchell

Client: Prof. Barth Netterfield (GigaBIT).

## Top folder: where a user starts

**run_simulation.py**: the one file to edit and run. inputs at the top (cluster, what to run, training set, plots on or off, and the run settings: spectral feature, total exposure time, filter counts), and a function run() that looks the cluster up in usable_clusters.csv and runs the full assessment on it.

**usable_clusters.csv**: table of the clusters that can be run, one row each

- where the spectra come from, number of members
- redshift and velocity dispersion measured from the members (z, sigma_v_kms)
- published redshift and velocity dispersion, where there is one (published_z, published_sigma_v_kms)
- set_z, set_sigma_v_kms: blank. type a number to make a run use it
- sigma_v_used_kms, sigma_v_from: the velocity dispersion a run will use, and where it comes from

which velocity dispersion a run uses: the number in set_sigma_v_kms if there is one, else the published one if there is one (when PREFER_PUBLISHED_SIGMA_V in run_simulation.py is True), else the one measured from the members. the redshift is the one measured from the members unless set_z is filled.

the list command adds new clusters to it and leaves existing rows alone.

**USER_INPUTS.md**: every value a user may change and every switch, file by file. in each file these sit between the lines USER INPUTS and END OF USER INPUTS.

## sim_package: shared functions used by more than one phase

**config.py**: settings file. holds all numbers and paths that the other files need, including

- GigaBIT's specs (aperture, pixel scale, wavelength range)
- camera and sky values (read noise, dark current, sky brightness, measurement aperture)
- cosmic ray rate (0 turns cosmic rays off)

**throughput.py**: how much light survives telescope itself. mirrors reflect less than 100% six times -> 7% is lost in optics. includes the camera's quantum efficiency. result is a fraction of throughput at each wavelength.

**filters.py**: describes each filter. turns the filter edges from the optimizer into transmission curves (3-cavity shape, peak 0.80), and checks a set against the filter requirements. also holds

- rest wavelength of each spectral feature (LINE_REST_NM)
- narrowest filter allowed and most filters allowed

**spectra.py**: spectral light coming from a galaxy. loads the cluster member spectra and the training spectra, sets brightnesses and redshifts, and builds the templates used by the fit.

**flux.py**: combines galaxy light, telescope throughput, filter throughput. calculates total flux seen at each filter.

**noise.py**: makes measurements realistic. random noise from

- the light itself
- the sky
- detector's dark current
- detector's read noise
- cosmic rays (included, but negligible, so they can be turned off)

where Emma's Gia-E is used.

**fit.py**: from the noisy filter measurements, calculates where the line was. tries every redshift on a grid and keeps the one whose template matches the filter counts best.

**lines.py**: the spectral features the sim can use, and the continuum windows either side of each one.

**cost.py**: grades filter set. how many cluster members it measures well (rms velocity error + a penalty for each galaxy missed or wrong).

**pipeline.py**: one pass. observes every galaxy through one filter set, adds noise, fits the redshifts, scores. holds the acceptance rules

- detection at 3 sigma
- correct = within sigma_v / 3
- wrong velocities at most 10% of those reported

**optimizer.py**: varies

- number of filters
- common filter width
- individual filter widths

uses cost.py grade (brute force, then Nelder-Mead) until it finds best set. filters touch side by side.

**clusters.py**: reads data/clusters.csv. redshift, velocity spread, member redshift window and data paths of each MUSE cluster.

## Phase1_baseline: signal and noise, from Emma's code

**check_noise.py**: checks signal and noise against independent calculations, and shows where the noise comes from. uses the set chosen by run_bullet.py, so run that first.

**test_match_emma_noise.py**: noise.py against Emma's Gia-E.

Phase 1 complete when fit.py recovers the wavelength put in.

These two scripts are also the first thing to run when a result looks wrong (see "If a result looks wrong" below).

## Phase2_full_model: real spectra, line selection, filter optimization

**run_bullet.py**: chooses the filter set for the Bullet Cluster. holds the design settings the other scripts import (the feature, exposure time and filter counts come from run_simulation.py)

- number of training clusters, noise draws, random seeds
- where the training spectra come from

**extra_filters_test.py**: functions and settings for the two filters either side of the 4000 A break.

**run_pool_cluster.py**: designs and tests a set for clusters whose galaxies come from the DESI and SDSS cluster files or the merger file. also

- every spectral feature for every cluster (--lines all)
- share measured against the feature's flux (bins)
- comparison figure (compare)

**plot_filters.py**: figure of the chosen set over the member spectra.

**test_optimizer_toy.py**: optimizer.py on a problem with a known answer.

Phase 2 complete when optimizer.py outputs optimized set of filters.

## Phase3_testing: validation

**cluster_full_assessment.py**: the whole simulation on one cluster, top to bottom, without and with the two break filters. designs the set, tests it, sweeps exposure time, measures velocity accuracy, checks requirements. works on any cluster in the list.

**bullet_cluster_full_assessment.py**: the same, with the cluster fixed to the Bullet.

**validate.py**: checks the results of run_bullet.py against requirements.

**exposure_sweep.py**: how many Bullet galaxies the chosen set measures as total exposure time grows.

**training_bins.py**: the training galaxies in bins of their Ca H+K line flux: how many are in each bin, and what share of each bin the chosen set measures correctly. made at the end of every full assessment, for the training set of that run.

Phase 3 complete when validate.py determines pass or fail of requirements or if rerun is required.

## data_scripts: the scripts that download the spectra

**export_sdss.py**: SDSS field galaxies at the Bullet's redshift -> data/sdss_training.npz (the default training set).

**export_sdss_clusters.py**: SDSS galaxies inside rich clusters -> data/sdss_clusters_training.npz. uses export_binned_sample.py for the spectrum address.

**export_desi.py, export_desi_clusters.py**: DESI field galaxies, and DESI galaxies inside rich clusters -> data/desi_training.npz, data/desi_clusters_training.npz.

**export_desi_mergers.py**: DESI galaxies of named merging clusters -> data/desi_mergers.npz. used as targets, not for training.

**export_muse_cluster.py**: MUSE spectra of another cluster in data/clusters.csv. uses bullet_spectra.py and get_muse_bullet.py, which made the Bullet dataset.

## Folders that are not in the repository

The first four are in one zip file (86.5 MB): [gigabit-data-folders.zip](https://utoronto-my.sharepoint.com/:u:/r/personal/t_mitchell_mail_utoronto_ca/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments%2Fgigabit%2Ddata%2Dfolders%2Ezip&parent=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments&share=cQpL670kRmW9QbigvfQrfTGtEgUDHY5pd11auQeJCFE4Im6VkQ). Unzip it in the top folder of the repo, next to sim_package/. It holds only the files the code reads.

**data/**: the cluster table (clusters.csv), the training sets and the merger members (.npz), and their lists.

**bullet_data/**: Bullet Cluster MUSE spectra.

**smacs2031_data/**: SMACS J2031 MUSE spectra.

**GigaBIT_package/**: camera response and mirror reflectivity, from Emma's GigaBIT package.

**outputs/**: made by the scripts when they run.

## Results in this repository

**results/bullet_cluster_full_assessment/**: the full assessment of the Bullet Cluster with the three training sets, without and with the two break filters, and the training bins. README.txt inside lists the folders and the headline numbers.

**results/cluster_full_assessment_summary.csv, .txt**: every cluster assessed (23 clusters, three training sets, without and with break filters). these were run when 10 narrow filters could still be tried without the break filters: 9 of the 69 results without break filters (in A2255, A2142, A1758 and clusters 234, 2188 and 2972) use 10 narrow filters, which a run with the delivered values no longer tries. the Bullet Cluster's results are the same with the delivered values.

**results/cluster_full_assessment_by_redshift**: galaxies measured in 48 h, cluster by cluster in order of redshift (table and one figure per training set).

The full output folders of every run are too large for the repository and are in two zip files:

- [gigabit-results-all-clusters.zip](https://utoronto-my.sharepoint.com/:u:/r/personal/t_mitchell_mail_utoronto_ca/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments%2Fgigabit%2Dresults%2Dall%2Dclusters%2Ezip&parent=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments&share=cQoAk%5FlN7KC4T5EIg%5FcQLwavEgUDBOmF8x5LMMnT%2Dw7Uv4XogQ) (224 MB): every output folder, with figures
- [gigabit-results-numbers-only.zip](https://utoronto-my.sharepoint.com/:u:/r/personal/t_mitchell_mail_utoronto_ca/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments%2Fgigabit%2Dresults%2Dnumbers%2Donly%2Ezip&parent=%2Fpersonal%2Ft%5Fmitchell%5Fmail%5Futoronto%5Fca%2FDocuments&share=cQpLfc2xBnTOTJwilgeJ5Ue0EgUD9xjIir8UWvE3Bm0wHW%5F0dg) (2.5 MB): the same without figures (tables and text only)

## How to use

Packages needed are listed in requirements.txt, and the extra ones for data_scripts/ in requirements-data.txt:

    pip install -r requirements.txt
    pip install -r requirements-data.txt      # only to download spectra

The short way: open run_simulation.py, set the inputs at the top, and run it.

    python3 run_simulation.py

    CLUSTER     = "Bullet"        # a name from usable_clusters.csv
    WHAT_TO_RUN = "assess"        # "assess", "list", "table", "summary", "bins" or "features"
    TRAINING    = "sdss_field"    # "sdss_field", "sdss_clusters", "desi_clusters" or "all"
    SHOW_PLOTS  = False

    FEATURE     = "Ca H+K"        # the spectral feature the filters are designed for, one per run
    T_TOTAL_H   = 48.0            # total exposure time in hours
    MAX_FILTERS = 10              # the most filters the telescope can carry. two are kept for the break filters
    N_LIST      = [6, 8]          # numbers of narrow filters tried (none above MAX_FILTERS - 2)
    N_NARROW    = [2, 4, 6, 8]    # numbers of narrow filters tried together with the two break filters

The second group are the run settings. Every script reads them from run_simulation.py, so they also apply to the commands below.

The same from the command line:

    python3 -m Phase3_testing.cluster_full_assessment list              # every cluster that can be run now, with its values
    python3 -m Phase3_testing.cluster_full_assessment Bullet all        # the Bullet, three training sets, without and with break filters
    python3 -m Phase3_testing.cluster_full_assessment <cluster> all     # any other cluster from the list
    python3 -m Phase3_testing.cluster_full_assessment <cluster>         # one training set (the SDSS field galaxies)
    python3 -m Phase3_testing.cluster_full_assessment <cluster> table   # the comparison again from the saved runs
    python3 -m Phase3_testing.cluster_full_assessment summary           # one table of every cluster assessed so far

    --no-show                  no plot windows
    --train <file.npz>         pick the training set
    --members <file.npz>       take the cluster's galaxies from this file

Step by step for the Bullet instead:

    python3 -m Phase2_full_model.run_bullet        # design and test a filter set
    python3 -m Phase3_testing.validate             # check the chosen set against the requirements
    python3 -m Phase2_full_model.plot_filters      # figure of the chosen set over the member spectra

### Spectral features

A run designs for one feature, FEATURE in run_simulation.py. It does not cycle through the features by itself. The sim holds ten (rest wavelengths in sim_package/filters.py): Ca H+K, G band, Hbeta, Mg b, Na D, Halpha, OII, OIII, NII, SII. The reported results are all for Ca H+K, which was the best feature in every cluster tried.

- another feature for one cluster: set FEATURE and run as usual. read the result without the break filters (they sit at the 4000 A break beside Ca H+K and are only tested with that feature). a run replaces the cluster's output folder, so copy it first to keep the old one.
- every feature on the Bullet in one run: set `WHAT_TO_RUN = "features"` in run_simulation.py. it designs a set for each of the ten features, lists them best first, tests the best five on the real members and keeps the best. a few minutes. with the delivered values it chooses Ca H+K, 8 filters.
- every feature for the survey clusters and the named mergers, including emission lines (templates from emission-line galaxies): the commands below.

Every spectral feature, cluster by cluster:

    python3 -m Phase2_full_model.run_pool_cluster list                 # the clusters in a file
    python3 -m Phase2_full_model.run_pool_cluster batch --lines all    # every feature for every cluster
    python3 -m Phase2_full_model.run_pool_cluster lines-summary        # cluster by feature grid
    python3 -m Phase2_full_model.run_pool_cluster bins                 # share measured against the feature's flux
    ... --members data/desi_mergers.npz                                # the named mergers

To add a cluster: add a row to data/clusters.csv, then

    python3 data_scripts/export_muse_cluster.py <name>

## The training sets

A filter set is designed on training galaxies and then tested on the real members of the target cluster. There are three training sets:

- **sdss_field** (the primary set): 1,122 SDSS field galaxies at the Bullet's redshift, z 0.295 to 0.297. data/sdss_training.npz
- **sdss_clusters**: 562 SDSS galaxies in 123 rich clusters, z 0.08 to 0.48. data/sdss_clusters_training.npz
- **desi_clusters**: 746 DESI galaxies in 96 rich clusters, z 0.08 to 0.48. data/desi_clusters_training.npz

The two cluster sets are pools of individual galaxies, not averaged clusters. They come from a random sample of 150 redMaPPer clusters with a richness of 40 or more: every galaxy with a survey spectrum within 1.5 Mpc of the cluster centre and 3,000 km/s of its redshift, at most 30 from one cluster. All three sets hold the surveys' best-fit model spectra, which have no instrument noise; the simulation adds GigaBIT's noise.

How a training set is used for a target cluster:

- every spectrum is stored in the rest frame, so the redshift a galaxy was observed at is not used
- the target's own galaxies are taken out of the set
- the set is cut down to the target's share of emission-line galaxies
- mock clusters of the target's size are drawn from it at random (4 as delivered). each galaxy is rescaled to the brightness of one of the target's members and given a redshift from the target's Gaussian (its mean redshift and velocity dispersion)
- the template used by the fit is the median of the set's spectra around the feature. this is the only average

The target's redshift sets the redshifts given to the training galaxies, where the filters sit, the noise at those wavelengths and the range of redshifts the fit searches. It is not used to choose which galaxies are in a training set.

Which set to use: sdss_field is the primary set, and the delivered filter set is designed on it. For the Bullet it is the best matched: it is sampled at the Bullet's redshift and is the largest. The two cluster sets are better matched in environment but were observed over a wide range of redshift, which is not representative of one cluster. They are used as a check: `TRAINING = "all"` runs the three side by side. For the Bullet with the break filters the three designs measure 7.3, 7.5 and 7.6 of the 48 members and all pass the requirements.

## What a full assessment does, in order

0. Inputs: the cluster's member galaxies and spectra. mean redshift and velocity spread come from the members.
1. Design: training clusters are made from galaxies that are not the target's own, scaled to the members' brightness and placed at simulated redshifts. the optimizer scores filter sets on them. done once for the narrow filters alone, and once with the two break filters in place.
2. Test: each design is tested on the real members with fresh noise, and on galaxies that are not in the cluster. the chosen set is the lowest-cost one that keeps wrong velocities within 10% and passes the filter requirements.

Then for each of the two cases (without break, with break):

3. Sweep: the chosen set at longer and longer exposure. how many galaxies are measured.
4. Accuracy: how far the reported velocities are from the true ones.
5. Requirements: the set against each requirement, pass or fail.
6. Final result: each filter with its exposure and signal-to-noise, the galaxy counts, every galaxy's actual and detected redshift.
7. With against without: one table of what changed, galaxy by galaxy too.
8. Training bins: the training galaxies in bins of line flux, through the chosen sets.

The final filter set is the one with the two break filters. The narrow filters alone are reported beside it for comparison.

## What it outputs

Everything goes to `outputs/<cluster>_cluster_full_assessment/`. README.txt there lists the folders and the headline numbers.

**`filter_set/<training set>/`**: layouts_tested.csv, and with_break/ and without_break/, each with

- chosen_set.png (the filters over the member spectra)
- filters.csv (every filter with exposure and signal-to-noise)
- values.txt
- requirements.csv

**plots/**: training_comparison.png, and one folder per kind of plot

- redshifts/ (detected against actual redshift)
- sweeps/ (galaxies measured as exposure grows)
- velocity_errors/
- with_vs_without_break/

**galaxies/**: every galaxy's actual and detected redshift, and each galaxy in both cases.

**tables/**: what changed with the break filters, the exposure sweeps, the training sets side by side.

**full_output/**: everything a run printed, and every number as JSON.

Training bins, from training_bins.py at the end of each run

- tables/, one file per training set: number of galaxies and share measured correctly in each bin of line flux
- galaxies/, one file per training set: every training galaxy with its line flux and bin
- plots/bins/, one figure per training set
- plots/training_bins_comparison.png and tables/training_bins_comparison.csv: the three training sets side by side (from `all`)

In outputs/ itself, from `list` and `summary`:

- cluster_full_assessment_targets.csv (the clusters that can be run, with their values)
- cluster_full_assessment_what_changes.csv
- cluster_full_assessment_summary.csv and .txt (every cluster assessed)
- cluster_full_assessment_by_redshift.csv, .txt and .png (galaxies measured in 48 h, cluster by cluster in order of redshift)

run_bullet.py saves outputs/chosen_filter_set.csv and outputs/bullet_run_trained_on_sdss.json. run_pool_cluster.py saves to outputs/clusters/.

## What changes from cluster to cluster

Printed by `list`. In short

- member galaxies and spectra: MUSE dataset for a cluster in data/clusters.csv, or the galaxies with that cluster name in a member file
- redshift and velocity spread: from the members
- where the narrow filters sit: Ca H+K (rest 395.22 nm) x (1 + z). LINE_REST_NM in filters.py
- minimum span of the narrow set: 4 x velocity spread
- accuracy limit: velocity spread / 3. VERR_FRAC in pipeline.py
- where the break filters sit: rest 385-395 and 400-410 nm x (1 + z). BREAK_BANDS_REST_NM in extra_filters_test.py
- brightness of the training galaxies: rescaled to the members'
- share of emission-line galaxies: from the members' Halpha, or emitter_fraction in data/clusters.csv

Same for every cluster: 48 h in total shared equally between the filters, the filter counts tried, the feature (Ca H+K), telescope and sky, the acceptance rules, the training files, the random seeds.

## Changing the inputs

USER_INPUTS.md lists every one, with its delivered value and what it does. In short:

telescope, camera, sky, aperture, cosmic rays: sim_package/config.py

spectral features and their rest wavelengths: sim_package/filters.py (LINE_REST_NM), sim_package/lines.py (continuum windows)

filter shape, peak transmission, narrowest width: sim_package/filters.py

which feature, how many filters, exposure time, widths varied or not: the run settings at the top of run_simulation.py

training clusters, noise draws, seeds: top of Phase2_full_model/run_bullet.py

accuracy and reliability rules: top of sim_package/pipeline.py

the cluster: CLUSTER in run_simulation.py. its redshift or velocity dispersion by hand: set_z, set_sigma_v_kms in usable_clusters.csv. published or measured dispersion: PREFER_PUBLISHED_SIGMA_V in run_simulation.py. a new MUSE cluster: a row in data/clusters.csv

the training set: --train, or TRAINING_FILE at the top of sim_package/spectra.py

## How results are checked

every requirement, without and with the break filters, for any cluster: python3 -m Phase3_testing.cluster_full_assessment `<cluster>` all

requirements, for the set chosen by run_bullet.py: python3 -m Phase3_testing.validate

signal and noise against independent calculations (after run_bullet.py): python3 -m Phase1_baseline.check_noise

noise formula against Emma's Gia-E: python3 -m Phase1_baseline.test_match_emma_noise

optimizer on a problem with a known answer: python3 -m Phase2_full_model.test_optimizer_toy

## If a result looks wrong

Check from the bottom up. The first step that fails shows which layer the problem is in.

1. Signal and noise (Phase 1). `python3 -m Phase1_baseline.test_match_emma_noise` must print PASS, and `python3 -m Phase1_baseline.check_noise` must print "All checks passed". Run these after any change to config.py, noise.py, flux.py or throughput.py. check_noise also prints the noise budget, which shows which noise term dominates.
2. Design (Phase 2). `python3 -m Phase2_full_model.test_optimizer_toy` must converge on its known answer. With the delivered values, `python3 -m Phase2_full_model.run_bullet` chooses 8 filters from 504.32 to 520.91 nm and measures 8.3 of 48 galaxies.
3. Requirements and results (Phase 3). `python3 -m Phase3_testing.validate` must print "All checked requirements pass", and `python3 -m Phase3_testing.cluster_full_assessment Bullet all` must reproduce the numbers in results/bullet_cluster_full_assessment/.

Phase 1 only checks the signal and noise. A wrong filter set or a wrong fit can still pass it.

test_match_emma_noise.py switches the measurement aperture to the star setting of Emma's code for the comparison, so a pass shows that the noise formula is right, not that the 3.0 arcsec galaxy aperture is.

## Known limits

- Read noise is counted once per filter exposure; the extra read noise of taking many short frames is not modelled.
- The sky is a flat 25 mag/arcsec^2 with no airglow lines.

- All of a galaxy's light is taken to fall inside the measurement aperture.

- The final choice among the tested sets uses the real members' result.

- The cluster training sets were observed at redshifts from 0.08 to 0.48 and are not matched to the target's redshift. Changes in galaxies with redshift, and the part of a galaxy that the survey fibre covers, are therefore not matched.

- The sdss_field training set is sampled at the Bullet's redshift and is used for every cluster, so for other clusters it is not sampled at their redshift.

- No training set is matched to the target on galaxy type, colour or mass beyond the share of emission-line galaxies. Model spectra are smoother than real ones and may miss real features.

- The NII feature's window (656.0-660.0 nm) contains Halpha (656.46 nm), so NII is not independent of Halpha.

- MUSE spectra hold less than a galaxy's total light, so member brightnesses are likely underestimated.

- The MUSE downloads come from the atlas's own server; if it does not answer, only the clusters already downloaded (Bullet, SMACS2031) can be run from MUSE data.
