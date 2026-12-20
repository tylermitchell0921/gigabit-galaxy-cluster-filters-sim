# User inputs

Every value a user may change, file by file. In each file these values sit between the lines
`USER INPUTS` and `END OF USER INPUTS`. The values shown are the ones the repo is delivered with, and the ones
behind the reported results. Kind: **switch** = on/off, **choice** = one of a few named options, **number**, **list**, **file**.

Start with the first two sections. Most runs need nothing else.

# run_simulation.py: what to run

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| CLUSTER | "Bullet" | choice | the cluster to run: a name from the `cluster` column of usable_clusters.csv |
| WHAT_TO_RUN | "assess" | choice | "assess" = design a set and test it. "list" = the clusters that can be run. "table" = compare the training sets again from saved runs. "summary" = one table of every cluster assessed. "bins" = the training bins again from saved runs. "features" = every spectral feature tried on the Bullet in one run, best first |
| TRAINING | "sdss_field" | choice | galaxies the set is designed on: "sdss_field", "sdss_clusters", "desi_clusters", or "all" for the three side by side |
| SHOW_PLOTS | False | switch | True opens each figure in a window. False only saves them |
| MEMBERS_FILE | None | file | None = the cluster's galaxies come from the file in usable_clusters.csv. Or name a file to take them from |
| FEATURE | "Ca H+K" | choice | the spectral feature the narrow filters are designed for, one per run: "Ca H+K", "G band", "Hbeta", "Mg b", "Na D", "Halpha", "OII", "OIII", "NII", "SII". The reported results are all for "Ca H+K" |
| T_TOTAL_H | 48.0 | number | total exposure time in hours, shared equally between the filters |
| MAX_FILTERS | 10 | number | the most filters the telescope can carry (requirement F2). Two are kept for the break filters: a run stops if N_LIST or N_NARROW holds more than MAX_FILTERS - 2 |
| N_LIST | [6, 8] | list | numbers of narrow filters tried without the break filters. None above MAX_FILTERS - 2 |
| N_NARROW | [2, 4, 6, 8] | list | numbers of narrow filters tried together with the two break filters (4, 6, 8, 10 filters in all). None above MAX_FILTERS - 2. If MAX_FILTERS changes, add or remove counts in these two lists |
| VARY_WIDTHS | True | switch | True = the optimizer also varies each filter's width |
| PREFER_PUBLISHED_SIGMA_V | False | switch | True = use a cluster's published velocity dispersion when usable_clusters.csv has one. False = use the one measured from the members |

The last seven are the run settings. Every script reads them from run_simulation.py, so they apply however a run is started (run_simulation.py, or a `python3 -m ...` command). They are set in the file; they are not arguments of run().

For any feature other than Ca H+K, read the result without the break filters: the break filters sit at the 4000 A break beside Ca H+K and are only tested with that feature. The full assessment builds its template from all training galaxies, which suits absorption features; for emission features use `run_pool_cluster --lines`, which builds the template from emission-line galaxies.

# usable_clusters.csv: the clusters, their redshifts and velocity dispersions

One row per cluster that can be run. The `list` command adds new clusters and never changes a row that is already there.

| Column | What it is |
|---|---|
| cluster | the name to put in CLUSTER. A number is a redMaPPer ID, not an Abell number |
| spectra | where the member spectra come from: MUSE, or a survey and its file |
| members | number of member galaxies with spectra |
| z, sigma_v_kms | mean redshift and velocity dispersion measured from those members |
| published_z, published_sigma_v_kms | published values, where there is one. **user input:** a published dispersion can be typed in for any cluster |
| set_z, set_sigma_v_kms | **user input.** blank by default. Type a number to make the run use it for this cluster |
| sigma_v_used_kms, sigma_v_from | the velocity dispersion a run will use and where it comes from. Worked out by `list`; not for editing |

Which velocity dispersion a run uses: set_sigma_v_kms if filled, else published_sigma_v_kms if filled (when PREFER_PUBLISHED_SIGMA_V is True), else the one measured from the members. The redshift is the one measured from the members unless set_z is filled. After editing the table, run `list` to bring the two last columns up to date.

To add a MUSE cluster: add a row to data/clusters.csv, run `python3 data_scripts/export_muse_cluster.py <name>`, then `list`.

# sim_package/config.py: telescope, camera, sky

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM | 300, 1000 | number | GigaBIT wavelength range |
| WAVELENGTH_STEP_NM | 0.01 | number | wavelength grid step |
| APERTURE_M | 1.34 | number | mirror diameter |
| PIXEL_SCALE_ARCSEC | 0.033 | number | arcsec per pixel |
| READ_NOISE_E | 2.1 | number | e- per pixel per readout |
| DARK_CURRENT_E_S | 0.005 | number | e- per pixel per second |
| N_MIRRORS | 6 | number | number of mirrors |
| OPTICS_LOSS | 0.93 | number | fraction of light kept by the optical design |
| SKY_MAG | 25 | number | sky brightness, mag/arcsec^2 |
| SEEING_ARCSEC | 0.1 | number | used only by test_match_emma_noise.py |
| FOCAL_RATIO | 13.0 | number | focal ratio |
| SYSTEMATIC_MAG | 0.01 | number | kept for reference: not applied anywhere |
| COSMIC_RAY_RATE_CM2_S | 2.8 | number / switch | hits per cm^2 per second. **0 switches cosmic rays off** |
| COSMIC_RAY_PIXELS_PER_HIT | 7 | number | pixels spoiled by one hit |
| COSMIC_RAY_FRAME_S | 360.0 | number / switch | frame length for the cosmic-ray loss. None = one frame per filter exposure |
| PHOT_APERTURE_DIAM_ARCSEC | 3.0 | number | measurement aperture. The two commented lines above it are the values for the check against Emma's code |
| APERTURE_ENCLOSED_FRAC | 1.0 | number | share of a galaxy's light inside the aperture |

# sim_package/filters.py: the filters and the spectral features

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| FILTER_PEAK | 0.80 | number | peak transmission |
| FILTER_SHAPE | "3cavity" | choice | "3cavity", "gaussian" or "tophat" |
| MIN_WIDTH_NM | 0.5 | number | narrowest filter allowed |
| RANGE_NM | (300.0, 1000.0) | number | wavelengths a filter may cover |
| GRID_STEP_NM, GRID_PAD_WIDTHS | 0.025, 2.5 | number | local wavelength grid around the filters |
| LINE_REST_NM | Ca H+K 395.22, ... | list | rest wavelength of each spectral feature |
| LINE_WIDTH_REST_NM | Ca H+K 6.00, ... | list | rest width of each feature |

C_KMS (speed of light) sits in the same block and is not a setting.

# sim_package/lines.py, fit.py, cost.py

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| CONTINUUM_WINDOWS_NM (lines.py) | per feature | list | continuum windows either side of each feature |
| Z_GRID_NSIGMA (fit.py) | 3.0 | number | redshifts tried: cluster mean +- this many sigma |
| Z_GRID_STEP (fit.py) | 2e-5 | number | redshift step of the fit, about 5 km/s |
| MISS_PENALTY_KMS (cost.py) | 1000.0 | number | cost of each galaxy missed or wrong |

# sim_package/pipeline.py: the acceptance rules

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| DETECT_SIGMA | 3.0 | number | a feature counts as detected at this many sigma |
| VERR_FRAC | 1/3 | number | a velocity is correct within this fraction of sigma_v |
| MAX_WRONG_FRACTION | 0.10 | number | largest share of reported velocities that may be wrong |
| AMBIGUITY_GRID | 0 to 12 in steps of 0.25 | list | ambiguity thresholds tried |
| NOISE_CASES | "as_coded" | list | named sets of noise settings. Only one is defined |

# sim_package/optimizer.py: the search

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| MIN_SPAN_SIGMA, MAX_SPAN_SIGMA, SPAN_STEP_SIGMA | 1.0, 6.0, 0.5 | number | range and step of the scan over the set's span, in sigma_z |
| SIMPLEX_STEP | 0.15 | number | Nelder-Mead starting step |
| XATOL, FATOL | 2e-5, 2.0 | number | Nelder-Mead stopping tolerances |
| MAXFEV | 300 | number | most passes Nelder-Mead may use |
| PENALTY | 1e6 | number | cost of a set that breaks a limit |

N_SPAN_STEPS and SPAN_SIGMAS in the same block are worked out from the three span values.

# sim_package/spectra.py, clusters.py

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| TRAINING_FILE (spectra.py) | "sdss_training.npz" | file | default training spectra in data/ |
| BRIGHTNESS_WINDOW_NM (spectra.py) | (480.0, 600.0) | number | rest-frame window used to compare galaxy brightnesses |
| EMITTER_EW_NM (spectra.py) | 0.3 | number | Halpha equivalent width above which a galaxy counts as an emitter |
| TEMPLATE_PAD_NM, TEMPLATE_STEP_NM, TEMPLATE_MIN_REST_NM (spectra.py) | 25.0, 0.02, 361.0 | number | extent and sampling of the fit templates |
| SDSS_HALF_RANGE_Z (clusters.py) | 0.001 | number | half-width of the redshift range for a cluster's own SDSS training query |

# Phase2_full_model/run_bullet.py: the design settings

The full assessment imports these, so they apply to every cluster. The exposure time, filter counts, feature and width switch are now in run_simulation.py.

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| LINES | [FEATURE] | list | spectral features tried by run_bullet.py: the one in run_simulation.py. `WHAT_TO_RUN = "features"` makes it every feature |
| TRAIN_ON | "sdss" | choice | "sdss" = the training file. "bullet" = the Bullet members' own spectra |
| EMITTER_FRACTION | None | number / switch | None = measure the share of emission-line galaxies from the members. Or a number from 0 to 1 |
| NOISE_CASE | "as_coded" | choice | which entry of pipeline.NOISE_CASES |
| N_TRAIN, N_DRAWS_TRAIN, TRAIN_SEED | 4, 10, 11 | number | training clusters, noise draws for each, and the random seed |
| N_DRAWS_FINAL, FINAL_SEED | 120, 999 | number | noise draws and seed for the reported numbers |
| N_FINAL | 5 | number | how many of the best sets are tested on the real members |
| PLOT_AT_SETS | (50, 100, 150, 200, 250) | list / switch | run_bullet.py shows the set being tried at these points. **() = no plots** |

# Phase2_full_model/extra_filters_test.py: the break filters

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| BREAK_BANDS_REST_NM | (385, 395), (400, 410) | number | rest-frame bands of the two break filters |
| N_INTERLOPERS, Z_INTERLOPER, N_DRAWS_INTERLOPER | 300, (0.02, 0.35), 20 | number | the non-member galaxies used in the test |
| FLANK_NM, BROAD_SHORT_H | 10.0, 1.0 | number | used only when extra_filters_test.py is run on its own |
| GOF_VETO, GOF_P | False, 0.99 | switch, number | True = also reject fits whose chi-squared is too large. Used only when extra_filters_test.py is run on its own |

# Phase3_testing

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| MEMBER_FILES (cluster_full_assessment.py) | mergers, DESI clusters, SDSS clusters | list | files searched for a cluster's galaxies, in this order |
| MIN_MEMBERS (cluster_full_assessment.py) | 20 | number | fewest member galaxies a cluster needs |
| TIMES_H (exposure_sweep.py) | 12 to 1,000,000 | list | total exposure times of the sweep |
| N_DRAWS (exposure_sweep.py) | 60 | number | noise draws per exposure time in the sweep (the full assessment uses it too) |
| HALF (exposure_sweep.py) | 0.5 | number | a galaxy is "measured" if correct in at least this share of observations |
| N_DRAWS_BINS (training_bins.py) | 60 | number | simulated observations of each training galaxy for the bins |
| MIN_IN_BIN (training_bins.py) | 10 | number | a bin with fewer galaxies than this is flagged |

# Phase1_baseline/check_noise.py and Phase2_full_model/run_pool_cluster.py

| Name | Delivered value | Kind | What it does |
|---|---|---|---|
| TOLERANCE, N_TRIALS, MC_TOLERANCE (check_noise.py) | 0.01, 400, 0.10 | number | tolerances of the noise checks |
| POOL (run_pool_cluster.py) | data/desi_clusters_training.npz | file | default file of cluster galaxies |
| MIN_MEMBERS (run_pool_cluster.py) | 20 | number | fewest member galaxies a cluster needs |
| ALL_LINES (run_pool_cluster.py) | ten features | list | the features `--lines all` runs |
| FLUX_BIN_EDGES (run_pool_cluster.py) | 0, 20, 50, 100, 200, 300 | list | bin edges of the line-flux bins |

# Where the values come from

The source of each value is written beside it in its own file. This section sorts them by how well they are supported.

**From the instrument documentation, a vendor or the client**

| Value | Source |
|---|---|
| wavelength range, mirror diameter, pixel scale, read noise, dark current, focal ratio, seeing | Xu, MSc report (GigaBIT parameters) |
| OPTICS_LOSS 0.93, SKY_MAG 25 | Gia-E defaults. 25 mag/arcsec^2 is the best value measured on SuperBIT (range 18 to 25), so it is a best case |
| FILTER_PEAK 0.80, FILTER_SHAPE, MIN_WIDTH_NM 0.5 | Materion (meeting and datasheet) |
| MAX_FILTERS 10, RANGE_NM, DETECT_SIGMA 3 | requirements F2, F4 / 3.1, 3.2 |
| T_TOTAL_H 48, COSMIC_RAY_FRAME_S 360 | Netterfield, Nov 17: time in units of 12 h, individual exposures of 6 minutes |
| VERR_FRAC 1/3 | Netterfield, Nov 17 (about one third of the rms velocity); adopted by the team Dec 16 |
| BREAK_BANDS_REST_NM | D_n(4000) bands, Balogh et al. 1999 |
| rest wavelengths of the features | vacuum wavelengths; Ca H+K is the midpoint of K 393.48 and H 396.96 nm |

**From the literature, with an assumption**

| Value | Source and assumption |
|---|---|
| COSMIC_RAY_RATE_CM2_S 2.8 | upper value of the FIREBall-2 balloon flight (Hamden et al. 2020). The detector area used to convert it (3.54 cm^2) has not been checked against the datasheet |
| COSMIC_RAY_PIXELS_PER_HIT 7 | typical for Hubble's CCDs (Miles et al. 2021). Not measured for GigaBIT's sensor |
| EMITTER_EW_NM 0.3 | the usual 3 A line between line-emitting and retired galaxies. The reference has not been checked |
| continuum windows of G band, Mg b, Na D, Hbeta | close to the Lick index pseudo-continua (Worthey et al. 1994) |

**Team decisions**

| Value | Decision |
|---|---|
| MAX_WRONG_FRACTION 0.10 | reliability rule, team, Dec 16 |
| MISS_PENALTY_KMS 1000 | form of the cost function (rms + 1000 x missed share) |
| SDSS_HALF_RANGE_Z 0.001 | the team's Bullet query (z 0.295 to 0.297) |
| FLUX_BIN_EDGES | the team's line-flux bins |
| one readout per filter exposure | team, November: sub-exposures are not modelled for read noise |

**Not set by a requirement, a source or a recorded test**

| Value | Note |
|---|---|
| PHOT_APERTURE_DIAM_ARCSEC 3.0 | the largest effect of any value here: dark current x pixels in the aperture is about 95% of the noise variance |
| APERTURE_ENCLOSED_FRAC 1.0 | assumes all of a galaxy's light falls inside the aperture |
| MIN_WIDTH_NM 0.5 against requirement 2.3 | requirement 2.3 as submitted says 0.15 nm; the code uses Materion's 0.5 nm |
| N_MIRRORS 6 | no source written beside it |
| continuum windows of Halpha and Ca H+K, LINE_WIDTH_REST_NM | not from a published source. The windows only set a straight continuum under the feature |
| MIN_MEMBERS 20 | fewest galaxies a cluster needs to be tested on |
| MIN_IN_BIN 10, N_DRAWS_BINS 60 | flag for a thin bin, and sample size of the bins |
| HALF 0.5 | a galaxy counts as measured in the sweep if correct in at least half of the observations |
| N_TRAIN 4, N_DRAWS_TRAIN 10, N_DRAWS_FINAL 120, N_FINAL 5, N_DRAWS 60, N_INTERLOPERS 300, N_DRAWS_INTERLOPER 20 | sample sizes chosen for run time |
| optimizer settings (span scan 1 to 6 sigma in steps of 0.5, SIMPLEX_STEP, XATOL, FATOL, MAXFEV 300, PENALTY) | numerical settings |
| Z_GRID_NSIGMA 3, Z_GRID_STEP, AMBIGUITY_GRID, GRID_STEP_NM, GRID_PAD_WIDTHS, TEMPLATE_PAD_NM, TEMPLATE_STEP_NM | numerical settings |
| TIMES_H, Z_INTERLOPER, FLANK_NM, GOF_P, BROAD_SHORT_H | chosen ranges; the last three are used only when extra_filters_test.py is run on its own |
| training files: 150 clusters, richness 40 or more, 1.5 Mpc, 3,000 km/s, 30 galaxies per cluster | selection used by the data_scripts for the cluster training sets |
| data/clusters.csv | values typed from Richard et al. 2021, Tables 1, 4 and 5; not checked line by line |

Random seeds (TRAIN_SEED 11, FINAL_SEED 999) are arbitrary by nature; they are fixed so that every filter set sees the same redshifts and noise.

# Switches at a glance

| Switch | Where | On / off |
|---|---|---|
| Show plot windows | SHOW_PLOTS, run_simulation.py | True / False |
| One training set or all three | TRAINING, run_simulation.py | a name / "all" |
| Cosmic rays | COSMIC_RAY_RATE_CM2_S, config.py | a rate / 0 |
| Vary individual filter widths | VARY_WIDTHS, run_simulation.py | True / False |
| Emission-line share from the members | EMITTER_FRACTION, run_bullet.py | None / a number |
| Filter shape | FILTER_SHAPE, filters.py | "3cavity" / "gaussian" / "tophat" |
| Progress plots in run_bullet.py | PLOT_AT_SETS, run_bullet.py | a list / () |
| Set a cluster's redshift or dispersion by hand | set_z, set_sigma_v_kms, usable_clusters.csv | a number / blank |
| Published or measured velocity dispersion | PREFER_PUBLISHED_SIGMA_V, run_simulation.py | True / False |

The full assessment always runs both cases (without and with the two break filters) and always runs the exposure sweep.
There is no switch to run one case only or to skip the sweep.

The reported results were produced with the delivered values. Other values of these switches have not been re-run in this layout.
