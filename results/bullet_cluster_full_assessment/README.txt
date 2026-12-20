Bullet (MUSE) full assessment: narrow Ca H+K filters without and with the two break filters
Made by  python3 -m Phase3_testing.cluster_full_assessment Bullet all  (see that file's first lines for what it does)

48 member galaxies, MUSE spectra (bullet_data/bullet_dataset); mean z 0.2970, sigma_v 1217 km/s; a velocity is correct within sigma_v/3 = 406 km/s; median brightness 1.0 x the Bullet members'

FOLDERS
  filter_set/                    one folder per training set: layouts_tested.csv, and with_break/ and without_break/, each with chosen_set.png (the filters over the members' spectra), filters.csv (every filter with exposure and signal-to-noise), values.txt, requirements.csv
  plots/                         training_comparison.png: the filter set of each training set, without and with the break filters. The folders below hold one file per training set and case (with_break, without_break)
  plots/redshifts/               detected against actual redshift
  plots/sweeps/                  galaxies measured as the exposure grows
  plots/velocity_errors/         error of every reported velocity
  plots/with_vs_without_break/   <training set>_filter_sets.png (the two sets on the same wavelength axis) and _sweeps.png (the two sweeps on the same axes)
  galaxies/                      <training set>_<case>_galaxies.csv (every galaxy: actual and detected redshift, how often it is measured, signal-to-noise), _one_observation.csv (one simulated 48 h observation), and <training set>_with_vs_without_break_galaxies.csv (each galaxy in both cases)
  tables/                        <training set>_with_vs_without_break.csv and .txt (what changed), <training set>_<case>_exposure_sweep.csv; training_comparison.csv and .txt (the training sets side by side)
  full_output/                   <training set>_summary.txt (everything the run printed) and _run.json (every number, for other scripts)

RESULTS (48 members; per 48 h observation)
  Trained on SDSS field galaxies at the Bullet's redshift  ->  filter_set/sdss_field/
    Without the Break Filters: 8 narrow filters alone; narrow filters 504.32 to 520.91 nm; 6.0 h per filter
      8.3 of 48 measured correctly (17%), 8.2% of reported wrong, rms error 140 km/s, 1.70% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 25 at 960 h, 45 at 10,000 h
      requirements with a limit: all pass
    With the Two Break Filters: the same 8 narrow + 2 break filters; narrow filters 504.32 to 520.91 nm; 4.8 h per filter
      7.3 of 48 measured correctly (15%), 7.2% of reported wrong, rms error 134 km/s, 0.12% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 24 at 960 h, 40 at 10,000 h
      requirements with a limit: all pass
    What changed: tables/sdss_field_with_vs_without_break.txt

  Trained on SDSS galaxies in clusters  ->  filter_set/sdss_clusters/
    Without the Break Filters: 8 narrow filters alone; narrow filters 505.04 to 520.19 nm; 6.0 h per filter
      8.2 of 48 measured correctly (17%), 10.9% of reported wrong, rms error 144 km/s, 2.68% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 25 at 960 h, 45 at 10,000 h
      requirements with a limit: FAILED: 3.4 wrong velocities among those reported
    With the Two Break Filters: 6 narrow + 2 break, designed together; narrow filters 507.09 to 518.15 nm; 6.0 h per filter
      7.5 of 48 measured correctly (16%), 7.7% of reported wrong, rms error 138 km/s, 0.23% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 24 at 960 h, 39 at 10,000 h
      requirements with a limit: all pass
    What changed: tables/sdss_clusters_with_vs_without_break.txt

  Trained on DESI galaxies in clusters  ->  filter_set/desi_clusters/
    Without the Break Filters: 8 narrow filters alone; narrow filters 505.11 to 520.13 nm; 6.0 h per filter
      8.7 of 48 measured correctly (18%), 9.4% of reported wrong, rms error 151 km/s, 3.20% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 26 at 960 h, 45 at 10,000 h
      requirements with a limit: all pass
    With the Two Break Filters: 8 narrow + 2 break, designed together; narrow filters 504.45 to 520.78 nm; 4.8 h per filter
      7.6 of 48 measured correctly (16%), 7.8% of reported wrong, rms error 155 km/s, 0.23% of non-members given a velocity
      galaxies measured in at least half of the observations: 8 at 48 h, 24 at 960 h, 43 at 10,000 h
      requirements with a limit: all pass
    What changed: tables/desi_clusters_with_vs_without_break.txt

