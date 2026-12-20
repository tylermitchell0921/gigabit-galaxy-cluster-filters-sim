"""All configuration settings for the simulation. Change values here, not in other files."""
import os
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GIGABIT_DIR = os.path.join(REPO, "GigaBIT_package")
DATA_DIR = os.path.join(REPO, "data")

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
# wavelengths for GigaBIT
WAVELENGTH_MIN_NM = 300         # GigaBIT wavelength floor (Xu)
WAVELENGTH_MAX_NM = 1000        # GigaBIT wavelength ceiling (Xu)
WAVELENGTH_STEP_NM = 0.01       # grid error must keep simulated vs analytic SNR within 0.01 mag or ~0.92% per filter (Req 5.5), (Xu)
N_WAVELENGTH = int(round((WAVELENGTH_MAX_NM - WAVELENGTH_MIN_NM) / WAVELENGTH_STEP_NM)) + 1
WAVELENGTH = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, N_WAVELENGTH)

# telescope and camera parameters for GigaBIT
APERTURE_M = 1.34               # telescope mirror diameter (Xu)
PIXEL_SCALE_ARCSEC = 0.033      # arcsec per pixel (Xu)
READ_NOISE_E = 2.1              # e- per pixel per readout (Xu)
DARK_CURRENT_E_S = 0.005        # e- per pixel per second (Xu)
N_MIRRORS = 6                   # number of mirrors
OPTICS_LOSS = 0.93              # optical design light loss (Gia-E throughput)
SYSTEMATIC_MAG = 0.01           # systematic error floor (Xu). Kept for reference: not applied anywhere in sim_package
SKY_MAG = 25                    # mag/arcsec^2, Gia-E default
SEEING_ARCSEC = 0.1             # (Xu). The galaxy runs use the fixed aperture below; this is only used by Phase1_baseline/test_match_emma_noise.py
FOCAL_RATIO = 13.0              # f/13 effective focal ratio of the telescope (Xu)

# cosmic rays (used in noise.py). A pixel hit during a frame is discarded for that frame.
COSMIC_RAY_RATE_CM2_S = 2.8     # hits per cm^2 of sensor per second at float altitude. 0 switches cosmic rays off.
                                # FIREBall-2's balloon flight measured 5-10 hits per second on its CCD (Hamden et al. 2020, ApJ 898, 170);
                                # this is the upper value over that CCD's 3.54 cm^2 (CCD201-20 area: check against the datasheet).
                                # For comparison, Hubble in orbit sees 0.68 (WFC3/IR Instrument Handbook).
COSMIC_RAY_PIXELS_PER_HIT = 7   # pixels spoiled by one hit: typical for Hubble's CCDs (Miles et al. 2021, arXiv 2006.00909).
                                # Not measured for GigaBIT's IMX811 sensor, whose pixels are smaller and thinner: an assumption.
COSMIC_RAY_FRAME_S = 360.0      # length of one frame [s]. A hit spoils a pixel for the frame it lands in, not for the whole exposure, so the
                                # loss is worked out per frame. 6 minutes: "indiv exposures 6 mins" (Barth, Nov 17 meeting notes).
                                # None = one frame per filter exposure. Only the cosmic-ray loss uses this: read noise is still counted
                                # once per filter (the team's November decision not to model sub-exposures).

# aperture settings (switch between Emma's code check and galaxy simulations)
# PHOT_APERTURE_DIAM_ARCSEC = 2.04 * SEEING_ARCSEC   # Emma check (Gia-E functions.py line 54)
# APERTURE_ENCLOSED_FRAC = 1.0                       # Gia-E assumes all star light is in the aperture
PHOT_APERTURE_DIAM_ARCSEC = 3.0   # galaxy runs. Team choice: not set by a requirement or a source
APERTURE_ENCLOSED_FRAC = 1.0       # galaxy runs. Assumes all of a galaxy's light falls inside the aperture
# ===================== END OF USER INPUTS =====================