"""Check noise.py matches Gia-E SNR_GigaBIT SNR1"""

import numpy as np
from astropy.constants import h, c
import astropy.units as auni
from sim_package.noise import SNR_filters
from sim_package import config
# This test compares noise.py with Emma's Gia-E formula, so it uses her settings: her aperture (2.04 x seeing) instead of the
# 3 arcsec galaxy aperture of config.py, and no cosmic rays (Gia-E has none). Added Dec 19: with config.py's galaxy
# settings the test fails by design.
config.PHOT_APERTURE_DIAM_ARCSEC = 2.04 * config.SEEING_ARCSEC
config.COSMIC_RAY_RATE_CM2_S = 0.0

wavelength = np.arange(300,1001,1)*10 #Angstrom

#emma's code check
def emma_SNR(time, mag, sky_mag, filter_data, seeing=0.1):
    """
    Calculates the SNR and magnitude uncertainty from observation given time and filter
    """
    # ---------Calculation settings-----------
    
    # In put time is in hour, convert to seconds
    time1 = time*3600 #s
    speed_of_light = c.to(auni.AA/auni.s)
    throughput = filter_data
    
    # --------telescope settings---------
    Telescope_aperture = 1.34 #m
    area = np.pi*(Telescope_aperture/2)**2 #m^2
    aperture = np.pi*(2.04*seeing/2)**2 # seeing was assumed to be 0.1
    RON = 2.1  
    dark = 0.005*time1 #electron/pixel/s

    arcsec_per_pix = 0.033
    n_pix = aperture/(arcsec_per_pix**2)

    #============SNR calculation==============

    #-------------star signal--------------
    fnu = 3.631e-23 * 10**(-0.4 * mag)
    flambda = fnu * speed_of_light.value / (wavelength * 1e-10)**2
    E_photon = h.value * speed_of_light.value / (wavelength * 1e-10)
    N_lambda = flambda / E_photon
    photon_rate = np.sum(
        N_lambda * throughput * area * np.gradient(wavelength * 1e-10))
    signal = photon_rate*time1 #photon number

    #-----------sky background----------
    fnu_sky = 3.631e-23 * 10**(-0.4 * sky_mag)
    flambda_sky = fnu_sky * speed_of_light.value / (wavelength * 1e-10)**2
    N_lambda_sky = flambda_sky / E_photon
    photon_rate_sky = np.sum(
        N_lambda_sky * throughput * area * np.gradient(wavelength * 1e-10))
    sky_signal = photon_rate_sky*time1*aperture

    #------------noise calculation---------
    noise = (signal+sky_signal+(dark+RON**2)*n_pix)**0.5
    # SNR without considering systematic error
    SNR1 = signal/noise # ratio of number of electrons went in

    return SNR1, photon_rate, photon_rate_sky

throughput = np.where((wavelength >= 6000) & (wavelength <= 7000), 1.0, 0.0)

times = np.logspace(-4, 1, 50)      # hours; Gia-E boundary() time grid (functions.py line 321)
mags = [23, 25, 27, 28]             # magnitudes used in Xu's runs (Simulated data/, Fig. 2.3)
sky_mag = 25                        # mag/arcsec^2, best SuperBIT value (Xu Sec. 2.2)

# Step 1: Run Emma's code and get rates and SNRs
snr_emma, rates, rates_sky, cases_t = [], [], [], []
for mag in mags:
    for t_h in times:
        s, r, r_sky = emma_SNR(t_h, mag, sky_mag, throughput)
        snr_emma.append(s)
        rates.append(r)
        rates_sky.append(r_sky)
        cases_t.append(t_h)

snr_emma = np.array(snr_emma)
cases_t = np.array(cases_t)

# Step 2: Run ours on her rates
snr_ours, _, _ = SNR_filters(rates, rates_sky, cases_t*3600)

# Step 3: Compare the two SNRs
diff = np.abs(snr_ours/snr_emma - 1)
print(f"worst difference over {len(diff)} cases: {diff.max():.1e}")
tolerance = 10**(0.4*0.01) - 1     # 0.01 mag as a fraction
if diff.max() < tolerance:
    print("PASS: noise.py matches Gia-E SNR1")
else:
    print("FAIL: does not match Gia-E within 0.01 mag")