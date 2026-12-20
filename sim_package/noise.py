"""Noise model for GigaBIT. Adapted from Gia-E function SNR_GigaBIT in GigaBIT_package/GigaBIT_package/Gia_E/functions.py"""
"""This takes the output of flux.py and calculates the SNR for each filter, given the exposure time"""
"""Inputs are galaxy flux, sky flux, and exposure time. Outputs are SNR, signal, and noise for each filter"""

import numpy as np
from sim_package import config

#given light at each filter, how noisy is measurement
#values taken from flux.py. flux.py must produce the following
#e_rate: galaxy electrons per second inside the spectrum's aperture [e-/s]
#e_sky: sky electrons per second per square arcsecond [e-/s/arcsec^2]
def SNR_filters(e_rate, e_sky, time1):
    e_rate = np.asarray(e_rate, dtype=float)
    e_sky = np.asarray(e_sky, dtype=float)
    time1 = np.asarray(time1, dtype=float)
    aperture = np.pi*(config.PHOT_APERTURE_DIAM_ARCSEC/2)**2    # arcsec^2
    RON = config.READ_NOISE_E                   # e- RMS per pixel per readout
    dark = config.DARK_CURRENT_E_S * time1      # e-/pixel for the whole exposure
    arcsec_per_pix = config.PIXEL_SCALE_ARCSEC  # arcsec/pixel
    n_pix = aperture/(arcsec_per_pix**2)      # number of pixels in aperture

    #signal
    signal = e_rate*time1*config.APERTURE_ENCLOSED_FRAC   # source e- in aperture
    sky_signal = e_sky*time1*aperture                     # sky e- in aperture

    #noise
    #cosmic rays: a pixel hit during a frame is discarded for that frame, and the
    #aperture sum is scaled up for what is missing. The signal is then unchanged on average and the variance grows
    #by 1/good, where good is the share of pixels not hit in one frame (config.COSMIC_RAY_FRAME_S).
    pixel_m = config.PIXEL_SCALE_ARCSEC/206264.806*config.FOCAL_RATIO*config.APERTURE_M   # pixel size from the plate scale (2.79 um)
    frame = time1 if config.COSMIC_RAY_FRAME_S is None else np.minimum(time1, config.COSMIC_RAY_FRAME_S)   # a hit costs one frame, not the whole exposure
    hits_per_pixel = config.COSMIC_RAY_RATE_CM2_S*config.COSMIC_RAY_PIXELS_PER_HIT*(pixel_m*100)**2*frame
    good = np.exp(-hits_per_pixel)              # fraction of the aperture's pixels never hit (Poisson)
    noise = ((signal+sky_signal+(dark+RON**2)*n_pix)/good)**0.5

    #SNR with no systematic error
    SNR = signal/noise # ratio of number of electrons went in
    return SNR, signal, noise

if __name__ == "__main__":
    #change these values to test different scenarios
    SNR, signal, noise = SNR_filters([1000, 0.01], [1, 1], 3600)
    print("SNR   ", SNR)
    print("signal", signal)
    print("noise ", noise)