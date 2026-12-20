"""Flux calculator for GigaBIT. Adapted from Gia-E function SNR_GigaBIT in GigaBIT_package/GigaBIT_package/Gia_E/functions.py"""
"""This turns light into electrons per second through each filter, for noise.py"""
"""Inputs: galaxy spectrum, filter transmissions, system throughput. Outputs: electrons per second for each filter"""

import numpy as np
from astropy.constants import h, c
from sim_package import config

wavelength = config.WAVELENGTH
speed_of_light = c

#calulate the flux through each filter, given the galaxy spectrum, filter transmissions, and GigaBIT throughput
def flux_filters(fnu, filters, throughput):
    filters = np.atleast_2d(filters)    #works for single filter or multiple filters

    #telescope parameters
    telescope_aperture = config.APERTURE_M  # m
    area = np.pi * (telescope_aperture/2) ** 2  # m^2

    #calculate galaxy signal
    flambda = fnu * speed_of_light.value / (wavelength * 1e-9)**2
    E_photon = h.value * speed_of_light.value / (wavelength * 1e-9)
    N_lambda = flambda / E_photon
    e_rate = np.sum(
        N_lambda * throughput * filters * area * np.gradient(wavelength * 1e-9), axis=1)
    
    return e_rate

#sky signal helper
def sky_fnu(sky_mag=config.SKY_MAG):
    #convert sky mag to fnu
    fnu_sky = np.zeros(len(wavelength))
    for i in range (len(wavelength)):
        fnu_sky[i] = 3.631e-23 * 10**(-0.4 * sky_mag)   # [W/m^2/Hz per arcsec^2]

    return fnu_sky

# ---------------------------------------------------------------------------------------------------------------
# Fast versions for the optimizer. Same integral as flux_filters, but on a small
# wavelength grid around the filter set instead of the full 300-1000 nm grid, and for many spectra at once.
_throughput_cache = None

def throughput_at(lam_nm):
    """GigaBIT throughput (QE x mirrors x optics loss) interpolated onto any wavelength grid [nm]."""
    global _throughput_cache
    if _throughput_cache is None:
        from sim_package.throughput import get_throughput
        _throughput_cache = get_throughput()
    return np.interp(lam_nm, wavelength, _throughput_cache)

def e_rate_local(lam_nm, flam, filters):
    """Electrons per second through each filter.

    lam_nm  : evenly spaced wavelength grid [nm], shape (n_lam,)
    flam    : spectrum f_lambda [W/m^2/m] on that grid, shape (n_lam,) or (n_spectra, n_lam)
    filters : filter transmissions on that grid, shape (n_filters, n_lam)
    returns : e-/s, shape (n_filters,) or (n_spectra, n_filters)
    """
    lam_m = lam_nm * 1e-9
    area = np.pi * (config.APERTURE_M / 2) ** 2                       # m^2
    photons_per_joule = lam_m / (h.value * speed_of_light.value)      # 1 / photon energy
    weight = throughput_at(lam_nm) * photons_per_joule * area * (lam_m[1] - lam_m[0])
    return np.asarray(flam) @ (filters * weight).T

def sky_e_rate(lam_nm, filters, sky_mag=config.SKY_MAG):
    """Sky electrons per second per square arcsecond through each filter (flat f_nu sky, as in sky_fnu)."""
    fnu = 3.631e-23 * 10 ** (-0.4 * sky_mag)                          # W/m^2/Hz per arcsec^2
    flam = fnu * speed_of_light.value / (lam_nm * 1e-9) ** 2
    return e_rate_local(lam_nm, flam, filters)