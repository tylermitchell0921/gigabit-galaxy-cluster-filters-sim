"""GigaBIT telescope throughput (QE x mirrors x optics loss) on the config wavelength grid."""
"""Adapted from Emma's GigaBIT_package/1-filter_creation/1-filter_creation.ipynb"""
"""Input is none. Output is throughput, a fraction 0-1 at each wavelength in config.WAVELENGTH."""

import os
import numpy as np
from sim_package import config

#throughput
def get_throughput():
    wavelength = config.WAVELENGTH
    # ----------Camera QE curve--------------
    QE_path = os.path.join(config.GIGABIT_DIR, 'IMX811_Response.csv')
    QE_wavelength,_,_,QE= np.loadtxt(QE_path,dtype = 'float',delimiter=',',skiprows=1,unpack=True)
    QE = QE/100 # convert from percentage unit to normalized unit
    #interpolate to standard wavelength
    QE_interp = np.interp(wavelength,QE_wavelength,QE,left=0.0,right=0.0)

    # ---------Mirror Reflection curve---------------
    Mirror_path = os.path.join(config.GIGABIT_DIR, 'mirror_coating_R_data.csv')
    w1,mirror_reflection = np.loadtxt(Mirror_path,dtype='float',delimiter=',',
                                            skiprows=1,unpack=True)
    #interpolate to standard wavelength
    mirror_interp = np.interp(wavelength,w1,mirror_reflection,left=0.0,right=0.0)
    #there are 6 mirrors in total for optical design, reflection to the power of 6
    mirror = mirror_interp**config.N_MIRRORS

    # --------------Calculate total throughput -----------------------
    #Total throughput consider filter transmission, camera QE, mirror reflection and photon loss rate
    #There is about 7% loss of photons due to the optical system design, where some of the light might get blocked.
    #throughput = camera QE x mirror reflection x photon loss (filter applied in flux.py)
    throughput = QE_interp * mirror * config.OPTICS_LOSS
    return throughput