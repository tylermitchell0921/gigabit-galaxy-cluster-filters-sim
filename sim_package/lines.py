"""lines.py - the spectral features the sim can use, and how to separate a feature from the continuum around it.
"""
import numpy as np
from sim_package.filters import LINE_REST_NM


# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
CONTINUUM_WINDOWS_NM = {
    "Halpha": ((651.00, 654.00), (660.00, 663.00)),
    "Ca H+K": ((390.60, 392.20), (398.20, 399.80)),
    "G band": ((426.76, 428.38), (432.01, 433.63)),
    "Mg b":   ((514.41, 516.28), (519.28, 520.78)),
    "Na D":   ((586.06, 587.56), (592.21, 594.81)),
    "Hbeta":  ((482.79, 484.79), (487.66, 489.16)),
    "OII":    ((369.00, 371.00), (374.50, 376.50)),
    "OIII":   ((497.50, 499.50), (502.00, 504.00)),
    "NII":    ((655.50, 656.00), (660.00, 662.00)),
    "SII":    ((669.00, 670.50), (674.50, 676.50)),
}
# ===================== END OF USER INPUTS =====================


def split_line(wave_rest_nm, flux, line):
    """Split a rest-frame spectrum into continuum and feature, so that  flux = continuum - feature.

    continuum : the spectrum with the feature filled in by a straight line between the two windows
    feature   : what the feature removes (positive for absorption, negative for emission); zero outside the feature
    """
    (b0, b1), (r0, r1) = CONTINUUM_WINDOWS_NM[line]
    blue = (wave_rest_nm > b0) & (wave_rest_nm < b1)
    red = (wave_rest_nm > r0) & (wave_rest_nm < r1)
    x_blue, y_blue = wave_rest_nm[blue].mean(), flux[blue].mean()
    x_red, y_red = wave_rest_nm[red].mean(), flux[red].mean()
    straight = y_blue + (y_red - y_blue) * (wave_rest_nm - x_blue) / (x_red - x_blue)
    inside = (wave_rest_nm > b1) & (wave_rest_nm < r0)
    feature = np.where(inside, straight - flux, 0.0)
    return flux + feature, feature