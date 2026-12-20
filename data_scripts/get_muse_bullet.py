import io
import re

import numpy as np
import pandas as pd
import requests
import astropy.io.fits as fits
from astropy.table import Table
import matplotlib.pyplot as plt

# MUSE spectra extracted from the "Bullet cluster" datacube (Johan Richard / CRAL, Lyon).
# Spectra are 1D FITS files named spec_<ID>_<variant>.fits, with no live query API
# (unlike SDSS) -- everything is fetched by constructing the URL directly.
BASE_URL = "https://cral-perso.univ-lyon1.fr/labo/perso/johan.richard/MUSE_Cubes/Bullet_final_catalog/"
SPECTRA_URL = BASE_URL + "spectra/"
CATALOG_URL = BASE_URL + "BULLET_v1.0.fits"

VARIANTS = ["noweight", "noweight_skysub", "sky", "weight", "weight_skysub"]
DEFAULT_VARIANT = "weight_skysub"  # sky-subtracted, variance-weighted extraction

# Specific "P" catalog targets of interest
#T These are the P IDs that have been confirmed to be cluster members (z~0.3) by spectroscopy.
TARGET_P_IDS = [
    1, 2, 5, 7, 8, 9, 52, 58, 66, 79, 108, 116, 169, 173, 183, 203, 204, 214,
    248, 259, 267, 271, 272, 363, 371, 411, 412, 422, 431, 445, 446, 479, 482,
    524, 539, 540, 575, 587, 594, 631, 635, 647, 656, 671, 686, 697, 703, 740,
    771, 773, 774, 779, 789, 815, 818, 822, 823, 845, 858, 859, 860, 861,
]

def list_available_ids(variant=DEFAULT_VARIANT):
    '''Scrape the spectra directory listing for all target IDs (e.g. "M1", "P23")
    that have a FITS file for the given variant.'''

    resp = requests.get(SPECTRA_URL)
    resp.raise_for_status()

    pattern = re.compile(rf"spec_(\w+)_{variant}\.fits")
    ids = sorted(set(pattern.findall(resp.text)))
    return ids

def get_catalog():
    '''Download the Bullet cluster reference catalog (RA, DEC, redshift, etc.)
    and return it as a pandas DataFrame.

    Note: the catalog's "iden"/"idfrom" columns have not been confirmed to map
    directly onto the spectrum filename IDs (e.g. "M1", "P23") -- no README was
    found describing that link, so treat any join between the two as unverified.'''

    resp = requests.get(CATALOG_URL)
    resp.raise_for_status()

    table = Table.read(io.BytesIO(resp.content))
    return table.to_pandas()


def get_spectrum(id_label, variant=DEFAULT_VARIANT):
    '''Download and parse one spectrum (e.g. id_label="M1") into wavelength,
    flux, and variance arrays. The FITS layout (produced by MPDAF) is:
      HDU 0: PRIMARY, no data
      HDU 1: DATA  -- 1D flux array, linear wavelength WCS in the header
      HDU 2: STAT  -- 1D variance array, same shape/WCS as DATA'''

    url = f"{SPECTRA_URL}spec_{id_label}_{variant}.fits"
    resp = requests.get(url)
    resp.raise_for_status()

    with fits.open(io.BytesIO(resp.content)) as hdul:
        data_hdr = hdul["DATA"].header
        flux = hdul["DATA"].data.astype(float)
        var = hdul["STAT"].data.astype(float)

    n = data_hdr["NAXIS1"]
    crval1 = data_hdr["CRVAL1"]
    crpix1 = data_hdr["CRPIX1"]
    cdelt1 = data_hdr["CDELT1"]
    wave = crval1 + (np.arange(n) - (crpix1 - 1)) * cdelt1  # Angstrom, air wavelength

    return {
        "id": id_label,
        "wave": wave,
        "flux": flux,
        "var": var,
    }

def get_spectrum_dat(id_label, variant=DEFAULT_VARIANT):
    '''Download and parse one spectrum from its ASCII .dat file (only available
    for the "weight" and "weight_skysub" variants). Each row is
    wavelength[A]  flux  variance, on the same grid as the FITS DATA/STAT HDUs.'''

    url = f"{SPECTRA_URL}spec_{id_label}_{variant}.dat"
    resp = requests.get(url)
    resp.raise_for_status()

    wave, flux, var = np.loadtxt(io.StringIO(resp.text), unpack=True)

    return {
        "id": id_label,
        "wave": wave,
        "flux": flux,
        "var": var,
    }


def get_target_p_spectra(p_ids=TARGET_P_IDS, variant=DEFAULT_VARIANT):
    '''Download spectra for a specific list of "P" target IDs, skipping any
    that fail to download (e.g. missing on the server). Returns a dict keyed
    by the full id label (e.g. "P1") mapping to the spectrum dict.'''

    spectra = {}
    for p_id in p_ids:
        id_label = f"P{p_id}"
        try:
            spectra[id_label] = get_spectrum_dat(id_label, variant=variant)
        except requests.HTTPError as e:
            print(f"missing {id_label}: {e}")
    return spectra


#----------------------------------------------------------------------

if __name__ == "__main__":
    target_spectra = get_target_p_spectra()
    print(f"downloaded {len(target_spectra)} of {len(TARGET_P_IDS)} target P spectra")

    first_id = next(iter(target_spectra))
    test_spectrum = target_spectra[first_id]
    print(f"id={test_spectrum['id']}  n_pix={len(test_spectrum['wave'])}  "
          f"wave range=({test_spectrum['wave'][0]:.1f}, {test_spectrum['wave'][-1]:.1f}) A")

    plt.figure(figsize=(10, 4))
    plt.plot(test_spectrum["wave"], test_spectrum["flux"], color="black", lw=0.8)
    plt.xlabel("Observed Wavelength (A)")
    plt.ylabel("Flux")
    plt.title(f"MUSE Bullet cluster spectrum {test_spectrum['id']}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    
    