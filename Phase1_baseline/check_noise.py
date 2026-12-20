"""check_noise.py - check that the signal and noise are computed correctly, and show where the noise comes from.
Run from the repo root:   python3 -m Phase1_baseline.check_noise           (about 20 s; needs outputs/chosen_filter_set.csv)

1. Lists every telescope and camera value the simulation uses, and which file uses it. All come from config.py.
2. Electrons per second from a source of known brightness, computed two independent ways:
     the simulation (flux.e_rate_local) against astropy's unit conversion from f_nu to photons.
3. The noise formula (noise.SNR_filters) against a pixel-by-pixel Monte Carlo of the same aperture: Poisson counts for
   source, sky and dark current in every pixel, Gaussian read noise, and cosmic-ray hits that remove pixels.
4. The noise budget of the chosen filter set for the brightest and the median Bullet galaxy.
"""
import os
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.constants import h, c
from sim_package import config
from sim_package.filters import transmission, local_grid, FILTER_PEAK, FILTER_SHAPE
from sim_package.flux import e_rate_local, sky_e_rate, throughput_at
from sim_package.noise import SNR_filters
from sim_package.spectra import load_bullet, brightness
from Phase2_full_model.run_bullet import T_TOTAL_H

# ===================== USER INPUTS: these values can be changed (all are listed in USER_INPUTS.md) =====================
TOLERANCE = 0.01              # the two flux calculations must agree to 1% (Req 5.5 asks for 0.01 mag, about 0.92%)
N_TRIALS = 400                # Monte Carlo apertures; the scatter of a standard deviation from N trials is 1/sqrt(2N) = 3.5%
MC_TOLERANCE = 0.10
# ===================== END OF USER INPUTS =====================


# Run the checks listed at the top of this file on the chosen filter set, and print pass or fail for each.
def main():
    chosen = pd.read_csv(os.path.join(config.REPO, "outputs", "chosen_filter_set.csv"))
    edges = np.append(chosen["lower_edge_nm"].to_numpy(float), chosen["upper_edge_nm"].iloc[-1])
    n = len(edges) - 1
    t = T_TOTAL_H * 3600.0 / n
    lam = local_grid(edges)
    T = transmission(edges, lam)
    ap = np.pi * (config.PHOT_APERTURE_DIAM_ARCSEC / 2) ** 2
    n_pix = ap / config.PIXEL_SCALE_ARCSEC ** 2
    pixel_um = config.PIXEL_SCALE_ARCSEC / 206264.806 * config.FOCAL_RATIO * config.APERTURE_M * 1e6
    frame = t if config.COSMIC_RAY_FRAME_S is None else min(t, config.COSMIC_RAY_FRAME_S)      # a hit costs a pixel one frame (as noise.py)
    good = np.exp(-config.COSMIC_RAY_RATE_CM2_S * config.COSMIC_RAY_PIXELS_PER_HIT * (pixel_um * 1e-4) ** 2 * frame)

    print("1. Telescope and camera values (all read from sim_package/config.py)")
    rows = [("mirror diameter", f"{config.APERTURE_M} m", "flux.py: collecting area " + f"{np.pi * (config.APERTURE_M / 2) ** 2:.3f} m^2 (no separate central obstruction; see optics loss)"),
            ("camera QE curve", "IMX811_Response.csv", f"throughput.py; total throughput at {edges.mean():.0f} nm = {throughput_at(np.array([edges.mean()]))[0]:.3f}"),
            ("mirrors", f"{config.N_MIRRORS} x mirror_coating_R_data.csv", "throughput.py"),
            ("optics loss", f"{config.OPTICS_LOSS}", "throughput.py (Xu: about 7% of the light is lost or blocked in the optics)"),
            ("filter peak and shape", f"{FILTER_PEAK}, {FILTER_SHAPE}", "filters.py (Materion)"),
            ("pixel scale", f"{config.PIXEL_SCALE_ARCSEC} arcsec/px", f"noise.py: {n_pix:.0f} pixels in the aperture"),
            ("measurement aperture", f"{config.PHOT_APERTURE_DIAM_ARCSEC} arcsec diameter", f"noise.py: {ap:.2f} arcsec^2 of sky; all the galaxy's light assumed inside (fraction {config.APERTURE_ENCLOSED_FRAC})"),
            ("read noise", f"{config.READ_NOISE_E} e-/px", "noise.py, once per filter exposure (one readout)"),
            ("dark current", f"{config.DARK_CURRENT_E_S} e-/px/s", "noise.py"),
            ("sky brightness", f"{config.SKY_MAG} AB mag/arcsec^2", "flux.py, the same at every wavelength (no airglow lines)"),
            ("focal ratio", f"f/{config.FOCAL_RATIO}", f"noise.py: pixel size {pixel_um:.2f} um, for the cosmic-ray rate per pixel"),
            ("cosmic rays", f"{config.COSMIC_RAY_RATE_CM2_S} hits/cm^2/s x {config.COSMIC_RAY_PIXELS_PER_HIT} px", f"noise.py: {100 * (1 - good):.2f}% of pixels lost per {frame / 60:.0f}-minute frame"),
            ("seeing", f"{config.SEEING_ARCSEC} arcsec", "NOT USED (the aperture is fixed at the value above)"),
            ("systematic floor", f"{config.SYSTEMATIC_MAG} mag", "NOT USED (Gia-E adds it for stars; it would only matter above S/N of about 100)")]
    for name, value, where in rows:
        print(f"   {name:22s} {value:32s} {where}")
    print(f"   exposure: {T_TOTAL_H:.0f} h shared by {n} filters = {t / 3600:.2f} h each")

    print("\n2. Electrons per second from a flat-spectrum source of AB magnitude 20, two ways")
    fnu = 3631e-26 * 10 ** (-0.4 * 20.0)                                   # W/m^2/Hz
    flam = fnu * c.value / (lam * 1e-9) ** 2                               # W/m^2/m
    sim = e_rate_local(lam, flam, T)
    photons = (fnu * u.W / u.m**2 / u.Hz).to(u.photon / u.m**2 / u.s / u.nm, u.spectral_density(lam * u.nm)).value
    area = np.pi * (config.APERTURE_M / 2) ** 2
    indep = np.array([np.trapezoid(photons * Tk * throughput_at(lam), lam) for Tk in T]) * area
    worst = np.max(np.abs(sim / indep - 1))
    print(f"   simulation : {np.round(sim, 3)}")
    print(f"   astropy    : {np.round(indep, 3)}")
    print(f"   largest difference {100 * worst:.3f}%  ->  {'PASS' if worst < TOLERANCE else 'FAIL'} (limit {100 * TOLERANCE:.0f}%)")
    sky_sim = sky_e_rate(lam, T) * ap
    sky_ind = indep * 10 ** (-0.4 * (config.SKY_MAG - 20.0)) * ap
    worst_sky = np.max(np.abs(sky_sim / sky_ind - 1))
    print(f"   sky in the aperture, largest difference {100 * worst_sky:.3f}%  ->  {'PASS' if worst_sky < TOLERANCE else 'FAIL'}")

    cluster = load_bullet()
    order = np.argsort(brightness(cluster))
    cases = {"brightest galaxy": order[-1], "median galaxy": order[len(order) // 2]}
    e_sky = sky_e_rate(lam, T)

    print(f"\n3. Noise formula against a pixel-by-pixel Monte Carlo ({N_TRIALS} apertures of {n_pix:.0f} pixels, filter 1)")
    rng = np.random.default_rng(5)
    npx = int(round(n_pix))
    ok = True
    for name, i in cases.items():
        wave, flux = cluster.rest[i]
        rate = e_rate_local(lam, np.interp(lam, wave * (1 + cluster.z[i]), flux), T)
        _, signal, noise = SNR_filters(rate, e_sky, t)
        per_px = (signal[0] + e_sky[0] * t * ap) / npx + config.DARK_CURRENT_E_S * t         # source spread evenly: only the total matters
        background = e_sky[0] * t * ap + config.DARK_CURRENT_E_S * t * npx
        est = np.empty(N_TRIALS)
        for k in range(N_TRIALS):
            px = rng.poisson(per_px, npx) + config.READ_NOISE_E * rng.standard_normal(npx)
            kept = rng.random(npx) < good
            est[k] = px[kept].sum() * npx / kept.sum() - background
        print(f"   {name:17s}: formula {noise[0]:8.1f} e-, Monte Carlo {est.std(ddof=1):8.1f} e-; mean signal {est.mean():8.0f} against {signal[0]:8.0f} e-  ->  "
              f"{'PASS' if abs(est.std(ddof=1) / noise[0] - 1) < MC_TOLERANCE else 'FAIL'}")
        ok &= abs(est.std(ddof=1) / noise[0] - 1) < MC_TOLERANCE

    print(f"\n4. Noise budget per filter ({t / 3600:.1f} h): electrons in the aperture, and each term's share of the variance")
    dark = config.DARK_CURRENT_E_S * t * n_pix
    read = config.READ_NOISE_E ** 2 * n_pix
    for name, i in cases.items():
        wave, flux = cluster.rest[i]
        rate = e_rate_local(lam, np.interp(lam, wave * (1 + cluster.z[i]), flux), T)
        snr, signal, noise = SNR_filters(rate, e_sky, t)
        sky = e_sky * t * ap
        total = signal + sky + dark + read
        print(f"   {name}: source {np.median(signal):.0f} e-, sky {np.median(sky):.0f}, dark current {dark:.0f}, read noise^2 {read:.0f}; "
              f"noise {np.median(noise):.0f} e-, S/N per filter {np.median(snr):.1f}")
        print(f"      share of the variance: source {100 * np.median(signal / total):.1f}%, sky {100 * np.median(sky / total):.1f}%, "
              f"dark current {100 * np.median(dark / total):.1f}%, read noise {100 * np.median(read / total):.1f}%; "
              f"cosmic rays raise the noise by {100 * (good ** -0.5 - 1):.2f}%")
    print(f"\n{'All checks passed.' if ok and worst < TOLERANCE and worst_sky < TOLERANCE else 'A CHECK FAILED: see above.'}")


if __name__ == "__main__":
    main()
