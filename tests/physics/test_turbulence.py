"""Turbulent velocity field (physics/turbulence.py; phase-14 N4 / N2 test 3)."""

import numpy as np
from scipy.special import polygamma

from nebula.physics.turbulence import (
    divergence_ratio,
    shell_spectrum,
    solenoidal_field,
    wavenumbers,
)
from tests.helpers import check

N = 64


def _mode_slope(v, k_lo, k_hi):
    """Slope of ln |v_hat|^2 against ln |k| fitted over individual modes, and its 1-sigma error.

    Rounded shells bias a steep spectrum (a shell around k = 2 spans 1.5-2.5 and its mean of
    k^-4 is well above 2^-4: measured slope -3.92 instead of -4 at n = 64, seed 7), so fit
    every mode: a solenoidal Gaussian mode's |v_hat|^2 is (its mean) x chi-square(4 dof) / 4, so
    ln |v_hat|^2 = slope ln k + const + noise with var = psi'(2) (trigamma; ln of a chi-square
    with 4 dof), independent of k. Only modes with k_z > 0 are used (k and -k are copies)."""
    n = v.shape[1]
    kv = wavenumbers(n)
    kmag = np.sqrt((kv**2).sum(axis=0))
    p = (np.abs(np.fft.fftn(v, axes=(1, 2, 3))) ** 2).sum(axis=0)
    sel = (kv[2] > 0) & (kmag >= k_lo) & (kmag <= k_hi)
    x, y = np.log(kmag[sel]), np.log(p[sel])
    sxx = ((x - x.mean()) ** 2).sum()
    slope = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    return slope, float(np.sqrt(polygamma(1, 2) / sxx)), int(sel.sum())


def test_spectrum_slope_minus_4():
    v = solenoidal_field(N, np.random.default_rng(7))
    slope, err, nm = _mode_slope(v, 2, N // 4)
    print(f"    fitted slope {slope:.4f} over {nm} modes, sampling sigma {err:.4f}")
    check("turbulence: P(k) slope (modes k 2-16, 4 sigma sampling)", -4.0, slope, atol=4 * err)
    k, p, count = shell_spectrum(v)
    check("shell spectrum: every shell filled", True, bool(count.min() > 0 and p.min() > 0))


def test_other_slope():
    """The slope is a parameter: -11/3 (Kolmogorov velocity power) comes out as asked."""
    v = solenoidal_field(N, np.random.default_rng(8), slope=-11.0 / 3.0)
    slope, err, _ = _mode_slope(v, 2, N // 4)
    check("turbulence: P(k) slope -11/3 (4 sigma)", -11.0 / 3.0, slope, atol=4 * err)


def test_divergence_free_zero_mean_rms_one():
    v = solenoidal_field(N, np.random.default_rng(9))
    check("turbulence: compressive share (spectral)", 0.0, divergence_ratio(v), atol=1e-12)
    check("turbulence: mean velocity (each axis)", np.zeros(3), v.mean(axis=(1, 2, 3)),
          atol=1e-14)  # fmt: skip
    check("turbulence: rms speed", 1.0, float(np.sqrt((v**2).sum(axis=0).mean())), rtol=1e-12)


def test_divergence_ratio_of_random_field():
    """Check of the checker: an isotropic white-noise field has compressive share 1/sqrt(3)
    (one of three directions per mode), within its sampling error (~1/sqrt(modes) relative)."""
    w = np.random.default_rng(10).standard_normal((3, N, N, N))
    check("divergence ratio of white noise", 1 / np.sqrt(3), divergence_ratio(w), rtol=0.01)


def test_reproducible():
    a = solenoidal_field(32, np.random.default_rng(3))
    b = solenoidal_field(32, np.random.default_rng(3))
    check("turbulence: same seed, same field", 0.0, float(np.abs(a - b).max()), atol=0.0)


def test_lognormal_density():
    """Lumps: mean 1, sigma of ln rho as asked (exact on the grid), and the correlation of
    ln rho at a lag of corr_cells is exp(-1/2) within its sampling error (the grid holds about
    (n / corr)^3 independent lumps; error ~ 1 / sqrt of that, 4 sigma)."""
    from nebula.physics.turbulence import lognormal_density

    n, corr = 64, 4.0
    rho = lognormal_density(n, np.random.default_rng(12), 1.2, corr)
    check("lumps: mean density", 1.0, float(rho.mean()), rtol=1e-12)
    ln = np.log(rho)
    check("lumps: sigma of ln rho", 1.2, float(ln.std()), rtol=1e-12)
    g = (ln - ln.mean()) / ln.std()
    lag = int(corr)
    c = np.mean([(g * np.roll(g, lag, axis=a)).mean() for a in range(3)])
    tol = 4.0 / np.sqrt((n / corr) ** 3)
    print(f"    correlation at {lag} cells: {c:.3f} (expected {np.exp(-0.5):.3f}, tol {tol:.3f})")
    check("lumps: correlation at corr_cells = exp(-1/2)", float(np.exp(-0.5)), float(c), atol=tol)
