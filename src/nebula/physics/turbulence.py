"""Turbulent velocity fields for the lumpy cloud (phases/phase-14-nebula.md N4 and N2 test 3).

A divergence-free (solenoidal) Gaussian random field on a periodic n^3 grid with power spectrum

    P(k) = <|v_hat(k)|^2> proportional to k^slope,   slope = -4 by default,

the "k^-4" turbulence of Bonnell & Rice 2008 (Science 321, 1060: a turbulent cloud falling onto
Sgr A*) and Mapelli & Trani 2016 (A&A 585, A161), the velocity spectrum of supersonic
(Burgers-like) turbulence (Larson's sigma ~ L^(1/2)). Built in Fourier space (the standard
recipe, e.g. Dubinski, Narayan & Phillips 1995, ApJ 448, 226):

    v_hat(k) = k^(slope/2) w_hat(k),   w = white Gaussian noise (each component, real space)
    v_hat <- v_hat - k (k . v_hat) / k^2        (solenoidal projection: k . v_hat = 0)
    v_hat(0) = 0                                  (no mean flow)
    v_hat = 0 on the Nyquist planes (|k_i| = n/2)  (no Hermitian partner: would not stay real
                                                    and solenoidal)
    v = IFFT(v_hat), scaled to an rms speed of 1 (|v| averaged over the grid, all 3 components)

Taking w in real space and transforming keeps v_hat Hermitian, so v is real. Units: the field is
dimensionless (rms 1); the caller scales it (Mach number x sound speed, code units) and sets
the grid's physical size. Pure functions; the random numbers come from the Generator passed in.
"""

import numpy as np


def wavenumbers(n: int) -> np.ndarray:
    """Integer wavenumber grid (3, n, n, n) of a periodic n^3 box (k in units of 2 pi / L)."""
    k1 = np.fft.fftfreq(n, d=1.0 / n)
    return np.array(np.meshgrid(k1, k1, k1, indexing="ij"))


def solenoidal_field(n: int, rng: np.random.Generator, slope: float = -4.0,
                     k_min: float = 1.0) -> np.ndarray:  # fmt: skip
    """Turbulent velocity (3, n, n, n): P(k) ~ k^slope for |k| >= k_min (0 below), divergence-free,
    zero mean, rms speed 1. ``rng`` supplies the white noise (seed it for reproducible runs)."""
    kv = wavenumbers(n)
    k2 = (kv**2).sum(axis=0)
    kmag = np.sqrt(k2)
    w = rng.standard_normal((3, n, n, n))
    vh = np.fft.fftn(w, axes=(1, 2, 3))
    # Nyquist modes (any |k_i| = n/2) have no Hermitian partner on an even grid: taking the
    # real part would undo their projection (measured: 3.9% compressive at n = 64), so drop them
    nyq = (np.abs(kv) >= n / 2).any(axis=0)
    keep = (kmag >= k_min) & ~nyq
    amp = np.where(keep, np.where(keep, kmag, 1.0) ** (slope / 2.0), 0.0)
    vh *= amp
    kdotv = (kv * vh).sum(axis=0)
    vh -= kv * np.where(k2 > 0, kdotv / np.maximum(k2, 1e-300), 0.0)
    vh[:, 0, 0, 0] = 0.0
    v = np.fft.ifftn(vh, axes=(1, 2, 3)).real
    return v / np.sqrt((v**2).sum(axis=0).mean())


def lognormal_density(n: int, rng: np.random.Generator, sigma_ln: float,
                      corr_cells: float) -> np.ndarray:  # fmt: skip
    """Lumpy density (n, n, n) on a periodic grid, mean exactly 1 (phase-14 N4 "density
    lumps": lognormal, sigma of ln rho 1.0-1.3; Price, Federrath & Brunt 2011, ApJL 727, L21:
    supersonic turbulence gives a lognormal density with sigma_ln^2 = ln(1 + b^2 M^2)).

    g = white Gaussian noise smoothed by a Gaussian of standard deviation corr_cells / sqrt(2)
    (so g's correlation is exp(-r^2 / (2 corr_cells^2)), r in cells), shifted and scaled to mean
    0 and standard deviation 1 on the grid; rho = exp(sigma_ln g) / mean(exp(sigma_ln g)). So
    ln rho has standard deviation sigma_ln exactly on the grid. Dimensionless (times the
    cloud's mean density)."""
    kv = wavenumbers(n)
    k2 = (kv**2).sum(axis=0) * (2 * np.pi / n) ** 2  # (radians per cell)^2
    s = corr_cells / np.sqrt(2.0)
    gh = np.fft.fftn(rng.standard_normal((n, n, n))) * np.exp(-0.5 * k2 * s**2)
    g = np.fft.ifftn(gh).real
    g = (g - g.mean()) / g.std()
    rho = np.exp(sigma_ln * g)
    return rho / rho.mean()


def shell_spectrum(v: np.ndarray):
    """Shell-averaged power of a field (3, n, n, n): integer shells k = 1 .. n/2 - 1.

    Returns (k, P, count): P(k) the mean of sum_i |v_hat_i|^2 over the modes with
    |k| rounded to k, and the number of modes in each shell."""
    n = v.shape[1]
    vh = np.fft.fftn(v, axes=(1, 2, 3))
    p = (np.abs(vh) ** 2).sum(axis=0).ravel()
    shell = np.rint(np.sqrt((wavenumbers(n) ** 2).sum(axis=0))).astype(int).ravel()
    ks = np.arange(1, n // 2)
    count = np.bincount(shell, minlength=n)[ks]
    total = np.bincount(shell, weights=p, minlength=n)[ks]
    return ks.astype(float), total / count, count


def divergence_ratio(v: np.ndarray) -> float:
    """Compressive share: rms of the spectral divergence k . v_hat over rms of |k| |v_hat|
    (0 for a solenoidal field; 1/sqrt(3) for an isotropic random field)."""
    n = v.shape[1]
    kv = wavenumbers(n)
    vh = np.fft.fftn(v, axes=(1, 2, 3))
    div = np.abs((kv * vh).sum(axis=0))
    full = np.sqrt((kv**2).sum(axis=0) * (np.abs(vh) ** 2).sum(axis=0))
    return float(np.sqrt((div**2).sum() / (full**2).sum()))
