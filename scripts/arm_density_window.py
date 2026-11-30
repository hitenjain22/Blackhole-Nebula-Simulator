"""The arm's density window (docs/research/nebula_brief/DIAGNOSIS.md): line and continuum
brightness of a uniform slab of arm gas, as a share of the story cloud's surface brightness,
and its optical depth, for the [nebula] look of full_story_slow.toml (gain 3, continuum_mix 0.5
or 1, n_sat 3e13, locked recipe O III/Hb 0.5, N II/Ha 0.3, T 10^4 K). Repo formulas only.

    uv run python scripts/arm_density_window.py [path_length=300]
"""

import sys

import numpy as np

from nebula.physics.colour import blackbody_xyz_si
from nebula.physics.emission_lines import EXT_LINE_WAVE_NM, lines_to_xyz, locked_emission_code
from nebula.physics.opacity import thermal_absorption_code, thin_emission_fraction
from nebula.render.colour_data import load_cmf, load_emission_tables

T, GAIN, N_SAT = 1e4, 3.0, 3e13
tables = load_emission_tables()
lam, cmf = load_cmf()
rho_c = 1.0 / (4.0 / 3.0 * np.pi * 60.0**3)  # the story cloud's mean density (mass 1, r 60)
b_y = blackbody_xyz_si(T, lam, cmf)[1]


def parts(rho, mix, length):
    """(line Y, continuum Y, tau) of a uniform slab of the given path length (code units)."""
    a = thermal_absorption_code(rho, T)
    j = locked_emission_code(rho, T, 0.5, 0.3, tables, n_sat=N_SAT, t_fade=3e4, fade_power=3.0)
    jl = lines_to_xyz(j, 1.0, lam, cmf, EXT_LINE_WAVE_NM)[1]
    tau = a * length
    esc = -np.expm1(-tau)
    return GAIN * jl / a * esc, b_y * ((1 - mix) + mix * thin_emission_fraction(rho, T)) * esc, tau


length = float(dict(a.split("=") for a in sys.argv[1:]).get("path_length", 300.0))
cl, cc, tc = parts(rho_c, 0.5, 120.0)
print(f"cloud (opaque, tau {tc:.3g}): line Y {cl:.3e}, continuum Y {cc:.3e}")
print(
    f"arm slab, path {length:g}:  density/cloud | lines/cloud | continuum/cloud (mix 0.5, 1) | tau"
)
for d in (0.3, 3e-2, 3e-3, 1e-3, 6e-4, 2e-4, 1e-4):
    l5, c5, tau = parts(d * rho_c, 0.5, length)
    _, c1, _ = parts(d * rho_c, 1.0, length)
    tot = cl + cc
    print(f"  {d:9.0e} | {l5 / tot:11.3g} | {c5 / tot:8.3g} {c1 / tot:8.3g} | {tau:8.3g}")
