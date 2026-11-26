"""Nebula emission lines and dust (phases/phase-14-nebula.md N1; expected values §12).

Ionized gas near 10^4 K glows in a few lines rather than as a blackbody: hydrogen recombination
lines (H alpha red + H beta / H gamma blue = pink), the forbidden [O III] doublet (teal) and the
red [N II] and [S II] lines; dust absorbs blue more than red. Rendered on top of the existing
blackbody (physics/colour.py), which takes over in hot gas.

Formulas and sources:
- H alpha (case B): j / (n_e n_p) = 2.82e-26 T4^(-0.942 - 0.031 ln T4) erg cm^3 s^-1 sr^-1,
  T4 = T / 10^4 K (Dong & Draine 2011, ApJ 727, 35, Eq. 3; as used in SILCC, Peters et al.
  2017). Within 0.6% of PyNeb's case B for 5,000-20,000 K (§12).
- H beta = H alpha / 2.86, H gamma = 0.468 H beta: case-B ratios at 10^4 K (Osterbrock & Ferland
  2006, Table 4.4), used at all T (PyNeb: within 6% for 5,000-20,000 K; §12).
- Forbidden lines: j = eps(T, n_e) n_e n_ion / (4 pi), eps = PyNeb's 4 pi j / (n_e n_ion)
  [erg cm^3 s^-1] (Luridiana, Morisset & Shaw 2015), tabulated by scripts/
  export_emission_tables.py (data/emission_lines.npz, read by the caller: no I/O here) and
  interpolated linearly in (log T, log n_e), clamped at the table's edges.
- Abundances by number relative to H (solar; Asplund et al. 2009, ARA&A 47, 481): O 4.90e-4,
  N 6.76e-5, S 1.32e-5, He 0.085 (n_e = x_H n_H (1 + 0.085), helium singly ionized).
- Dust: A(lambda) = A_V (A(lambda)/A_V) from the CCM89 curve, R_V = 3.1 (tabulated);
  transmission 10^(-0.4 A) = exp(-tau), tau = A ln 10 / 2.5.
- Line colour: CIE X, Y, Z of a line of radiance L is L (xbar, ybar, zbar)(lambda) (the
  blackbody's XYZ are integrals of B_lambda xbar d lambda, so the units match, W m^-2 sr^-1);
  CMF interpolated linearly in the 1 nm table. Seen with redshift factor g: wavelength lambda / g
  and radiance g^4 L (I_nu / nu^3 invariant, integrated over the line).

Model choices (labelled, DECISIONS 2026-11-23/24):
- Which gas is ionized and how much O++, N+, S+ it holds is set by tags (x_h, x_o3, x_ns in
  [0, 1]), not computed.
- n_cap: the forbidden lines' eps is looked up at min(n_e, n_cap). The simulated cloud is
  ~10^13-10^14 cm^-3, where forbidden lines are physically quenched; looking eps up at a typical
  nebula density keeps their colour balance (the teal accent) at a nebula's values.
- hot_fade: all lines x 1 / (1 + (T / t_fade)^power), default t_fade 4e4 K, power 8: lines
  dominate to ~5e4 K and are < 10% of dense gas's light at 10^5 K. Above ~10^5 K infalling
  clumps stop glowing in recombination lines (Guillochon et al. 2014) and collisions strip O++;
  without a steep fade [O III] (which brightens with T) kept hot dense gas teal (88% of its
  light at 10^5 K with 5e4 / 4). The fade lets the blackbody take over: the gas turns white-hot.

Units: T in K; densities in cm^-3 for the _cgs functions (rule 4: line emission is naturally
written in physical units), SI for _si; ``line_emission_code`` is the code-unit wrapper.
Pure functions; NumPy arrays or scalars.
"""

import numpy as np

from nebula import units

LINE_NAMES = ("Halpha", "Hbeta", "Hgamma", "OIII_5007", "OIII_4959", "NII_6584", "NII_6548",
              "SII_6716", "SII_6731")  # fmt: skip
LINE_WAVE_NM = np.array([656.28, 486.13, 434.05, 500.68, 495.89, 658.35, 654.80, 671.65, 673.08])
HA_HB, HG_HB = 2.86, 0.468  # case B at 10^4 K
ABUND = {"O": 4.90e-4, "N": 6.76e-5, "S": 1.32e-5, "He": 0.085}
# forbidden lines in data/emission_lines.npz order: element of each
COLL_ELEMENT = ("O", "O", "N", "N", "S", "S")
ERG_CM3_TO_W_M3 = 0.1  # 1 erg s^-1 cm^-3 = 1e-7 W / 1e-6 m^3


def halpha_emissivity_cgs(t_k, n_e, n_p):
    """H alpha emissivity j [erg cm^-3 s^-1 sr^-1] = 2.82e-26 T4^(-0.942 - 0.031 ln T4) n_e n_p
    (Dong & Draine 2011 Eq. 3; densities in cm^-3)."""
    t4 = np.asarray(t_k, float) / 1e4
    return 2.82e-26 * t4 ** (-0.942 - 0.031 * np.log(t4)) * n_e * n_p


def recombination_emissivities_cgs(t_k, n_e, n_p):
    """(H alpha, H beta, H gamma) emissivities [erg cm^-3 s^-1 sr^-1] on the last axis, with the
    case-B ratios H alpha / H beta = 2.86 and H gamma / H beta = 0.468 (module doc)."""
    ha = halpha_emissivity_cgs(t_k, n_e, n_p)
    hb = ha / HA_HB
    return np.stack(np.broadcast_arrays(ha, hb, HG_HB * hb), axis=-1)


def table_lookup(log_eps, log_t, log_n, t_k, n_e):
    """10^(log_eps interpolated linearly in (log10 T, log10 n_e)), clamped at the table edges.
    log_eps (..., n_t, n_n) on the grids log_t (n_t,), log_n (n_n,) (uniform); returns
    (..., *shape of t_k) for each leading table."""
    lt = np.clip(np.log10(np.asarray(t_k, float)), log_t[0], log_t[-1])
    ln = np.clip(np.log10(np.maximum(np.asarray(n_e, float), 1e-300)), log_n[0], log_n[-1])
    ft = (lt - log_t[0]) / (log_t[1] - log_t[0])
    fn = (ln - log_n[0]) / (log_n[1] - log_n[0])
    i = np.minimum(np.floor(ft).astype(int), len(log_t) - 2)
    j = np.minimum(np.floor(fn).astype(int), len(log_n) - 2)
    a, b = ft - i, fn - j
    v = (log_eps[..., i, j] * (1 - a) * (1 - b) + log_eps[..., i + 1, j] * a * (1 - b)
         + log_eps[..., i, j + 1] * (1 - a) * b + log_eps[..., i + 1, j + 1] * a * b)  # fmt: skip
    return 10.0**v


def collisional_emissivities_cgs(tables, t_k, n_e, n_ions, n_cap=np.inf):
    """Forbidden-line emissivities [erg cm^-3 s^-1 sr^-1] on the last axis (data order:
    [O III] 5007, 4959, [N II] 6584, 6548, [S II] 6716, 6731): eps(T, min(n_e, n_cap)) n_e n_ion
    / (4 pi). tables: dict with log_coll, log_t, log_n (data/emission_lines.npz); n_ions (..., 6)
    the emitting ion's density for each line [cm^-3]."""
    eps = table_lookup(tables["log_coll"], tables["log_t"], tables["log_n"], t_k,
                       np.minimum(n_e, n_cap))  # fmt: skip
    eps = np.moveaxis(np.atleast_1d(eps), 0, -1)
    return eps * np.asarray(n_e, float)[..., None] * n_ions / (4.0 * np.pi)


def hot_fade(t_k, t_fade: float, power: float = 4.0):
    """Model factor 1 / (1 + (T / t_fade)^power) on every line (module doc: hot gas stops
    glowing in lines; the blackbody takes over)."""
    return 1.0 / (1.0 + (np.asarray(t_k, float) / t_fade) ** power)


def line_emissivities_si(n_h, t_k, x_h, x_o3, x_ns, tables, n_cap=1e9, t_fade=4e4,
                         fade_power=8.0):  # fmt: skip
    """All nine line emissivities [W m^-3 sr^-1] (LINE_NAMES order on the last axis) of gas with
    hydrogen density n_h [m^-3], temperature T [K] and tags: x_h = ionized hydrogen fraction,
    x_o3 = O++ fraction of oxygen, x_ns = N+ and S+ fraction of nitrogen and sulphur. n_cap
    [cm^-3] for the forbidden lines' eps; hot_fade(T, t_fade, fade_power) on all lines."""
    nh = np.asarray(n_h, float) * 1e-6  # cm^-3
    n_p = np.asarray(x_h, float) * nh
    n_e = n_p * (1.0 + ABUND["He"])
    rec = recombination_emissivities_cgs(t_k, n_e, n_p)
    ion = {"O": np.asarray(x_o3, float) * ABUND["O"], "N": np.asarray(x_ns, float) * ABUND["N"],
           "S": np.asarray(x_ns, float) * ABUND["S"]}  # fmt: skip
    n_ions = np.stack(np.broadcast_arrays(*[ion[e] * nh for e in COLL_ELEMENT]), axis=-1)
    coll = collisional_emissivities_cgs(tables, t_k, n_e, n_ions, n_cap)
    lead = np.broadcast_shapes(rec.shape[:-1], coll.shape[:-1])
    j = np.concatenate([np.broadcast_to(rec, (*lead, 3)), np.broadcast_to(coll, (*lead, 6))],
                       axis=-1) * ERG_CM3_TO_W_M3  # fmt: skip
    return j * hot_fade(t_k, t_fade, fade_power)[..., None]


def line_emission_code(rho_code, t_k, x_h, x_o3, x_ns, tables, gas_units=None, n_sat=0.0, **kw):
    """line_emissivities_si for gas of code density rho, as radiance per code length of path
    [W m^-2 sr^-1 per GM/c^2] (the march multiplies by the step's path in code lengths). The
    rule-4 wrapper: n_H = X rho / m_p with units.GasUnits (default: the runs' gas units).

    n_sat [cm^-3] > 0: line brightness saturation (labelled look cheat, DECISIONS 2026-11-23):
    the lines are computed at n_H = min(n_H, n_sat), so gas denser than n_sat glows in its
    lines like gas at n_sat (dense gas becomes opaque to its own line light; without it the
    n^2 glow of the stream's densest, hot pass outshone everything by ~10^4)."""
    gas_units = gas_units or units.GasUnits()
    n_h = units.X_HYDROGEN * gas_units.density_to_si(np.asarray(rho_code, float)) / units.M_P
    if n_sat > 0.0:
        n_h = np.minimum(n_h, n_sat * 1e6)
    j = line_emissivities_si(n_h, t_k, x_h, x_o3, x_ns, tables, **kw)
    return j * gas_units.bh.length_m


def line_xyz(wave_nm, lam_nm, cmf):
    """CIE (xbar, ybar, zbar) at each wavelength [nm] (..., 3), linear interpolation of the 1 nm
    table (lam_nm (n,), cmf (n, 3)); 0 outside it."""
    w = np.asarray(wave_nm, float)
    return np.stack([np.interp(w, lam_nm, cmf[:, k], left=0.0, right=0.0) for k in range(3)], -1)


def lines_to_xyz(j_lines, g, lam_nm, cmf, wave_nm=LINE_WAVE_NM):
    """Observed CIE X, Y, Z [same unit as j] of line emission j (..., n_lines) seen with
    redshift factor g (...): sum over lines of g^4 j (xbar, ybar, zbar)(lambda / g)."""
    g = np.asarray(g, float)
    xyz = line_xyz(np.asarray(wave_nm)[None, :] / np.reshape(g, (-1, 1)), lam_nm, cmf)
    xyz = xyz.reshape(*np.shape(g), len(wave_nm), 3)
    return (g**4)[..., None] * np.einsum("...l,...lc->...c", np.asarray(j_lines, float), xyz)


def dust_transmission(a_over_av, a_v):
    """Fraction of light passing dust of visual extinction A_V [mag] at wavelengths with
    A(lambda)/A_V = a_over_av: 10^(-0.4 A_V a_over_av) (= exp(-tau), tau = 0.4 ln 10 A)."""
    return 10.0 ** (-0.4 * np.asarray(a_v, float) * np.asarray(a_over_av, float))


# ---------------------------------------------------------------- the fifteen-line layout
#
# The round 7 locked recipe below emits in this order: the nine lines above, then [O I] 630.03,
# 636.38, [Ne III] 386.88, 396.75 (kept at zero), He I 587.56 and He II 468.57 (zero). The
# CCM89 table (ext_a_over_av) has one value per line in this order. (N1b's "extended palette",
# which gave the zeroed lines their own tags, was retired 2026-11-24: Hiten approved; the
# research found them invisible or unphysical. data/emission_lines.npz still holds its tables,
# log_coll2 / log_rec2, unused.)
EXT_LINE_NAMES = LINE_NAMES + ("OI_6300", "OI_6364", "NeIII_3869", "NeIII_3968", "HeI_5876",
                               "HeII_4686")  # fmt: skip
EXT_LINE_WAVE_NM = np.concatenate([LINE_WAVE_NM, [630.03, 636.38, 386.88, 396.75, 587.56, 468.57]])


# ---------------------------------------------------------------- locked recipe (round 7)
#
# Hiten 2026-11-24 (docs/nebula-plan/08-colour-fixes.md Fix 1; DECISIONS): a line never glows
# on its own (green-only or violet-only gas was the neon look). Every bit of gas emits one
# spectrum, all lines together, in observed H II-region proportions; tags only move ratios
# inside real ranges:
#   H alpha / H beta 2.86, H gamma / H beta 0.468 (case B, as above)
#   [O III] 5007 / H beta = r_o3 (0-3; Orion 0.8-2.3, O'Dell et al. 2010; the Galactic Centre's
#       gas is low excitation, so a low base 0.5 and 1.5-2.5 in teal regions)
#   [N II] 6584 / H alpha = r_n2 (0.1-0.5, typical H II regions; Osterbrock & Ferland 2006)
#   [S II] (6716 + 6731) / H alpha = s2_per_n2 r_n2 (0.05-0.3 for s2_per_n2 0.5)
#   He I 5876 / H beta = r_he1 (Orion 0.04-0.13, O'Dell et al. 2010; 0.1)
#   [O I], [Ne III] (eye sensitivity ~1e-4: invisible), He II: off
# Doublet partners in their atomic ratios, from PyNeb's tables at 10^4 K and n_e = 100 cm^-3
# (doublet_ratios). Same 15-line order as EXT_LINE_NAMES (switched-off lines are zero), so
# colour (lines_to_xyz with EXT_LINE_WAVE_NM) and dust (CCM89 per line) work unchanged.
LOCKED_T_REF, LOCKED_N_REF = 1e4, 100.0


def doublet_ratios(tables):
    """([O III] 4959/5007, [N II] 6548/6584, [S II] 6716/(6716 + 6731)) from PyNeb's tables
    (data order of log_coll) at LOCKED_T_REF, LOCKED_N_REF."""
    eps = table_lookup(tables["log_coll"], tables["log_t"], tables["log_n"], LOCKED_T_REF,
                       LOCKED_N_REF)  # fmt: skip
    return float(eps[1] / eps[0]), float(eps[3] / eps[2]), float(eps[4] / (eps[4] + eps[5]))


def locked_emissivities_si(n_h, t_k, r_o3, r_n2, tables, x_h=1.0, s2_per_n2=0.5, r_he1=0.1,
                           t_fade=3e4, fade_power=3.0):  # fmt: skip
    """The fifteen line emissivities [W m^-3 sr^-1] (EXT_LINE_NAMES order) of the locked recipe
    (module notes above): H alpha from the Dong & Draine fit with n_p = x_h n_H, n_e = 1.085 n_p
    (n_h in m^-3), every other line a fixed or tagged ratio of H alpha or H beta; hot_fade on
    all. r_o3, r_n2 may be arrays (regional tags)."""
    nh = np.asarray(n_h, float) * 1e-6  # cm^-3
    n_p = np.asarray(x_h, float) * nh
    ha = halpha_emissivity_cgs(t_k, n_p * (1.0 + ABUND["He"]), n_p)
    hb = ha / HA_HB
    q_o3, q_n2, f_s2 = doublet_ratios(tables)
    o3 = np.asarray(r_o3, float) * hb
    n2 = np.asarray(r_n2, float) * ha
    s2 = s2_per_n2 * np.asarray(r_n2, float) * ha
    zero = 0.0 * ha
    cols = (ha, hb, HG_HB * hb, o3, q_o3 * o3, n2, q_n2 * n2, f_s2 * s2, (1.0 - f_s2) * s2,
            zero, zero, zero, zero, r_he1 * hb, zero)  # fmt: skip
    j = np.stack(np.broadcast_arrays(*cols), axis=-1) * ERG_CM3_TO_W_M3
    return j * hot_fade(t_k, t_fade, fade_power)[..., None]


def locked_emission_code(rho_code, t_k, r_o3, r_n2, tables, gas_units=None, n_sat=0.0, **kw):
    """locked_emissivities_si per code length of path (as line_emission_code, with the same
    n_sat brightness saturation)."""
    gas_units = gas_units or units.GasUnits()
    n_h = units.X_HYDROGEN * gas_units.density_to_si(np.asarray(rho_code, float)) / units.M_P
    if n_sat > 0.0:
        n_h = np.minimum(n_h, n_sat * 1e6)
    return locked_emissivities_si(n_h, t_k, r_o3, r_n2, tables, **kw) * gas_units.bh.length_m


def smooth_weight(n, share: float, steepness: float):
    """Weight in (0, 1) of a regional tag from a noise value n (rms ~1, roughly Gaussian):
    1 / (1 + exp(-steepness (n - n0))) with n0 the Gaussian quantile leaving ``share`` of the
    area above it, so ~share of the gas is mostly "on". Smooth (no thresholds): patch edges
    blend (Fix 5's "smooth weights"). Labelled look (DECISIONS 2026-11-24)."""
    from scipy.special import ndtri

    n0 = float(ndtri(1.0 - share))
    return 1.0 / (1.0 + np.exp(-steepness * (np.asarray(n, float) - n0)))


def scattered_light_y(y_lines, n_line, n_ref, scatter: float):
    """Luminance of the scattered-light continuum (Fix 3; labelled look): dust scattering
    starlight glows in proportion to density (not density squared like the lines), set to
    ``scatter`` x the lines' own luminance at n_ref. With the lines ~ n^2 at fixed T and
    ratios, that is scatter y_lines n_ref / n_line (n_line: the density the lines were computed
    at, capped as they are; any unit); 0 where n_line = 0."""
    n_line = np.asarray(n_line, float)
    return np.where(n_line > 0.0, scatter * np.asarray(y_lines, float) * n_ref
                    / np.maximum(n_line, 1e-300), 0.0)  # fmt: skip


def dust_av_thin_capped(a_v, n_h, n_ref, av_max: float):
    """Visual extinction [mag] of a sample's own dust with the thin-gas cap (Fix 3): min(A_V,
    av_max) x min(1, n_h / n_ref): dust can't black out gas, and thin gas has little dust
    column."""
    return np.minimum(np.asarray(a_v, float), av_max) * np.minimum(
        1.0, np.asarray(n_h, float) / n_ref
    )


def drama_tint(xyz_cont, xyz_lines_unfaded, weight):
    """Luminance-preserving tint (Fix 4's drama floor; Hiten approved a tint): the continuum's
    XYZ (..., 3) moved toward the lines' chromaticity by ``weight``, at the continuum's own Y:
    (1 - w) C + w Y_C L / Y_L. Unchanged where the lines have no light."""
    c = np.asarray(xyz_cont, float)
    lines = np.asarray(xyz_lines_unfaded, float)
    yl = lines[..., 1:2]
    target = np.where(yl > 0.0, c[..., 1:2] * lines / np.where(yl > 0.0, yl, 1.0), c)
    w = np.asarray(weight, float)[..., None] if np.ndim(weight) else float(weight)
    return (1.0 - w) * c + w * target


def hydrogen_density_cm3(rho_code, gas_units=None):
    """n_H [cm^-3] = X rho / m_p of gas of code density rho (units.GasUnits; default the runs'
    gas units): the rule-4 conversion the _code wrappers use, for the round 7 look helpers."""
    gas_units = gas_units or units.GasUnits()
    rho_si = gas_units.density_to_si(np.asarray(rho_code, float))
    return units.X_HYDROGEN * rho_si / units.M_P * 1e-6
