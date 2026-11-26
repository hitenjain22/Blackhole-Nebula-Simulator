import warnings; warnings.filterwarnings('ignore')
# Round 7 locked line recipe (expected-values §14): doublet ratios straight from PyNeb's atoms
# (not the exported table), a sample emissivity set, the smooth fade, and the colour of the
# mix. Independent of src/nebula/physics/emission_lines.py.
#   uv run --no-project --python 3.12 --with colour-science --with pyneb --with scipy \
#       --with numpy python reference/scripts/27_locked_lines.py
import numpy as np, pyneb as pn, colour
from scipy.special import ndtri
T, N = 1e4, 100.0
o3 = pn.Atom('O', 3); n2 = pn.Atom('N', 2); s2 = pn.Atom('S', 2)
q_o3 = o3.getEmissivity(T, N, wave=4959) / o3.getEmissivity(T, N, wave=5007)
q_n2 = n2.getEmissivity(T, N, wave=6548) / n2.getEmissivity(T, N, wave=6584)
e1, e2 = s2.getEmissivity(T, N, wave=6716), s2.getEmissivity(T, N, wave=6731)
f_s2 = e1 / (e1 + e2)
print('PyNeb %s at 1e4 K, 100 cm^-3: [O III] 4959/5007 %.10f  [N II] 6548/6584 %.10f  '
      '[S II] 6716/(6716+6731) %.10f' % (pn.__version__, q_o3, q_n2, f_s2))
# sample: n_H = 100 cm^-3, x_h 1, T 1e4 K, r_o3 0.5, r_n2 0.3, s2_per_n2 0.5, r_he1 0.1,
# fade at 3e4 K power 3; W m^-3 sr^-1 (erg cm^-3 -> W m^-3: x 0.1)
def lines(T, nh, r_o3, r_n2, tf=3e4, p=3.0):
    n_p = nh; n_e = 1.085 * nh; t4 = T / 1e4
    ha = 2.82e-26 * t4 ** (-0.942 - 0.031 * np.log(t4)) * n_e * n_p
    hb = ha / 2.86
    o = r_o3 * hb; n = r_n2 * ha; s = 0.5 * r_n2 * ha
    j = np.array([ha, hb, 0.468 * hb, o, q_o3 * o, n, q_n2 * n, f_s2 * s, (1 - f_s2) * s,
                  0, 0, 0, 0, 0.1 * hb, 0]) * 0.1
    return j / (1 + (T / tf) ** p)
j = lines(1e4, 100.0, 0.5, 0.3)
print('sample j [W m^-3 sr^-1], 15 lines:'); print('  ' + ' '.join('%.10e' % v for v in j))
for Tk in (3e4, 6e4, 1e5): print('fade 1/(1+(T/3e4)^3) at %g K: %.10f' % (Tk, 1 / (1 + (Tk / 3e4) ** 3)))
cm = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer']; wl = cm.wavelengths; v = cm.values
W = [656.28, 486.13, 434.05, 500.68, 495.89, 658.35, 654.80, 671.65, 673.08, 630.03, 636.38,
     386.88, 396.75, 587.56, 468.57]
def chrom(j):
    xyz = sum(jj * np.array([np.interp(w, wl, v[:, k], left=0, right=0) for k in range(3)])
              for jj, w in zip(j, W))
    return xyz[0] / xyz.sum(), xyz[1] / xyz.sum(), xyz[1]
for r in (0.5, 2.0):
    x, y, Y = chrom(lines(1e4, 100.0, r, 0.3))
    print('mix r_o3 %.1f r_n2 0.3: chromaticity (%.6f, %.6f)' % (r, x, y))
print('smooth_weight quantile n0 for share 0.2: %.10f' % ndtri(0.8))
