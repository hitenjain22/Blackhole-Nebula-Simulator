import warnings; warnings.filterwarnings('ignore')
# Round 7 display step expected values (expected-values §13): gamut-compression limits of the
# nebula palette, and AgX (three.js port) at sample inputs. Written independently of
# src/nebula/render/tone.py: per-pixel loops, matrices typed row by row (GLSL mat3 columns
# transposed by hand), CIE table read from colour-science.
#   uv run --no-project --python 3.12 --with colour-science --with numpy \
#       python reference/scripts/26_display_agx.py
import numpy as np, colour
cm = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer']
wl = cm.wavelengths; v = cm.values
# the project's XYZ -> linear sRGB (IEC 61966-2-1 4-digit matrix, physics/colour.py)
M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
lines = [('Halpha', 656.28), ('Hbeta', 486.13), ('Hgamma', 434.05), ('OIII_5007', 500.68),
         ('OIII_4959', 495.89), ('NII_6584', 658.35), ('NII_6548', 654.80),
         ('SII_6716', 671.65), ('SII_6731', 673.08), ('HeI_5876', 587.56)]
print('distance d = (max - c) / max of each pure line in linear sRGB (R, G, B)')
lim = np.zeros(3); who = [''] * 3
for n, lam in lines:
    xyz = np.array([np.interp(lam, wl, v[:, k]) for k in range(3)])
    rgb = M @ xyz; d = (rgb.max() - rgb) / rgb.max()
    print('  %-10s %s' % (n, np.array2string(d, precision=6)))
    for k in range(3):
        if d[k] > lim[k]: lim[k], who[k] = d[k], n
print('limits (largest per channel): %s  from %s' % (np.array2string(lim, precision=6), who))

# ACES RGC curve check: threshold 0.8, power 1.2, limit L maps to 1
def comp(d, thr, L, p):
    s = (L - thr) / (((1 - thr) / (L - thr)) ** (-p) - 1) ** (1 / p)
    if d < thr: return d
    x = (d - thr) / s
    return thr + s * x / (1 + x ** p) ** (1 / p)
lim = np.round(lim, 6)  # the project stores the limits to 6 decimals (tone.GAMUT_LIMITS)
for L in lim:
    print('  limit %.6f: comp(0.5) %.6f comp(0.9) %.9f comp(1.0) %.9f comp(L) %.12f' %
          (L, comp(0.5, .8, L, 1.2), comp(0.9, .8, L, 1.2), comp(1.0, .8, L, 1.2), comp(L, .8, L, 1.2)))

# AgX, three.js (GLSL mat3(a, b, c) has columns a, b, c; rows written out here)
# sRGB <-> Rec.2020: exact, from colour-science (three.js types these to 4 digits; the
# project uses exact matrices so greys stay grey)
# derived from the primaries (colour-science's sRGB object carries the standard's rounded
# matrix, which does not map white to white exactly)
npm = colour.normalised_primary_matrix
w = np.array([0.3127, 0.3290])
S2R = (np.linalg.inv(npm(np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]), w))
       @ npm(np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]), w)).tolist()
R2S = np.linalg.inv(np.array(S2R)).tolist()
S2R_3JS = [[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0113], [0.0164, 0.0880, 0.8956]]
INS = [[0.856627153315983, 0.0951212405381588, 0.0482516061458583],
       [0.137318972929847, 0.761241990602591, 0.101439036467562],
       [0.11189821299995, 0.0767994186031903, 0.811302368396859]]
OUT = [[1.1271005818144368, -0.11060664309660323, -0.016493938717834573],
       [-0.1413297634984383, 1.157823702216272, -0.016493938717834257],
       [-0.14132976349843826, -0.11060664309660294, 1.2519364065950405]]
def mul(A, x): return [sum(A[i][j] * x[j] for j in range(3)) for i in range(3)]
def poly(x): return (15.5 * x**6 - 40.14 * x**5 + 31.96 * x**4 - 6.868 * x**3 + 0.4298 * x**2
                     + 0.1191 * x - 0.00232)
def agx(rgb):
    c = mul(INS, mul(S2R, rgb))
    c = [min(max((np.log2(max(u, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0), 1) for u in c]
    c = mul(OUT, [poly(u) for u in c])
    return mul(R2S, [max(u, 0) ** 2.2 for u in c])
print('\nAgX (three.js port), linear sRGB in -> linear sRGB out (before any gamut step)')
for x in ([0.0, 0.0, 0.0], [0.01] * 3, [0.18] * 3, [1.0] * 3, [16.0] * 3, [100.0] * 3,
          [0.3, 0.05, 0.12], [3.0, 0.5, 1.2], [30.0, 5.0, 12.0]):
    y = agx(x)
    print('  in %-20s out %s' % (x, np.array2string(np.array(y), precision=10)))
print('\nmax |three.js sRGB->Rec2020 - exact| = %.2e' % np.abs(np.array(S2R_3JS) - np.array(S2R)).max())
g = np.array([agx([u] * 3) for u in np.logspace(-4, 4, 200)])
print('grey 1e-4 .. 1e4: largest channel spread %.2e' % np.ptp(g, axis=1).max())
