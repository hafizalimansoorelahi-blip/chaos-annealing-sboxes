"""Portable elementary functions for the lattice maps and the Metropolis rule.

Every function below uses only IEEE-754 binary64 addition, subtraction, multiplication, division,
square root, comparisons and floor, each of which is correctly rounded by the standard. The results
are therefore bit-identical on every IEEE-754 platform, provided that the compiler neither fuses a
multiply and an add nor reorders operations (CPython and Numba without fastmath do neither).
Library sin, cos, arccos and exp are not used: their last bit differs between maths libraries, and
the chaotic lattice amplifies a one-ulp difference to order one within a few dozen steps.

The module depends on the standard library only, so the cross-platform test can run it on a
machine without NumPy or Numba; sbox12d/core.py compiles the same functions with Numba.
"""
import math

# sin(pi t) = t * sum_k SIN[k] t^(2k),   SIN[k] = (-1)^k pi^(2k+1) / (2k+1)!
SIN = (3.141592653589793, -5.16771278004997, 2.5501640398773455, -0.5992645293207921,
       0.08214588661112823, -0.0073704309457143504, 0.00046630280576761255, -2.1915353447830217e-05,
       7.952054001475513e-07, -2.2948428997269873e-08)
# cos(pi u) = sum_k COS[k] u^(2k),       COS[k] = (-1)^k pi^(2k) / (2k)!
COS = (1.0, -4.934802200544679, 4.0587121264167685, -1.3352627688545895, 0.2353306303588932,
       -0.02580689139001406, 0.0019295743094039231, -0.0001046381049248457, 4.303069587032947e-06,
       -1.3878952462213771e-07)
# exp(r) = sum_n EXP[n] r^n,             EXP[n] = 1 / n!
EXP = (1.0, 1.0, 0.5, 0.16666666666666666, 0.041666666666666664, 0.008333333333333333,
       0.001388888888888889, 0.0001984126984126984, 2.48015873015873e-05, 2.7557319223985893e-06,
       2.755731922398589e-07, 2.505210838544172e-08, 2.08767569878681e-09, 1.6059043836821613e-10,
       1.1470745597729725e-11)
LN2_HI = 6.93147180369123816490e-01      # fdlibm split of ln 2: k * LN2_HI is exact for |k| < 2^11
LN2_LO = 1.90821492927058770002e-10
INV_LN2 = 1.44269504088896338700e+00


def sinpi(t):
    """sin(pi t) for 0 <= t < 2. Reduction steps are exact (Sterbenz); |error| below 2 ulp."""
    sign = 1.0
    if t >= 1.0:
        t = t - 1.0
        sign = -1.0
    if t > 0.5:
        t = 1.0 - t
    if t <= 0.25:
        z = t * t
        p = SIN[9]
        for k in range(8, -1, -1):
            p = p * z + SIN[k]
        return sign * (t * p)
    u = 0.5 - t
    z = u * u
    p = COS[9]
    for k in range(8, -1, -1):
        p = p * z + COS[k]
    return sign * p


def exp_neg(z):
    """exp(z) for z <= 0 (the Metropolis rule only needs z <= 0)."""
    if z < -745.0:
        return 0.0
    k = math.floor(z * INV_LN2 + 0.5)          # k <= 0
    kf = float(k)
    r = (z - kf * LN2_HI) - kf * LN2_LO        # |r| <= ln2 / 2 (approximately)
    p = EXP[14]
    for n in range(13, -1, -1):
        p = p * r + EXP[n]
    scale = 1.0                                 # 2^k by exact repeated squaring of 1/2
    base = 0.5
    m = -k
    while m > 0:
        if m & 1:
            scale = scale * base
        base = base * base
        m >>= 1
    return p * scale


def chebyshev3(x):
    """(cos(3 arccos(2x - 1)) + 1) / 2, evaluated through cos(3 arccos y) = 4y^3 - 3y."""
    y = 2.0 * x - 1.0
    return (y * (4.0 * y * y - 3.0) + 1.0) / 2.0


TWO_PI = 2.0 * math.pi
CIRCLE_K = 0.5 / TWO_PI


def _rule30(b):
    left = ((b >> 1) | (b << 7)) & 0xFF
    right = ((b << 1) | (b >> 7)) & 0xFF
    return left ^ (b | right)


RULE30 = [_rule30(b) for b in range(256)]
REV8 = [int(f"{b:08b}"[::-1], 2) for b in range(256)]


def maps_portable(x):
    """The twelve maps f1..f12 of Eqs. (2)-(13) on a list x (pure-Python reference)."""
    F = [0.0] * 12
    F[0] = 3.99 * x[0] * (1.0 - x[0])
    F[1] = sinpi(x[1]) / 2.0 + 0.5
    v = 2.6 * x[2] - 2.4 * (x[2] * x[2] * x[2])
    F[2] = min(max(v, 0.0), 1.0)
    F[3] = 2.0 * x[3] if x[3] < 0.5 else 2.0 * (1.0 - x[3])
    F[4] = chebyshev3(x[4])
    F[5] = (3.7 * x[5]) % 1.0
    F[6] = math.sqrt(abs(sinpi(x[6])))
    F[7] = (x[7] + 0.1 - CIRCLE_K * sinpi(2.0 * x[7])) % 1.0
    F[8] = RULE30[int(256.0 * x[8])] / 256.0
    mu = 3.7 + 0.29 * sinpi(2.0 * x[10])
    F[9] = mu * x[9] * (1.0 - x[9])
    F[10] = (0.9 / (x[10] * x[10] + 0.15)) % 1.0
    F[11] = REV8[int(256.0 * x[11])] / 256.0
    return F
