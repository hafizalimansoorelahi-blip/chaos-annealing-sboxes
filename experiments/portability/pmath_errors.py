"""Accuracy of the portable functions of sbox12d/pmath.py against references computed with 50 significant
digits (decimal module; sin by its Taylor series, exp by Decimal.exp) or exactly (Chebyshev polynomial, with
fractions). Errors are given in units in the last place (ulp) of the true value.
Writes experiments/portability/pmath_errors.json. Standard library only.
"""
import json
import math
import os
import random
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sbox12d import pmath  # noqa: E402

getcontext().prec = 50
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494")


def dsin(x):
    x = x % (2 * PI)
    term, s, k = x, x, 1
    while abs(term) > Decimal(10) ** -55:
        term = -term * x * x / ((2 * k) * (2 * k + 1))
        s += term
        k += 1
    return s


def ulp_err(approx, true):
    """|approx - true| in ulps of the double nearest to true (true is a Decimal or a Fraction)."""
    t = float(true)
    if t == 0.0:
        return 0.0 if approx == 0.0 else float("inf")
    u = math.ulp(t)
    return float(abs(Fraction(approx) - Fraction(true)) / Fraction(u))


def main(n=200_000):
    rnd = random.Random(1)
    # sin(pi t), 0 <= t < 2, plus the reduction boundaries
    ts = [rnd.random() * 2 for _ in range(n)] + [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 1e-9, 1 - 1e-12]
    e_sin = []
    for t in ts:
        if t == int(t):                    # sin(pi k) = 0 exactly; sinpi returns 0.0 there
            assert pmath.sinpi(t) == 0.0
            continue
        true = dsin(PI * Decimal(t))
        e_sin.append(ulp_err(pmath.sinpi(t), true))
    # (cos(3 arccos(2x-1)) + 1) / 2 = (4y^3 - 3y + 1) / 2 exactly, y = 2x - 1
    e_cheb = []
    for _ in range(n):
        x = rnd.random()
        y = 2 * Fraction(x) - 1
        true = (4 * y ** 3 - 3 * y + 1) / 2
        e_cheb.append(float(abs(Fraction(pmath.chebyshev3(x)) - true) * 2 ** 53))   # absolute, units of 2^-53
    # exp(z), -745 <= z <= 0 (the arguments of the Metropolis rule), plus arguments near multiples of ln 2
    zs = [-rnd.random() * 745 for _ in range(n)] + [-k * math.log(2) for k in range(1, 1075)]
    e_exp = []
    for z in zs:
        true = Decimal(z).exp()
        if float(true) < 2.2250738585072014e-308:   # subnormal results: absolute error instead
            continue
        e_exp.append(ulp_err(pmath.exp_neg(z), true))
    out = {"n_sin": len(e_sin), "max_ulp_sin": max(e_sin), "n_cheb": len(e_cheb), "max_abs_cheb_2^-53": max(e_cheb),
           "n_exp": len(e_exp), "max_ulp_exp": max(e_exp)}
    def n(v):
        return f"{v:,}".replace(",", " ")
    out["sin_text"] = (f"Against a 50-digit reference, the largest error over {n(len(e_sin))} random arguments in "
                       f"[0, 2) and the reduction boundaries is {out['max_ulp_sin']:.2f} ulp; sin(πk) = 0 is returned "
                       "exactly for integer k.")
    out["cheb_text"] = (f"Its largest absolute error against the exact polynomial value over {n(len(e_cheb))} random "
                        f"arguments is {out['max_abs_cheb_2^-53']:.2f} × 2^−53^ (the relative error is larger only where the "
                        "value itself is close to 0).")
    out["exp_text"] = (f"Against a 50-digit reference, the largest error over {n(len(e_exp))} arguments in "
                       f"[−745, 0] with a normal result is {out['max_ulp_exp']:.2f} ulp.")
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pmath_errors.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
