"""Setting B: is the markdown equilibrium the only symmetric pure-strategy equilibrium below lam_U'?

For each (tau, m) and lam = 0.5, 0.95 of lam_U', list every symmetric early price in [0.3, 1.4] that is
a mutual best response (search of 03_equilibrium_map.other_symmetric).  Expected: [1.0] only (p1 = t).
The last column is the number of deviation prices left out at each equilibrium found because the
period-2 game has no pure-strategy equilibrium there.

Run:  python3 11_uniqueness_check.py
"""
import importlib
from model import Par, check_symmetric, lam_U_prime

other_symmetric = importlib.import_module("03_equilibrium_map").other_symmetric

if __name__ == "__main__":
    print(" tau   m   lam (share of lam_U') | symmetric equilibria found (early price) | deviations left out")
    for tau in [0.5, 0.6, 0.7, 0.8]:
        for m in [0.5, 1.0, 2.0]:
            lu = lam_U_prime(Par(m=m, tau=tau))
            for f in [0.5, 0.95]:
                lam = f * lu
                eq = other_symmetric(lam, tau, m)
                out = [check_symmetric(p, Par(lam=lam, m=m, tau=tau))["unresolved"] for p in eq]
                print(f" {tau:.1f} {m:.1f}  {lam:.3f} ({f:.2f}) | {eq} | {out}", flush=True)
