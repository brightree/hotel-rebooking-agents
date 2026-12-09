"""Setting B: map of equilibrium regimes over (tau, m).

For each (tau, m) with t = 1:
  * does the markdown (MD) equilibrium survive deviations all the way up to lam_bar?
  * does the uniform-price (U) equilibrium survive just below / just above lam_U' (the analytic
    threshold from 09_uniform_threshold.py), and at lam = 1?
  * are there other symmetric pure equilibria?  (fixed points of the period-1 best response)

A number in brackets after ok/FAIL is how many deviation prices were left out because the period-2
game has no pure-strategy equilibrium there.

Run:  python3 03_equilibrium_map.py
"""
import numpy as np
from model import Par, check_symmetric, best_response1, closed_forms, lam_U_prime

TOL = 2e-6


def check(p, lam, tau, m):
    c = check_symmetric(p, Par(lam=lam, m=m, tau=tau))
    return ("ok" if c["gain"] < TOL else "FAIL") + (f"[{c['unresolved']}]" if c["unresolved"] else "")


def other_symmetric(lam, tau, m, grid=np.linspace(0.3, 1.4, 45)):
    """Symmetric prices p with BR(p) = p (within grid resolution)."""
    par = Par(lam=lam, m=m, tau=tau)
    found = []
    for p in grid:
        br, _, _ = best_response1(p, par, n=401)
        if abs(br - p) < 0.6 * (grid[1] - grid[0]):
            # polish: iterate the best response a few times
            q = br
            for _ in range(6):
                q, _, _ = best_response1(q, par, n=401)
            if check_symmetric(q, par)["gain"] < TOL:
                found.append(round(float(q), 3))
    return sorted(set(found))


if __name__ == "__main__":
    print(" tau    m | lam_U  lam_U'  lam_bar | MD at 0.5/0.9/0.99 of min(lam_bar,1) | "
          "U at 0.98 lam_U' / 1.02 lam_U' / lam=1 | lam_q (q_hat >= 2t up to here)")
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        for m in [0.5, 1.0, 2.0]:
            par = Par(m=m, tau=tau)
            cf = closed_forms(par)
            lu = lam_U_prime(par)
            top = min(cf["lam_bar"], 1.0)
            mds = " ".join(check(1.0, f * top, tau, m) for f in (0.5, 0.9, 0.99))
            us = " ".join(check(cf["p_U"], x, tau, m) for x in (0.98 * lu, 1.02 * lu, 1.0))
            print(f" {tau:.1f}  {m:.1f} | {cf['lam_U']:.3f}  {lu:.3f}  {cf['lam_bar']:7.3f} | "
                  f"{mds} | {us} | {cf['lam_q']:.3f}", flush=True)
    print("\nOther symmetric equilibria (prices p1 that are mutual best responses):")
    for tau, m in [(0.6, 1.0), (0.8, 1.0), (0.4, 1.0)]:
        cf = closed_forms(Par(m=m, tau=tau))
        for lam in [0.1, 0.3, 0.5, 0.8]:
            print(f"  tau={tau} m={m} lam={lam}: eq p1 = {other_symmetric(lam, tau, m)}  "
                  f"(p_U={cf['p_U']:.3f}, lam_U={cf['lam_U']:.3f}, lam_bar={cf['lam_bar']:.3f})", flush=True)
