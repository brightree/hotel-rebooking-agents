"""Setting C (agent re-shops across hotels, both refundable):
check the markdown candidate p1 = t, p2 = (m+lam) t tau / (m t + lam tau) against period-1 deviations.
Deviation prices with no pure-strategy continuation (low early prices) are left out and counted.

Run:  python3 check_switching_agent.py
"""
import numpy as np
from model import Par, solve, closed_forms, ERR_TOL

if __name__ == "__main__":
    grid = np.linspace(0.05, 2.0, 157)
    print(" tau    m   lam |  p2 num   p2 cf |  pi num   pi cf    pi0 | best dev p1  gain   | left out (of 157)")
    for tau, m in [(0.6, 1.0), (0.8, 1.0), (0.4, 1.0), (0.6, 0.5), (0.6, 2.0)]:
        for lam in [0.1, 0.3, 0.6, 0.9]:
            par = Par(lam=lam, m=m, tau=tau, agent="cross")
            cf = closed_forms(par)
            s = solve(np.array([1.0]), 1.0, par)
            base = float(s["piA"][0])
            d = solve(grid, 1.0, par)
            v = np.where(d["err"] > ERR_TOL, -np.inf, d["piA"])
            i = int(v.argmax())
            print(f" {tau:.1f}  {m:.1f}  {lam:.1f} | {float(s['p2A'][0]):.4f}  {cf['p2_C']:.4f} | "
                  f"{base:.4f}  {cf['pi_C']:.4f}  {cf['pi0']:.4f} | "
                  f"{grid[i]:.3f}   {v[i] - base:+.5f} | {int(np.isinf(v).sum())}", flush=True)
