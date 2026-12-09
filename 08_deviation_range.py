"""Setting B: over which range of early-price deviations is the markdown equilibrium verified?

Candidate: p1 = t at both hotels, p2 = tau(1 + lam/m).  Hotel A deviates to an early price q.

Analytical fact.  With half of the users on board, A prefers to give up late travellers and charge its
users the full q ("milking") rather than compete in period 2 iff
        lam q / 2  >  (m + lam) p2 / 2     <=>     q > q_hat = (m + lam)^2 tau / (m lam)  >= 4 tau.
Users foresee this, so for q > q_hat the period-2 game has no pure-strategy equilibrium.  Such prices
only make sense if travellers would pay any price.  The paper assumes that early travellers value a
stay at v in [2t, q_hat] and never pay more than v: the market is then covered wherever demand is
positive, and no hotel can charge more than q_hat.  Such a v exists iff q_hat >= 2t, i.e. for every
lam if tau >= t/2 and for lam <= lam_q = m[(t - tau) - sqrt(t(t - 2 tau))]/tau otherwise.

This script checks, for q in [0, q_hat):
  * the continuation always converges to a pure-strategy equilibrium (so q_hat is where trouble starts);
  * no deviation is profitable.

Run:  python3 08_deviation_range.py
"""
import numpy as np
from model import Par, solve, closed_forms

if __name__ == "__main__":
    print(" tau    m    lam | q_hat | unresolved points below q_hat | best deviation q, gain | "
          "first unresolved q on [0, 4] | q_hat >= 2t")
    worst, n_adm = -np.inf, 0
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        for m in [0.5, 1.0, 2.0]:
            lam_bar = m * (1 - tau) / tau
            for f in [0.25, 0.5, 0.9, 0.99]:
                lam = f * min(lam_bar, 1.0)
                par = Par(lam=lam, m=m, tau=tau)
                q_hat = (m + lam) ** 2 * tau / (m * lam)
                base = float(solve(np.array([1.0]), 1.0, par)["piA"][0])
                assert abs(base - closed_forms(par)["pi_MD"]) < 1e-9
                g = np.linspace(0.0, 0.999 * q_hat, 3001)
                s = solve(g, 1.0, par)
                bad = int((s["err"] > 1e-6).sum())
                i = int(s["piA"].argmax())
                gain = s["piA"][i] - base
                adm = q_hat >= 2.0
                if adm:
                    worst, n_adm = max(worst, gain), n_adm + 1
                g2 = np.linspace(0.0, 4.0, 4001)
                e2 = solve(g2, 1.0, par)["err"] > 1e-6
                first = f"{g2[e2][0]:.3f}" if e2.any() else "none"
                print(f" {tau:.1f}  {m:.1f}  {lam:.3f} | {q_hat:5.3f} | {bad:3d} | {g[i]:.3f}  {gain:+.1e} | {first} | "
                      f"{'yes' if adm else 'no'}", flush=True)
    print(f"\nLargest gain from any deviation below q_hat in the {n_adm} rows with q_hat >= 2t: {worst:+.2e}")
