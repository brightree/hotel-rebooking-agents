"""Base model with demand uncertainty: numerical check of the closed forms in 06_uncertainty_and_adoption.py.

With probability theta late demand is weak (late transport cost tau < t: late prices fall and agents
re-book).  With probability 1 - theta it is strong (late transport cost tau_H): the late price ends at
tau_H, above the early price, and nobody re-books.

Two lower bounds on tau_H:
  (i)  a traveller without an agent does not gain from waiting:
       theta * p2 + (1 - theta) * tau_H >= p1*   <=>   tau_H >= p1* + theta (p1* - p2) / (1 - theta);
  (ii) tau_H >= p1* + c t.  With c = 0 some cases have a profitable deviation: a hotel raises its early
       price above tau_H, which commits it to a high late price in the strong state as well.  The paper
       assumes c = 1/2; the script runs c = 0, 1/2 and 1.

For each parameter point the script checks
  * the closed forms for the early price p1*(theta) and for profit against the solver;
  * that no early-price deviation q in [0, min(q_hat, 6t)) is profitable.  Early travellers' valuation
    v lies in [p1* + t, q_hat], and a price above v is never paid, so no higher deviation matters.
    Deviation prices with no pure-strategy continuation are left out and counted.

Run:  python3 10_uncertainty_check.py
"""
import numpy as np
from model import Par, solve, closed_forms, ERR_TOL

if __name__ == "__main__":
    print(" tau    m  theta   lam  tau_H | p1*     profit: solver - closed form | best deviation q, gain | "
          "left out | q_hat  p1*+t | Pi - Pi0")
    n_cases, n_empty, summary = 0, 0, {}
    for tau in [0.3, 0.4, 0.6, 0.8]:
        for m in [0.5, 1.0, 2.0]:
            lam_bar = m * (1 - tau) / tau
            for th in [0.25, 0.5, 0.75]:
                for f in [0.1, 0.5, 0.9]:
                    lam = f * min(lam_bar, 1.0)
                    cf0 = closed_forms(Par(lam=lam, m=m, tau=tau, theta=th))
                    p1, p2 = cf0["p1_MD"], cf0["p2_MD"]
                    bound = p1 + th * (p1 - p2) / (1 - th)
                    for c in [0.0, 0.5, 1.0]:
                        par = Par(lam=lam, m=m, tau=tau, theta=th, tau_H=max(bound, p1 + c * 1.0))
                        cf = closed_forms(par)
                        base = float(solve(np.array([p1]), p1, par)["piA"][0])
                        g = np.linspace(0.0, min(0.999 * cf["q_hat"], 6.0), 1501)
                        s = solve(g, p1, par)
                        v = np.where(s["err"] > ERR_TOL, -np.inf, s["piA"])
                        i = int(v.argmax())
                        empty = cf["q_hat"] < p1 + par.t
                        n_cases, n_empty = n_cases + 1, n_empty + empty
                        if not empty:
                            w, k = summary.get(c, (-np.inf, 0))
                            summary[c] = (max(w, v[i] - base), k + (v[i] - base > 2e-6))
                        print(f" {tau:.1f}  {m:.1f}  {th:.2f}  {lam:.3f}  {par.tau_H:.3f} | {p1:.4f}  "
                              f"{base - cf['pi_MD']:+.1e} | {g[i]:.3f}  {v[i] - base:+.1e} | "
                              f"{int(np.isinf(v).sum()):4d} | {cf['q_hat']:6.2f}  {p1 + par.t:.2f}"
                              f"{' (no admissible v)' if empty else ''} | {base - cf['pi0']:+.4f}", flush=True)
    print(f"\n{n_cases} cases; {n_empty} have q_hat < p1* + t (no admissible valuation).  Among the others:")
    for c, (w, k) in summary.items():
        print(f"  tau_H >= p1* + {c:g} t:  {k} cases with a profitable deviation, largest gain {w:+.2e}")
