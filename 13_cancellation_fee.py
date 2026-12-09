"""Cancellation fee (Section 6.2): a user who rebooks at hotel j pays p2j + f_j instead of p2j.

A. Closed forms without uncertainty (theta = 1), sympy.
   - symmetric fee f below the markdown: prices are unchanged and profit rises by lam*f/2;
   - a hotel's gain from raising its own fee, at any symmetric fee f:  lam*(t - 2*tau/3 - f)/S,
     S = 2t + 4*tau*lam/(3m), which is positive for every fee below the markdown t - p2*.
B. Solver check of A (period-1 prices are best responses over the whole grid, not assumed).
C. What the solver finds once the fee reaches the markdown (reported, not used in the paper).
D. The same exercise with uncertainty (theta = 0.5), solver only.
"""
import numpy as np
import sympy as sp
from model import Par, solve, best_response1, closed_forms

# ----------------------------------------------------------------- A. closed forms, theta = 1
t, tau, m, lam, f, g, x = sp.symbols("t tau m lambda f g x", positive=True)
pA, pB = sp.symbols("pA pB")
foc2 = [lam * x + m * (sp.Rational(1, 2) + (pB - 2 * pA) / (2 * tau)),            # price-cut branch of A
        lam * (1 - x) + m * (sp.Rational(1, 2) + (pA - 2 * pB) / (2 * tau))]
p2 = sp.solve(foc2, [pA, pB], dict=True)[0]
xu = sp.solve(sp.Eq(x, sp.Rational(1, 2) + ((p2[pB] + g) - (p2[pA] + f)) / (2 * t)), x)[0]
qA, qB = [sp.simplify(p2[k].subs(x, xu)) for k in (pA, pB)]
# users pay p2 + fee whatever the early price, so early prices are set for non-users only: p1 = t
PiA = (1 - lam) * t / 2 + lam * xu * (qA + f) + m * qA * (sp.Rational(1, 2) + (qB - qA) / (2 * tau))
S = 2 * t + 4 * tau * lam / (3 * m)
p2s = tau * (1 + lam / m)
Pi_star = (1 - lam) * t / 2 + (lam + m) * p2s / 2

print("A. closed forms (theta = 1)")
print("  users' share at A = 1/2 - (f - g)/S :", sp.simplify(xu - (sp.Rational(1, 2) - (f - g) / S)) == 0)
print("  symmetric fee: late price = p2*      :", sp.simplify(qA.subs(g, f) - p2s) == 0)
print("  symmetric fee: profit = Pi* + lam f/2 :", sp.simplify(PiA.subs(g, f) - Pi_star - lam * f / 2) == 0)
dPi = sp.diff(PiA, f)
print("  dPiA/df at f = g equals lam (t - 2 tau/3 - f)/S :",
      sp.simplify(dPi.subs(g, f) - lam * (t - 2 * tau / 3 - f) / S) == 0)
print("  markdown t - p2* is below t - 2 tau/3 (so the gain is positive up to the markdown):",
      sp.simplify((t - 2 * tau / 3) - (t - p2s) - tau * (sp.Rational(1, 3) + lam / m)) == 0)
print("  d2PiA/df2 =", sp.factor(sp.diff(PiA, f, 2)), " (negative: profit is concave in the own fee)")

# ----------------------------------------------------------------- B. solver check, theta = 1
dPi_fn = sp.lambdify((t, tau, m, lam, f), lam * (t - 2 * tau / 3 - f) / S)


def eq_prices(par, start, n_iter=60):
    """Alternating period-1 best responses over the whole price grid."""
    a, b = start
    for _ in range(n_iter):
        a2, _, badA = best_response1(b, par, "A")
        b2, _, badB = best_response1(a2, par, "B")
        chg = max(abs(a2 - a), abs(b2 - b))
        a, b = a2, b2
        if chg < 1e-7:
            break
    return a, b, chg, badA + badB


def profit(par, a, b):
    s = solve(np.array([a]), np.array([b]), par)
    return {k: float(v[0]) for k, v in s.items()}


print("\nB. solver, theta = 1 (t = 1).  fee below the markdown; 'own-fee gain' = [PiA(f+h, f) - PiA(f-h, f)]/2h, h = 0.002")
print("  tau  lam   m  | markdown |  fee  |  p1      p2      Pi(solver)  Pi*+lam f/2 | own-fee gain  closed form | left out")
worst_pi, worst_d = 0.0, 0.0
for tau_, lam_, m_ in [(0.6, 0.2, 1.0), (0.8, 0.1, 1.0), (0.4, 0.2, 1.0), (0.6, 0.3, 0.5), (0.8, 0.2, 2.0)]:
    cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_))
    md = 1.0 - cf["p2_MD"]
    for share in (0.0, 0.3, 0.6, 0.9):
        fee = share * md
        par = Par(lam=lam_, tau=tau_, m=m_, feeA=fee, feeB=fee)
        a, b, chg, bad = eq_prices(par, (1.0, 1.0))
        s = profit(par, a, b)
        h = 0.002
        up = Par(lam=lam_, tau=tau_, m=m_, feeA=fee + h, feeB=fee)
        dn = Par(lam=lam_, tau=tau_, m=m_, feeA=max(fee - h, 0.0), feeB=fee)
        au, bu, cu, badu = eq_prices(up, (a, b))
        ad, bd, cd, badd = eq_prices(dn, (a, b))
        num = (profit(up, au, bu)["piA"] - profit(dn, ad, bd)["piA"]) / (fee + h - max(fee - h, 0.0))
        mid = 0.5 * (fee + h + max(fee - h, 0.0))                       # the one-sided difference at f = 0 is centred at h/2
        exact = float(dPi_fn(1.0, tau_, m_, lam_, mid))
        target = cf["pi_MD"] + lam_ * fee / 2
        worst_pi = max(worst_pi, abs(s["piA"] - target), abs(a - 1.0), abs(b - 1.0), abs(s["p2A"] - cf["p2_MD"]))
        worst_d = max(worst_d, abs(num - exact))
        print(f"  {tau_:.1f}  {lam_:.2f} {m_:.1f} |  {md:.3f}   | {fee:.3f} | {a:.4f}  {s['p2A']:.4f}  {s['piA']:.5f}     {target:.5f}    |"
              f"   {num:+.5f}     {exact:+.5f}   | {bad + badu + badd}  (conv {max(chg, cu, cd):.0e})")
print(f"  largest gap, prices and profit vs closed form: {worst_pi:.1e};  own-fee gain vs closed form: {worst_d:.1e}")

# ----------------------------------------------------------------- C. fee at or above the markdown
print("\nC. solver, theta = 1, tau = 0.6, lam = 0.2, m = 1: symmetric fee at or above the markdown (0.28).  Benchmark profit 0.8")
print("   The alternating best responses are started from two pairs of early prices; the outcome depends on the start.")
print("   'kink' = the symmetric candidate p1 = p2* + f, p2 = p2* (profit (1+m) p2*/2 + f/2 = 0.72 + f/2)")
for start in ((1.0, 1.0), (0.8, 1.2)):
    print(f"   start {start}")
    print("   fee  |  p1A     p1B     p2A     p2B    user pays (A)   PiA     PiB   | conv   left out | kink profit")
    for fee in (0.28, 0.29, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 1.00):
        par = Par(lam=0.2, tau=0.6, m=1.0, feeA=fee, feeB=fee)
        a, b, chg, bad = eq_prices(par, start)
        s = profit(par, a, b)
        print(f"  {fee:.2f}  | {a:.4f}  {b:.4f}  {s['p2A']:.4f}  {s['p2B']:.4f}    {s['cA']:.4f}      {s['piA']:.4f}  {s['piB']:.4f} | {chg:.0e}  {bad}"
              f"        | {0.72 + fee / 2:.4f}")
print("   (conv well above 1e-7 = the alternating best responses did not settle from that start)")

# ----------------------------------------------------------------- D. with uncertainty
print("\nD. solver, theta = 0.5 (t = 1, m = 1): symmetric fee as a share of the markdown p1* - p2* without a fee")
print("  tau  lam  | share |  fee   |  p1      p2(weak)  user's expected price  non-user pays   Pi      | conv   left out")
for tau_, lam_ in [(0.6, 0.2), (0.8, 0.1)]:
    base = Par(lam=lam_, tau=tau_, theta=0.5)
    cf = closed_forms(base)
    p1s, p2s_ = cf["p1_MD"], cf["p2_MD"]
    tau_H = p1s + max(0.5, 0.5 * (p1s - p2s_) / 0.5) + 0.5
    start = (p1s, p1s)
    for share in (0.0, 0.25, 0.5, 0.75):
        fee = share * (p1s - p2s_)
        par = Par(lam=lam_, tau=tau_, theta=0.5, tau_H=tau_H, feeA=fee, feeB=fee)
        a, b, chg, bad = eq_prices(par, start)
        s = profit(par, a, b)
        start = (a, b)
        print(f"  {tau_:.1f}  {lam_:.2f} | {share:.2f}  | {fee:.4f} | {a:.4f}  {s['p2A']:.4f}        {s['cA']:.4f}             {a:.4f}       {s['piA']:.5f} | {chg:.0e}  {bad}")
