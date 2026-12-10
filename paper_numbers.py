"""Numbers quoted in the paper that no other script prints.

A. Section 5, illustration (t = 1, tau = 0.6, m = 1, theta = 0.5, lambda = 0.2) and the adoption level
   at which the user's gain turns negative.
B. Section 5, illustration with the magnitudes reported by Kmiecik & Antonio (2026):
   rebooked share of all reservations 0.94 %, relative markdown 17.1 %.
C. Section 6.2, mixed subgame (A rebookable, B shielded): closed forms against the solver.
D. Section 6.2 ("Adoption"), adoption with a common rebooking fee.
E. Section 6.2, where shielding alone pays although phi = 0 (adoption near the top of the admissible range).
F. Section 5, the calibration of B with a cost per occupied room equal to a share k of the early rate.
"""
import numpy as np
import sympy as sp
from model import Par, solve, best_response1, closed_forms


def bisect(fn, lo, hi, n=200):
    flo = fn(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if (fn(mid) > 0) == (flo > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def groups(par):
    """Expected gain or loss of each group relative to the benchmark, and the profit change."""
    cf = closed_forms(par)
    p1, p2, th = cf["p1_MD"], cf["p2_MD"], par.theta
    return dict(p1=p1, p2=p2, user=th * (par.t - p2) - (1 - th) * (p1 - par.t), nonuser=-(p1 - par.t),
                late=-th * par.tau * par.lam / par.m, dPi=cf["pi_MD"] - cf["pi0"], pi0=cf["pi0"])


def tauH_min(par):
    """Lower bound of Assumption 2."""
    cf = closed_forms(par)
    p1, p2, th = cf["p1_MD"], cf["p2_MD"], par.theta
    return p1 + max(par.t / 2, th * (p1 - p2) / (1 - th))


# ----------------------------------------------------------------- A
print("A. illustration: t = 1, tau = 0.6, m = 1, theta = 0.5, lambda = 0.2")
base = Par(lam=0.2, tau=0.6, m=1.0, theta=0.5)
tH = tauH_min(base)
for tau_H in (tH, 2.0):
    g = groups(Par(lam=0.2, tau=0.6, m=1.0, theta=0.5, tau_H=tau_H))
    print(f"  tau_H = {tau_H:.3f}: p1* = {g['p1']:.4f}, p2* = {g['p2']:.4f}, user {g['user']:+.4f}, non-user {g['nonuser']:+.4f}, "
          f"late {g['late']:+.4f}, hotel {g['dPi']:+.4f} = {100 * g['dPi'] / g['pi0']:.2f}% of benchmark profit {g['pi0']:.4f}")
print("  (the first tau_H is the lower bound of Assumption 2; profit levels, not the changes, depend on tau_H)")
lam0 = bisect(lambda l: groups(Par(lam=l, tau=0.6, m=1.0, theta=0.5))["user"], 0.05, 0.66)
print(f"  the user's gain is zero at lambda = {lam0:.4f}")

# ----------------------------------------------------------------- B
print("\nB. reported magnitudes: rebooked share of all reservations 0.94 %, relative markdown 17.1 %  (t = 1)")
share, md = 0.0094, 0.171
for m_ in (1.0, 0.5, 2.0):
    lam_ = share * (1 + m_) / (1 - share)         # rebooked / all reservation records = lam / (1 + m + lam), theta = 1
    tau_ = (1 - md) / (1 + lam_ / m_)             # (t - p2*)/t = md with p1* = t
    par = Par(lam=lam_, tau=tau_, m=m_)
    cf = closed_forms(par)
    soft, reb = tau_ * lam_ / 2, lam_ * (1 - cf["p2_MD"]) / 2
    print(f"  theta = 1, m = {m_:.1f}: lambda = {lam_:.4f}, tau/t = {tau_:.4f}, softer late pricing {soft:.5f}, rebates {reb:.5f}, "
          f"ratio {soft / reb:.2f} (= tau/(t - p2*) = {tau_ / (1 - cf['p2_MD']):.2f}), "
          f"profit {cf['pi_MD'] - cf['pi0']:+.5f} = {100 * (cf['pi_MD'] - cf['pi0']) / cf['pi0']:.2f}%")
print(f"  ratio without the adoption term: (1 - md)/md = {(1 - md) / md:.2f}")
th_, m_ = 0.5, 1.0
lam_ = share * (1 + m_) / (th_ * (1 - share))     # rebooked share = lam theta / (1 + m + lam theta)


def rel_md(tau_):
    cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_, theta=th_))
    return (cf["p1_MD"] - cf["p2_MD"]) / cf["p1_MD"] - md


tau_ = bisect(rel_md, 0.5, 0.99)
for label, tau_H in (("lower bound of Assumption 2", tauH_min(Par(lam=lam_, tau=tau_, m=m_, theta=th_))), ("2t", 2.0)):
    g = groups(Par(lam=lam_, tau=tau_, m=m_, theta=th_, tau_H=tau_H))
    print(f"  theta = 0.5, m = 1: lambda = {lam_:.4f}, tau/t = {tau_:.4f}, tau_H = {tau_H:.3f} ({label}): "
          f"profit {g['dPi']:+.5f} = {100 * g['dPi'] / g['pi0']:.2f}%")
# profit change relative to the leakage the industry measures (rebates actually paid, theta lam/2 (p1* - p2*))
print("  profit change / measured leakage, m = 1 (theta = 1 is the case in the text):")
for th_ in (1.0, 0.75, 0.5):
    lam_ = share * (1 + m_) / (th_ * (1 - share))

    def rel_md(tau_):
        cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_, theta=th_))
        return (cf["p1_MD"] - cf["p2_MD"]) / cf["p1_MD"] - md

    tau_ = bisect(rel_md, 0.5, 0.99)
    cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_, theta=th_))
    leak = th_ * lam_ / 2 * (cf["p1_MD"] - cf["p2_MD"])
    dpi = cf["pi_MD"] - cf["pi0"]
    print(f"    theta = {th_:.2f}: lambda = {lam_:.4f}, tau/t = {tau_:.4f}, leakage {leak:.5f}, profit change {dpi:+.5f}, "
          f"ratio {dpi / leak:.2f}")

# ----------------------------------------------------------------- C
print("\nC. mixed subgame, A rebookable and B shielded (phi = 0): closed forms (as in closed_forms.py, section D) against the solver")
t, tau, m, lam, xu, p1A, p1B = sp.symbols("t tau m lambda x_u p_1A p_1B", positive=True)
half, kap = sp.Rational(1, 2), tau / m
p2A = tau + sp.Rational(4, 3) * kap * lam * xu
p2B = tau + sp.Rational(2, 3) * kap * lam * xu
xu_s = sp.solve(sp.Eq(xu, half + (p1B - p2A) / (2 * t)), xu)[0]
xn = half + (p1B - p1A) / (2 * t)
DA = half + (p2B - p2A) / (2 * tau)
PiA = ((1 - lam) * xn * p1A + lam * xu * p2A + m * p2A * DA).subs(xu, xu_s)
PiB = ((1 - lam) * (1 - xn) * p1B + lam * (1 - xu) * p1B + m * p2B * (1 - DA)).subs(xu, xu_s)
sol = sp.solve([sp.diff(PiA, p1A), sp.diff(PiB, p1B)], [p1A, p1B], dict=True)[0]
closed = sp.lambdify((t, tau, m, lam), [sol[p1A], sol[p1B], PiA.subs(sol), PiB.subs(sol), xu_s.subs(sol)])
print("  tau  lam   m  |  p1A: closed, solver |  p1B: closed, solver |  PiA: closed, solver |  PiB: closed, solver | left out")
worst = 0.0
for tau_, lam_, m_ in [(0.6, 0.05, 1.0), (0.6, 0.2, 1.0), (0.8, 0.1, 1.0), (0.8, 0.2, 2.0), (0.4, 0.1, 1.0), (0.4, 0.3, 0.5)]:
    c = [float(v) for v in closed(1.0, tau_, m_, lam_)]
    par = Par(lam=lam_, tau=tau_, m=m_, RA=True, RB=False)
    a, b = c[0], c[1]
    for _ in range(40):
        a2, _, badA = best_response1(b, par, "A", n=2001)
        b2, _, badB = best_response1(a2, par, "B", n=2001)
        chg, a, b = max(abs(a2 - a), abs(b2 - b)), a2, b2
        if chg < 1e-7:
            break
    s = solve(np.array([a]), np.array([b]), par)
    worst = max(worst, abs(a - c[0]), abs(b - c[1]), abs(float(s["piA"][0]) - c[2]), abs(float(s["piB"][0]) - c[3]))
    print(f"  {tau_:.1f}  {lam_:.2f} {m_:.1f} |  {c[0]:.5f} {a:.5f}  |  {c[1]:.5f} {b:.5f}  |  {c[2]:.5f} {float(s['piA'][0]):.5f}  |"
          f"  {c[3]:.5f} {float(s['piB'][0]):.5f}  | {badA + badB}")
print(f"  largest gap: {worst:.1e}")

# ----------------------------------------------------------------- D
print("\nD. adoption with a common rebooking fee f (theta = 1): users adopt until t - p2* - f = k")
f, k = sp.symbols("f k", positive=True)
lam_star = sp.solve(sp.Eq(t - tau * (1 + lam / m) - f, k), lam)[0]
dPi = lam / 2 * (tau * (2 + lam / m) - t) + lam * f / 2          # Proposition 3(i) plus the fee revenue
print("  lambda* =", sp.factor(lam_star))
print("  profit change at lambda* equals lambda* (tau - k)/2:", sp.simplify(dPi.subs(lam, lam_star) - lam_star * (tau - k) / 2) == 0)
print("  its derivative with respect to f:", sp.factor(sp.diff(lam_star * (tau - k) / 2, f)), " (negative when k < tau)")

# ----------------------------------------------------------------- E
print("\nE. shielding alone, phi = 0, t = 1, m = 1: Pi(N|R) - Pi(R|R) and Pi(R|N) - Pi(N|N) from the closed forms")
print("   (lam_max = largest adoption level allowed by Assumptions 1 and 3)")


def lam_max(tau_, m_=1.0):
    lam_bar = m_ * (1 - tau_) / tau_
    return lam_bar if tau_ >= 0.5 else m_ * ((1 - tau_) - np.sqrt(1 - 2 * tau_)) / tau_


def gaps(tau_, lam_, m_=1.0):
    c = [float(v) for v in closed(1.0, tau_, m_, lam_)]         # A rebookable, B shielded
    pi0 = 0.5 * (1 + m_ * tau_)
    pi_rr = pi0 + lam_ / 2 * (tau_ * (2 + lam_ / m_) - 1)
    return c[3] - pi_rr, c[2] - pi0


for tau_ in (0.3, 0.38, 0.4, 0.42, 0.45, 0.6):
    top = lam_max(tau_)
    grid = np.linspace(0.001, 0.999 * top, 2000)
    g = np.array([gaps(tau_, l)[0] for l in grid])
    pays = grid[g > 0]
    where = f"for lambda in [{pays.min():.3f}, {pays.max():.3f}]" if pays.size else "never"
    print(f"  tau = {tau_:.2f}: lam_max = {top:.3f}; shielding alone beats (R,R) {where}")
for lam_ in (0.05, 0.30, 0.35):
    d1, d2 = gaps(0.4, lam_)
    par = Par(lam=lam_, tau=0.4, m=1.0, RA=True, RB=False)
    c = [float(v) for v in closed(1.0, 0.4, 1.0, lam_)]
    a, b = c[0], c[1]
    for _ in range(40):
        a2, _, badA = best_response1(b, par, "A", n=2001)
        b2, _, badB = best_response1(a2, par, "B", n=2001)
        chg, a, b = max(abs(a2 - a), abs(b2 - b)), a2, b2
        if chg < 1e-7:
            break
    sv = solve(np.array([a]), np.array([b]), par)
    print(f"  tau = 0.40, lambda = {lam_:.2f}: Pi(N|R) - Pi(R|R) = {d1:+.6f}, Pi(R|N) - Pi(N|N) = {d2:+.6f}; "
          f"solver Pi(N|R) = {float(sv['piB'][0]):.6f} against closed form {c[3]:.6f} (left out {badA + badB})")

# ----------------------------------------------------------------- F
print("\nF. calibration of B with a cost c per occupied room, c = k x (observed early rate), m = 1")
print("   (prices rise by c and Delta Pi is unchanged; the reported 17.1% markdown is a share of the price p1* + c,")
print("    so the markdown in margins is deeper and tau/t lower; k = 0 reproduces B)")
m_ = 1.0                                               # section C reuses m_; reset it
for k_ in (0.0, 0.1, 0.2, 0.3):
    for th_ in (0.5, 0.75, 1.0):
        lam_ = share * (1 + m_) / (th_ * (1 - share))

        def rel_md_cost(tau_):
            cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_, theta=th_))
            p1 = cf["p1_MD"]                                   # margin; observed price p1 + c = p1 / (1 - k)
            return (p1 - cf["p2_MD"]) * (1 - k_) / p1 - md

        tau_ = bisect(rel_md_cost, 0.3, 0.99)
        cf = closed_forms(Par(lam=lam_, tau=tau_, m=m_, theta=th_))
        leak = th_ * lam_ / 2 * (cf["p1_MD"] - cf["p2_MD"])
        dpi = cf["pi_MD"] - cf["pi0"]
        print(f"  k = {k_:.1f}, theta = {th_:.2f}: tau/t = {tau_:.4f}, leakage {leak:.5f}, profit change {dpi:+.5f}, ratio {dpi / leak:.2f}")
