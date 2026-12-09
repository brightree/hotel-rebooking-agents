"""Same-hotel rebooking: the base model with demand uncertainty, and endogenous adoption (symbolic).

(1) Demand uncertainty.  With probability theta late demand is WEAK (late travellers are
    price-sensitive, tau < t  -> prices fall -> agents re-book).  With probability 1-theta it is
    STRONG (late transport cost tau_H; the late price tau_H ends above the early price -> nobody
    re-books).  This gives early booking a rational motive and makes agent users respond to the
    early price as well.  theta = 1 is the model without uncertainty.
(2) Endogenous adoption.  Using the agent costs k (fee / set-up hassle); adoption lam* is where the
    per-user gain equals k.

Run:  python3 06_uncertainty_and_adoption.py
"""
import sympy as sp

lam, m, t, tau, th, k, tauH = sp.symbols("lambda m t tau theta k tau_H", positive=True)
p1A, p1B = sp.symbols("p_1A p_1B", positive=True)
kap = tau / m
half = sp.Rational(1, 2)

# ---- (1) demand uncertainty ------------------------------------------------
xu = half + (1 - th) * (p1B - p1A) / (2 * t + 4 * th * kap * lam / 3)   # users' split (fixed point solved)
xn = half + (p1B - p1A) / (2 * t)
p2A = tau + sp.Rational(2, 3) * kap * lam * (1 + xu)                     # weak-state late prices
p2B = tau + sp.Rational(2, 3) * kap * lam * (2 - xu)
DA = half + (p2B - p2A) / (2 * tau)
PiA = (1 - lam) * xn * p1A + lam * xu * ((1 - th) * p1A + th * p2A) + th * m * p2A * DA + (1 - th) * m * tauH / 2
foc = sp.diff(PiA, p1A).subs(p1B, p1A)
p1 = sp.simplify(sp.solve(foc, p1A)[0])
p2w = tau * (1 + lam / m)                                              # weak-state late price on the path
print("(1) demand uncertainty")
print("  p1*(theta) =", sp.factor(p1))
p1_clean = t * (1 + lam * th * (1 - th) * (3 * t - 2 * tau)
                / (3 * t * (1 - lam) + 3 * t * lam * (1 - th) ** 2 + 2 * th * tau * lam * (1 - lam) / m))
print("  equals t [1 + lam theta (1-theta)(3t - 2tau) / (3t(1-lam) + 3t lam (1-theta)^2 + 2 theta tau lam (1-lam)/m)]:",
      sp.simplify(p1 - p1_clean) == 0)
print("  p1* at theta=1:", sp.simplify(p1.subs(th, 1)), "| at theta=0:", sp.simplify(p1.subs(th, 0)))
sig = (1 - th) / (2 * t + 4 * th * kap * lam / 3)                       # -d x_u / d p1A
soc = -(1 - lam) / t - 2 * lam * sig * (1 - th) + sp.Rational(4, 9) * th * kap * lam**2 * sig**2
print("  second-order condition: d2 PiA/d p1A^2 = -(1-lam)/t - 2 lam sig (1-theta) + (4/9) theta tau lam^2 sig^2/m:",
      sp.simplify(sp.diff(PiA, p1A, 2) - soc) == 0)
print("    last term / second term =", sp.factor(sp.simplify(sp.Rational(4, 9) * th * kap * lam**2 * sig**2 / (2 * lam * sig * (1 - th)))),
      " (< 1/6, so the second derivative is negative)")
Pi = sp.simplify(PiA.subs({p1B: p1A}).subs(p1A, p1))          # expected profit
Pi0 = sp.simplify(Pi.subs(lam, 0))
split = th * lam / 2 * (tau * (2 + lam / m) - t) + (1 - lam * th) * (p1 - t) / 2
print("  Pi - Pi0 = theta (lam/2)[tau(2 + lam/m) - t] + (1 - lam theta)(p1* - t)/2:", sp.simplify(Pi - Pi0 - split) == 0)
print("  consumers in total: -(2)(Pi - Pi0); users gain theta (t - p2) - (1-theta)(p1* - t) each, "
      "non-users lose p1* - t, late travellers lose theta tau lam / m:",
      sp.simplify(lam * (th * (t - p2w) - (1 - th) * (p1 - t)) - (1 - lam) * (p1 - t) - th * tau * lam + 2 * (Pi - Pi0)) == 0)
print("  no gain from waiting without an agent iff tau_H >= p1* + theta (p1* - p2)/(1 - theta)")
dPi = sp.simplify(sp.diff(Pi, lam).subs(lam, 0))
print("  Pi(lam=0) =", Pi0)
print("  dPi/dlam at lam=0 =", sp.factor(dPi))
print("  d p1*/d lam at lam=0 =", sp.factor(sp.simplify(sp.diff(p1, lam).subs(lam, 0))))
for vals in [dict(t=1, tau=sp.Rational(6, 10), m=1), dict(t=1, tau=sp.Rational(4, 10), m=1), dict(t=1, tau=sp.Rational(8, 10), m=1)]:
    sub = {t: vals["t"], tau: vals["tau"], m: vals["m"]}
    row = []
    for thv in [sp.Rational(1, 4), half, sp.Rational(3, 4), 1]:
        for lv in [sp.Rational(1, 10), sp.Rational(3, 10)]:
            s2 = {**sub, th: thv, lam: lv}
            row.append(f"th={float(thv):.2f},lam={float(lv):.1f}: p1={float(p1.subs(s2)):.3f} p2w={float(p2w.subs(s2)):.3f} "
                       f"dPi={float((Pi - Pi0).subs(s2)):+.4f}")
    print(f"  tau={float(vals['tau'])}:")
    for r in row:
        print("     ", r)

# ---- (2) endogenous adoption (deterministic markdown regime) ----------------
print("\n(2) endogenous adoption with agent cost k")
gain = t - tau * (1 + lam / m)                         # per-user saving
lam_star = sp.solve(sp.Eq(gain, k), lam)[0]
print("  lam*(k) =", sp.factor(lam_star))
PiMD = (1 - lam) * t / 2 + tau * (lam + m) ** 2 / (2 * m)
print("  p2 at lam* =", sp.simplify((tau * (1 + lam / m)).subs(lam, lam_star)))
print("  Pi at lam* - Pi0 =", sp.factor(sp.simplify(PiMD.subs(lam, lam_star) - (t + m * tau) / 2)))
print("  dPi/dk at lam* =", sp.factor(sp.simplify(sp.diff(PiMD.subs(lam, lam_star), k))))
print("  users' net surplus at lam* = 0 (free entry dissipates the gain); late travellers lose", sp.simplify((tau * lam / m).subs(lam, lam_star)), "each")
