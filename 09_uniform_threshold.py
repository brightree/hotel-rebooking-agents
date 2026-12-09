"""Setting B: from which adoption level does the uniform-price (U) equilibrium exist?

In the U candidate both hotels charge p_U in both periods.  The binding deviation is UPWARD: hotel A
raises its early price to q (aimed at non-users only) and lets its late price fall below q, while B
stays at p_U.  The U equilibrium survives this deviation iff lam >= lam_U', where lam_U' is the
positive root of a cubic in lam.  Below lam_U' the markdown equilibrium is the only symmetric
pure-strategy equilibrium found by the numerical search (11_uniqueness_check.py).

Run:  python3 09_uniform_threshold.py
"""
import sympy as sp

t, tau, m, lam, q, pA, x = sp.symbols("t tau m lambda q p_A x", positive=True)
half = sp.Rational(1, 2)
pU = (1 + m) * t * tau / (tau + m * t)

# continuation after A's upward deviation: A unconstrained in period 2, B clamped at p_U
sol = sp.solve([sp.Eq(pA, (tau + pU) / 2 + tau * lam * x / m),
                sp.Eq(x, half + (pU - pA) / (2 * t))], [pA, x], dict=True)[0]
pAs, xs = sp.simplify(sol[pA]), sp.simplify(sol[x])
prof = (1 - lam) * q * (half + (pU - q) / (2 * t)) + lam * xs * pAs + m * pAs * (half + (pU - pAs) / (2 * tau))
q_star = sp.simplify(sp.solve(sp.diff(prof, q), q)[0])
gain = sp.simplify(prof.subs(q, q_star) - (1 + m) * pU / 2)
cubic = sp.Poly(sp.expand(-sp.numer(sp.together(gain)) / (t * (m * t + tau) ** 2)), lam)

print("best upward deviation  q* =", q_star)
print("deviation gain has the sign of  -C(lam),  C(lam) = sum_k c_k lam^k with")
for k, c in zip(range(3, -1, -1), cubic.all_coeffs()):
    print(f"   c_{k} =", sp.factor(c))
print("C(0) < 0 and c_3, c_1 > 0.  In every case in the table below C has one positive root, lam_U';")
print("U survives this deviation iff lam >= lam_U'.\n")

lam_U = m * (t - tau) / (tau + m * t)
lam_bar = m * (t - tau) / tau
PiMD = (1 - lam) * t / 2 + tau * (lam + m) ** 2 / (2 * m)
PiU = (1 + m) * pU / 2
print("Pi_MD - Pi_U =", sp.factor(sp.simplify(PiMD - PiU)))
print()
print("  tau    m | lam_U  lam_U'  lam_bar | B still clamped at the root? | Pi_MD - Pi_U at lam_U'")
for ta in ["0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]:
    for mm in ["0.5", "1", "2"]:
        sub = {t: 1, tau: sp.Rational(ta), m: sp.Rational(mm)}
        roots = [sp.re(r) for r in sp.Poly(cubic.as_expr().subs(sub), lam).nroots()
                 if abs(sp.im(r)) < 1e-12 and sp.re(r) > 0]
        r = roots[0]
        s2 = {**sub, lam: r}
        clamp = float(((tau + pAs) / 2 + tau * lam * (1 - xs) / m - pU).subs(s2)) >= 0
        print(f"  {ta:>4} {mm:>4} | {float(lam_U.subs(sub)):.3f}  {float(r):.3f}   {float(lam_bar.subs(sub)):.3f}  | "
              f"{clamp} | {float((PiMD - PiU).subs(s2)):+.4f}")
