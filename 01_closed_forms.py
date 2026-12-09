"""Symbolic derivations (sympy) for the candidate settings.

A  Monopoly benchmark (linear demand, intertemporal price discrimination)
B  Hotelling duopoly, agent rebooks at the SAME hotel   (markdown regime, uniform regime)
C  Hotelling duopoly, agent re-shops ACROSS hotels      (markdown regime)
D  Policy game: one hotel shields its early bookings from later price cuts (non-refundable rate or a
   fenced late price), the other does not
E  Linear differentiated Bertrand (elastic demand) robustness

Run:  python3 01_closed_forms.py
"""
import sympy as sp

lam, m, t, tau = sp.symbols("lambda m t tau", positive=True)


def show(name, expr):
    print(f"  {name} = {sp.simplify(expr)}")


# ---------------------------------------------------------------- A. monopoly
print("A. Monopoly, linear demand: early Q1 = a1 - p, late Q2 = a2 - p, a1 > a2, cost 0")
a1, a2, p1, p2 = sp.symbols("a1 a2 p1 p2", positive=True)
# share lam of early travellers use the agent -> they end up paying p2 (< p1)
pi2 = p2 * (a2 - p2) + lam * p2 * (a1 - p2)
p2s = sp.solve(sp.diff(pi2, p2), p2)[0]
p1s = a1 / 2
PiA = (1 - lam) * p1s * (a1 - p1s) + pi2.subs(p2, p2s)
Pi0 = a1**2 / 4 + a2**2 / 4
show("p2*", p2s)
show("p2* - a2/2", p2s - a2 / 2)
show("Pi(lam) - Pi(0)", sp.factor(sp.simplify(PiA - Pi0)))
show("markdown survives (p2* < p1*) iff a2 < a1, check p1*-p2*", sp.factor(p1s - p2s))
CS_user = (a1 - p2s) ** 2 / 2 - (a1 - p1s) ** 2 / 2
CS_late = (a2 - p2s) ** 2 / 2 - (a2 - a2 / 2) ** 2 / 2
dW = sp.simplify(PiA - Pi0 + lam * CS_user + CS_late)
show("per-user CS gain", sp.factor(sp.simplify(CS_user)))
show("late CS change", sp.factor(sp.simplify(CS_late)))
show("total welfare change", sp.factor(dW))

# ------------------------------------------------- B. duopoly, same-hotel agent
print("\nB. Hotelling duopoly, same-hotel rebooking, both hotels refundable")
pA, pB, uA, uB, xu = sp.symbols("p_2A p_2B u_A u_B x_u", real=True)
p1A, p1B = sp.symbols("p_1A p_1B", positive=True)
# period 2, markdown regime: users pay the new (lower) price
pi2A = m * pA * (sp.Rational(1, 2) + (pB - pA) / (2 * tau)) + uA * pA
pi2B = m * pB * (sp.Rational(1, 2) + (pA - pB) / (2 * tau)) + uB * pB
sol = sp.solve([sp.diff(pi2A, pA), sp.diff(pi2B, pB)], [pA, pB], dict=True)[0]
show("p2A(uA,uB)", sol[pA])
# users anticipate p2 and split at x_u
eq = sp.Eq(xu, sp.Rational(1, 2) + (sol[pB] - sol[pA]).subs({uA: lam * xu, uB: lam * (1 - xu)}) / (2 * t))
show("user split x_u", sp.solve(eq, xu)[0])
p2MD = sp.simplify(sol[pA].subs({uA: lam / 2, uB: lam / 2}))
show("p2* (MD)", p2MD)
# period 1: only non-users respond to p1
pi1A = (1 - lam) * p1A * (sp.Rational(1, 2) + (p1B - p1A) / (2 * t))
p1MD = sp.solve(sp.diff(pi1A, p1A).subs(p1B, p1A), p1A)[0]
show("p1* (MD)", p1MD)
PiMD = (1 - lam) * t / 2 + (lam + m) * p2MD / 2
Pi0B = (t + m * tau) / 2
show("Pi_MD - Pi_0", sp.factor(sp.simplify(PiMD - Pi0B)))
show("dPi_MD/dlam", sp.simplify(sp.diff(PiMD, lam)))
show("lam_bar (p2* = p1*)", sp.solve(sp.Eq(p2MD, t), lam)[0])
print("  surplus accounting in MD (totals):")
show("   users", lam * (t - p2MD))
show("   late travellers", -m * (p2MD - tau))
show("   non-users", sp.Integer(0))
show("   two hotels", sp.factor(sp.simplify(2 * (PiMD - Pi0B))))
show("   sum (should be 0)", sp.simplify(lam * (t - p2MD) - m * (p2MD - tau) + 2 * (PiMD - Pi0B)))

# uniform regime: one price for early and late customers
p, q = sp.symbols("p q", positive=True)
piU = p * ((sp.Rational(1, 2) + (q - p) / (2 * t)) + m * (sp.Rational(1, 2) + (q - p) / (2 * tau)))
pU = sp.solve(sp.diff(piU, p).subs(q, p), p)[0]
show("p_U", sp.factor(pU))
PiU = (1 + m) * pU / 2
show("Pi_U - Pi_0", sp.factor(sp.simplify(PiU - Pi0B)))
show("lam_U (p_U = upper kink bound)", sp.factor(sp.solve(sp.Eq(pU, tau * (1 + lam / m)), lam)[0]))
show("t - p_U (gain of early travellers)", sp.factor(sp.simplify(t - pU)))
show("p_U - tau (loss of late travellers)", sp.factor(sp.simplify(pU - tau)))

# -------------------------------------------- C. duopoly, cross-hotel agent
print("\nC. Hotelling duopoly, agent re-shops across hotels (markdown regime)")
pi2A_C = pA * (m * (sp.Rational(1, 2) + (pB - pA) / (2 * tau)) + lam * (sp.Rational(1, 2) + (pB - pA) / (2 * t)))
p2C = sp.solve(sp.diff(pi2A_C, pA).subs(pB, pA), pA)[0]
show("p2* (C)", sp.factor(p2C))
PiC = (1 - lam) * t / 2 + (m + lam) * p2C / 2
show("Pi_C - Pi_0", sp.factor(sp.simplify(PiC - Pi0B)))
show("dPi_C/dlam at 0", sp.factor(sp.simplify(sp.diff(PiC, lam).subs(lam, 0))))
show("t - p2C (>0: markdown always survives)", sp.factor(sp.simplify(t - p2C)))

# ------------------------------- D. policy game: shield early bookings or not
print("\nD. Hotel A lets agents re-book (R); hotel B shields its early bookings (N) and keeps a share 1 - phi")
phi = sp.symbols("phi", nonnegative=True)
half, kap = sp.Rational(1, 2), tau / m
p2A_D = tau + sp.Rational(4, 3) * kap * lam * xu        # A on the price-cut branch, B on its ordinary best response
p2B_D = tau + sp.Rational(2, 3) * kap * lam * xu
xu_D = sp.solve(sp.Eq(xu, half + (p1B - p2A_D) / (2 * t)), xu)[0]      # users compare A's late price with B's early price
xn_D = half + (p1B - p1A) / (2 * t)
DA_D = half + (p2B_D - p2A_D) / (2 * tau)
PiA_D = ((1 - lam) * xn_D * p1A + lam * xu * p2A_D + m * p2A_D * DA_D).subs(xu, xu_D)
PiB_D = ((1 - phi) * ((1 - lam) * (1 - xn_D) * p1B + lam * (1 - xu) * p1B) + m * p2B_D * (1 - DA_D)).subs(xu, xu_D)
sol_D = sp.solve([sp.diff(PiA_D, p1A), sp.diff(PiB_D, p1B)], [p1A, p1B], dict=True)[0]
PiR_N, PiN_R = sp.simplify(PiA_D.subs(sol_D)), sp.simplify(PiB_D.subs(sol_D))
PiNN = ((1 - phi) * t + m * tau) / 2
show("users' share at the R hotel, lam -> 0, phi = 0", xu_D.subs(sol_D).subs({lam: 0, phi: 0}))
show("lam = 0:  Pi(N|R) - Pi(R,R)", sp.factor(sp.simplify((PiN_R - PiMD).subs(lam, 0))))
show("lam = 0:  Pi(R|N) - Pi(N,N)", sp.factor(sp.simplify((PiR_N - PiNN).subs(lam, 0))))
show("phi = 0:  d/dlam [Pi(N|R) - Pi(R,R)] at 0", sp.factor(sp.simplify(sp.diff((PiN_R - PiMD).subs(phi, 0), lam).subs(lam, 0))))
show("phi = 0:  d/dlam [Pi(R|N) - Pi(N,N)] at 0", sp.factor(sp.simplify(sp.diff((PiR_N - PiNN).subs(phi, 0), lam).subs(lam, 0))))
print("  second expression is positive iff tau/t >", sp.Rational(17, 12) - sp.sqrt(109) / 12, "=",
      sp.N(sp.Rational(17, 12) - sp.sqrt(109) / 12, 4))

# ---------------------------------- E. elastic demand (class linear Bertrand)
print("\nE. Linear differentiated Bertrand, Q_i = a - p_i - beta (p_i - p_j), cohorts a1 > a2")
beta = sp.symbols("beta", nonnegative=True)
P, Qp = sp.symbols("P Q_p", positive=True)


def nash(a):
    pi = P * (a - P - beta * (P - Qp))
    return sp.solve(sp.diff(pi, P).subs(Qp, P), P)[0]


pe1, pe2 = nash(a1), nash(a2)
show("no-agent prices", sp.Tuple(pe1, pe2))
# E1 locked users: quantity of users fixed at early Nash demand, they pay p2
qlock = a1 - pe1
piE1 = P * (a2 - P - beta * (P - Qp)) + lam * qlock * P
p2E1 = sp.solve(sp.diff(piE1, P).subs(Qp, P), P)[0]
PiE1 = (1 - lam) * pe1 * (a1 - pe1) + p2E1 * (a2 - p2E1) + lam * qlock * p2E1
s = sp.symbols("s", positive=True)
d1 = sp.simplify(sp.diff(PiE1, lam).subs(lam, 0).subs(a2, s * a1) / a1**2)
show("locked users: dPi/dlam at 0 (per a1^2)", sp.factor(d1))
# E2 fully elastic users: their demand responds to p2 with the early intercept
piE2 = P * (a2 - P - beta * (P - Qp)) + lam * P * (a1 - P - beta * (P - Qp))
p2E2 = sp.solve(sp.diff(piE2, P).subs(Qp, P), P)[0]
PiE2 = (1 - lam) * pe1 * (a1 - pe1) + p2E2 * (a2 - p2E2) + lam * p2E2 * (a1 - p2E2)
d2 = sp.simplify(sp.diff(PiE2, lam).subs(lam, 0).subs(a2, s * a1) / a1**2)
show("elastic users: dPi/dlam at 0 (per a1^2)", sp.factor(d2))
