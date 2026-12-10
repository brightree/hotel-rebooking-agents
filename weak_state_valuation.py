"""Weak demand as LOWER late valuations (fewer travellers book) instead of lower tau.

theta = 1, same-hotel agent, early market as in the base model (p1 = t, users split 1/2).
Late travellers: mass m, valuation V, mismatch cost tau; a traveller may stay home.
Three regimes of the late market (no agents):
  local monopoly  V <= tau           p2 = V/2
  kink            tau < V < 3tau/2   p2 = V - tau/2
  competitive     V >= 3tau/2        p2 = tau            (the base model)
Closed forms with agents (u = lambda/2 users per hotel):
  local monopoly  p2 = V/2 + tau*lam/(4m),  dPi = -(lam/2)(t - V/2) + tau*lam^2/(16m) < 0
  kink            p2 = V - tau/2 if lam <= 2m(V-tau)/tau,  dPi = -(lam/2)(t - p2)  (= leakage)
  competitive     p2 = tau(1+lam/m),  dPi = (lam/2)[tau(2+lam/m) - t]   (Prop. 3(i); needs tau < t,
                  otherwise the late price does not fall and nobody rebooks)
The script checks the closed forms against a grid search for symmetric equilibria.
"""
import numpy as np

t, m = 1.0, 1.0
G = np.linspace(0, 3, 30001)


def demand(pA, pB, V, tau):
    rA, rB = (V - pA) / tau, (V - pB) / tau
    d = np.where(rA + rB >= 1, np.minimum(rA, 0.5 + (pB - pA) / (2 * tau)), rA)
    return m * np.clip(d, 0, 1)


def best_response(q, V, tau, u):
    return G[np.argmax(G * demand(G, q, V, tau) + u * np.minimum(t, G))]


def symmetric_equilibria(V, tau, u):
    cands = np.linspace(0.01, 1.5, 2981)
    return cands[[abs(best_response(q, V, tau, u) - q) <= 1e-3 for q in cands]]


def profit(p, V, tau, lam):
    return (1 - lam) * t / 2 + lam / 2 * min(t, p) + p * float(demand(p, p, V, tau))


def closed_form(V, tau, lam):
    if V <= tau:
        p0, p2 = V / 2, V / 2 + tau * lam / (4 * m)
        return "local monopoly", p0, p2, -(lam / 2) * (t - V / 2) + tau * lam**2 / (16 * m)
    if V < 1.5 * tau:
        p0 = V - tau / 2
        return "kink", p0, p0, -(lam / 2) * (t - p0)
    if tau >= t:  # late price does not fall below p1 = t: nobody rebooks
        return "competitive", tau, tau, 0.0
    p0, p2 = tau, tau * (1 + lam / m)
    return "competitive", p0, p2, (lam / 2) * (tau * (2 + lam / m) - t)


if __name__ == "__main__":
    lam = 0.1
    for tau in (1.0, 0.6):
        print(f"\ntau={tau}, t={t}, m={m}, lambda={lam}")
        print("   V  regime          p2(0)   p2(agent)  dPi closed  dPi solver  leakage")
        for V in (0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0):
            reg, p0, p2, d_cf = closed_form(V, tau, lam)
            if reg == "competitive" and V < p2 + tau / 2:
                continue  # agents would uncover the market; outside this regime
            e0, e1 = symmetric_equilibria(V, tau, 0.0), symmetric_equilibria(V, tau, lam / 2)
            pi0 = (t / 2) + e0.max() * float(demand(e0.max(), e0.max(), V, tau))
            d_num = profit(e1.max(), V, tau, lam) - pi0
            leak = lam / 2 * (t - min(t, p2))
            print(f"  {V:3.1f}  {reg:14s} {p0:6.3f}   {p2:6.3f}    {d_cf:+.5f}    {d_num:+.5f}   {leak:.5f}")
