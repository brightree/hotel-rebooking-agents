"""Numerical solver: two-period Hotelling duopoly with AI rebooking agents.

Hotels A (at 0) and B (at 1), zero marginal cost, no capacity limit.
Period 1: early travellers (mass 1, transport cost t) book. A share `lam` uses an agent.
Period 2: late travellers (mass m) arrive; hotels post new prices.  With probability theta late
          demand is weak (late transport cost tau < t, so prices fall); with probability 1 - theta
          it is strong (late transport cost tau_H).  theta = 1 is the model without uncertainty.

Agent types
  'same'  : the agent re-books at the SAME hotel when its price falls -> user pays min(p1, p2).
  'cross' : the agent re-shops ACROSS both hotels in period 2 (keeps the old booking as an option).

Refund policy of hotel j
  R (refundable=True) : free cancellation, so the agent can re-book.
  N (refundable=False): non-refundable; early customers pay p1 for sure.  The hotel collects only
                        (1 - phi) of the price travellers perceive (flexibility discount).

Everything is vectorised over a grid of hotel A's period-1 price (the deviation grid).
Nothing here assumes which regime (markdown / uniform) arises; regimes come out of the solver.
"""
from dataclasses import dataclass, replace
import numpy as np


@dataclass
class Par:
    lam: float = 0.2      # share of early travellers using the agent
    m: float = 1.0        # mass of late travellers
    t: float = 1.0        # transport cost (differentiation) of early travellers
    tau: float = 0.6      # transport cost of late travellers
    RA: bool = True       # hotel A offers free cancellation
    RB: bool = True
    phi: float = 0.0      # revenue share lost on a non-refundable booking
    agent: str = "same"   # 'same' or 'cross'
    theta: float = 1.0    # probability that late demand is weak
    tau_H: float = 0.0    # late transport cost when demand is strong (used only if theta < 1)
    feeA: float = 0.0     # cancellation fee of a rebookable hotel: a user who rebooks pays p2 + fee
    feeB: float = 0.0     # (same-hotel agent only)


# ----------------------------------------------------------------- period 2
def _late_share(p, p_o, tau):
    return np.clip(0.5 + (p_o - p) / (2.0 * tau), 0.0, 1.0)


def _fees(par):
    """Fee a user pays to rebook at A and at B; a shielded hotel is one with an infinite fee."""
    return (par.feeA if par.RA else np.inf), (par.feeB if par.RB else np.inf)


def _profit2_same(p, p_o, p1, u, par, fee):
    pay = np.minimum(p1, p + fee)
    return par.m * p * _late_share(p, p_o, par.tau) + u * pay


def _br2_same(p_o, p1, u, par, fee):
    """Global best response in period 2 (exact: the optimum is always one of these candidates)."""
    base = 0.5 * (par.tau + p_o)
    cands = [base, p_o - par.tau, p_o + par.tau]
    if np.isfinite(fee):
        cands += [base + par.tau * u / par.m, p1 - fee + 0.0 * base]
    c = np.maximum(np.stack(np.broadcast_arrays(*cands)), 0.0)
    v = _profit2_same(c, p_o, p1, u, par, fee)
    return np.take_along_axis(c, v.argmax(0)[None], 0)[0]


def _profit2_cross(p, p_o, p1, p1_o, xb, par, refundable, refundable_o, side):
    """Period-2 profit of one hotel when agents re-shop across hotels.
    xb = share of users holding a booking at THIS hotel. side is unused (symmetry by construction)."""
    lam, t = par.lam, par.t
    c_own = np.minimum(p1, p) if refundable else p1 + 0.0 * p
    c_oth = np.minimum(p1_o, p_o) if refundable_o else p1_o + 0.0 * p_o
    late = par.m * p * _late_share(p, p_o, par.tau)
    if not refundable:
        keep = lam * xb * c_own          # own holders are locked in (cannot cancel)
    else:
        cut1 = 0.5 + (p_o - c_own) / (2.0 * t)      # own holders who stay
        keep = lam * c_own * np.clip(np.minimum(xb, cut1), 0.0, 1.0)
    if not refundable_o:
        steal = 0.0                       # rival's holders cannot cancel
    else:
        cut2 = 0.5 + (c_oth - p) / (2.0 * t)        # rival's holders who switch to us
        steal = lam * p * np.maximum(np.minimum(cut2, 1.0) - xb, 0.0)
    return late + keep + steal


def _argmax_grid(fn, lo, hi, K=121, zooms=5):
    lo = np.array(lo, float)
    hi = np.array(hi, float)
    lo0 = lo.copy()
    w = np.linspace(0.0, 1.0, K)[:, None]
    for _ in range(zooms):
        g = lo[None] + (hi - lo)[None] * w
        v = fn(g)
        best = np.take_along_axis(g, v.argmax(0)[None], 0)[0]
        step = (hi - lo) / (K - 1)
        lo, hi = np.maximum(best - 1.5 * step, lo0), best + 1.5 * step
    return best


def period2(p1A, p1B, xA, par, n_iter=60):
    """Period-2 price equilibrium given period-1 prices and the users' split xA (share at A)."""
    p1A, p1B, xA = np.broadcast_arrays(np.asarray(p1A, float), np.asarray(p1B, float), np.asarray(xA, float))
    uA, uB = par.lam * xA, par.lam * (1.0 - xA)
    pA = np.full(p1A.shape, par.tau)
    pB = np.full(p1A.shape, par.tau)
    top = 3.0 * max(par.t, par.tau) + np.maximum(p1A, p1B)
    fA, fB = _fees(par)
    for _ in range(n_iter):
        if par.agent == "same":
            pA_new = _br2_same(pB, p1A, uA, par, fA)
            pB_new = _br2_same(pA_new, p1B, uB, par, fB)
        else:
            gA = lambda g: _profit2_cross(g, pB[None], p1A[None], p1B[None], xA[None], par, par.RA, par.RB, 0)
            pA_new = _argmax_grid(gA, np.zeros_like(pA), top)
            gB = lambda g: _profit2_cross(g, pA_new[None], p1B[None], p1A[None], 1.0 - xA[None], par, par.RB, par.RA, 1)
            pB_new = _argmax_grid(gB, np.zeros_like(pB), top)
        err = np.maximum(np.abs(pA_new - pA), np.abs(pB_new - pB))
        pA, pB = pA_new, pB_new
        if err.max() < 1e-11:
            break
    return pA, pB, err


def _eff(p1, p2, fee):
    return np.minimum(p1, p2 + fee)


def _states(par):
    """Demand states of period 2 as (probability, parameters of that state)."""
    if par.theta >= 1.0:
        return [(1.0, par)]
    return [(par.theta, par), (1.0 - par.theta, replace(par, tau=par.tau_H))]


def _period2_states(p1A, p1B, x, par):
    """Period-2 equilibrium in every demand state, and the expected price a user pays at each hotel."""
    states, cA, cB, err = [], 0.0, 0.0, 0.0
    fA, fB = _fees(par)
    for prob, ps in _states(par):
        pA, pB, e = period2(p1A, p1B, x, ps)
        cA, cB = cA + prob * _eff(p1A, pA, fA), cB + prob * _eff(p1B, pB, fB)
        err = np.maximum(err, e)
        states.append((prob, ps.tau, pA, pB))
    return states, cA, cB, err


def solve(p1A, p1B, par, n_bis=46):
    """Full continuation equilibrium after period-1 prices. Returns a dict of arrays.
    p2A, p2B, dA refer to the weak-demand state; p2A_H, p2B_H to the strong one (the same if theta = 1)."""
    assert par.agent == "same" or par.theta >= 1.0, "demand uncertainty is implemented for the same-hotel agent"
    assert par.agent == "same" or (par.feeA == 0.0 and par.feeB == 0.0), "fees are implemented for the same-hotel agent"
    p1A, p1B = np.broadcast_arrays(np.asarray(p1A, float), np.asarray(p1B, float))
    lo, hi = np.zeros(p1A.shape), np.ones(p1A.shape)
    for _ in range(n_bis):                       # users' split is a fixed point (rational expectations)
        x = 0.5 * (lo + hi)
        _, cA, cB, _ = _period2_states(p1A, p1B, x, par)
        up = np.clip(0.5 + (cB - cA) / (2.0 * par.t), 0.0, 1.0) > x
        lo, hi = np.where(up, x, lo), np.where(up, hi, x)
    x = 0.5 * (lo + hi)
    states, cA, cB, err = _period2_states(p1A, p1B, x, par)
    _, _, pA, pB = states[0]
    resid = np.abs(np.clip(0.5 + (cB - cA) / (2.0 * par.t), 0.0, 1.0) - x)
    xn = np.clip(0.5 + (p1B - p1A) / (2.0 * par.t), 0.0, 1.0)      # non-users look at posted p1 only
    kA = 1.0 if par.RA else 1.0 - par.phi
    kB = 1.0 if par.RB else 1.0 - par.phi
    dA = _late_share(pA, pB, par.tau)
    lam, m, t = par.lam, par.m, par.t
    if par.agent == "same":
        usersA, usersB = lam * x * cA * kA, lam * (1 - x) * cB * kB
        share_uA = x
        pay_u = x * cA + (1 - x) * cB                              # average price paid by users
    else:
        # users finally buy where total cost is lowest; holders keep the option on their old price
        cutA = np.clip(0.5 + (pB - cA) / (2.0 * t), 0.0, 1.0) if par.RA else x
        cutB = np.clip(0.5 + (cB - pA) / (2.0 * t), 0.0, 1.0) if par.RB else x
        stayA = np.minimum(x, cutA)                                # A-holders staying at A
        toA = np.maximum(cutB - x, 0.0)                            # B-holders switching to A
        stayB = np.minimum(1 - x, 1 - cutB)
        toB = np.maximum(x - cutA, 0.0)
        usersA = lam * (stayA * cA * kA + toA * pA)
        usersB = lam * (stayB * cB * kB + toB * pB)
        share_uA = stayA + toA
        pay_u = stayA * cA + toA * pA + stayB * cB + toB * pB
    lateA = sum(prob * m * qA * _late_share(qA, qB, tau_s) for prob, tau_s, qA, qB in states)
    lateB = sum(prob * m * qB * _late_share(qB, qA, tau_s) for prob, tau_s, qA, qB in states)
    piA = (1 - lam) * xn * p1A * kA + usersA + lateA
    piB = (1 - lam) * (1 - xn) * p1B * kB + usersB + lateB
    return dict(piA=piA, piB=piB, p2A=pA, p2B=pB, p2A_H=states[-1][2], p2B_H=states[-1][3],
                xu=x, xn=xn, cA=cA, cB=cB, dA=dA,
                share_uA=share_uA, pay_u=pay_u, err=np.maximum(err, resid))


# ----------------------------------------------------------------- period 1
ERR_TOL = 1e-6      # solve()["err"] above this: no pure-strategy continuation was found at that price


def best_response1(p_other, par, who="A", hi=None, n=801, zooms=3):
    """Best period-1 price against p_other, among prices whose continuation is a pure-strategy
    equilibrium.  Returns (price, profit, n_bad); n_bad counts the points of the first grid that had
    no such continuation and were left out of the comparison."""
    hi = hi if hi is not None else 2.5 * par.t
    lo_, hi_ = 0.0, hi
    for z in range(zooms):
        g = np.linspace(lo_, hi_, n if z == 0 else 201)
        s = solve(g, p_other, par) if who == "A" else solve(p_other, g, par)
        v = np.where(s["err"] > ERR_TOL, -np.inf, s["piA" if who == "A" else "piB"])
        if z == 0:
            n_bad = int(np.isinf(v).sum())
        i = int(v.argmax())
        step = g[1] - g[0]
        lo_, hi_ = max(g[i] - 2 * step, 0.0), g[i] + 2 * step
    return g[i], v[i], n_bad


def check_symmetric(p_star, par, hi=None, n=1201):
    """Gain from the best unilateral period-1 deviation against a symmetric candidate p_star.
    'unresolved' = number of deviation prices left out (no pure-strategy continuation)."""
    base = float(solve(np.array([p_star]), p_star, par)["piA"][0])
    br, val, n_bad = best_response1(p_star, par, "A", hi=hi, n=n)
    return dict(pi=base, br=br, gain=val - base, unresolved=n_bad)


def lam_U_prime(par):
    """Adoption share from which the uniform-price equilibrium survives the upward deviation:
    positive root of the cubic derived in 09_uniform_threshold.py (needs tau < t)."""
    m, t, tau = par.m, par.t, par.tau
    c1 = 4 * m**3 * t * (t - tau) ** 2 * (m * t + tau)
    roots = np.roots([tau**2 * (m * t + m * tau + 2 * tau) ** 2,
                      -m * tau**2 * (-4 * m**2 * t * tau + m * t**2 - 6 * m * t * tau - 3 * m * tau**2 - 4 * tau**2),
                      c1, -c1])
    return min(r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0)


def closed_forms(par):
    """Closed forms.  pi0, p1_MD, pi_MD hold for any theta; the U and C entries are for theta = 1."""
    lam, m, t, tau, th = par.lam, par.m, par.t, par.tau, par.theta
    late_H = (1 - th) * m * par.tau_H / 2                 # expected late profit in the strong state
    out = dict(pi0=(t + th * m * tau) / 2 + late_H, lam_bar=m * (t - tau) / tau,
               lam_U=m * (t - tau) / (tau + m * t))
    out["p2_MD"] = tau * (1 + lam / m)
    bump = lam * th * (1 - th) * (3 * t - 2 * tau)        # zero without uncertainty: p1 = t
    out["p1_MD"] = t if bump == 0 else t * (1 + bump / (3 * t * (1 - lam) + 3 * t * lam * (1 - th) ** 2
                                                         + 2 * th * tau * lam * (1 - lam) / m))
    out["pi_MD"] = (1 - lam * th) * out["p1_MD"] / 2 + th * (lam + m) * out["p2_MD"] / 2 + late_H
    out["q_hat"] = (m + lam) ** 2 * tau / (m * lam) if lam > 0 else np.inf   # no pure continuation above it
    # q_hat >= 2t (a valuation v in [2t, q_hat] exists, theta = 1) iff lam <= lam_q
    out["lam_q"] = np.inf if 2 * tau >= t else m * ((t - tau) - np.sqrt(t * (t - 2 * tau))) / tau
    out["p_U"] = (1 + m) * t * tau / (tau + m * t)
    out["pi_U"] = (1 + m) * out["p_U"] / 2
    out["p2_C"] = (m + lam) * t * tau / (m * t + lam * tau)
    out["pi_C"] = (1 - lam) * t / 2 + (m + lam) * out["p2_C"] / 2
    return out
