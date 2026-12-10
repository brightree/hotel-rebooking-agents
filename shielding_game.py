"""Setting D: stage-0 choice of refund policy (R = free cancellation, N = non-refundable),
same-hotel rebooking agent.  A non-refundable booking loses a share phi of revenue
(travellers must be compensated for the lost flexibility).

For each (lam, phi) we compute the four subgame profits and the Nash equilibria of the 2x2 game.

Run:  python3 shielding_game.py [tau] [m]
"""
import sys
import numpy as np
from model import Par, solve, best_response1, closed_forms

TOL = 2e-5


def subgame_RN(lam, m, tau, phi, p0=(1.0, 1.0), iters=40):
    """Period-1 equilibrium when A is refundable and B is non-refundable (best-response iteration)."""
    par = Par(lam=lam, m=m, tau=tau, RA=True, RB=False, phi=phi)
    pA, pB = p0
    for k in range(iters):
        nA, _, _ = best_response1(pB, par, "A", n=601)
        nB, _, _ = best_response1(nA, par, "B", n=601)
        moved = max(abs(nA - pA), abs(nB - pB))
        pA, pB = nA, nB
        if moved < 2e-5:
            break
    s = solve(np.array([pA]), pB, par)
    piA, piB = float(s["piA"][0]), float(s["piB"][0])
    _, vA, badA = best_response1(pB, par, "A", n=1201)
    _, vB, badB = best_response1(pA, par, "B", n=1201)
    return dict(pA=pA, pB=pB, piA=piA, piB=piB, ok=max(vA - piA, vB - piB) < TOL, moved=moved, skip=badA + badB,
                p2A=float(s["p2A"][0]), p2B=float(s["p2B"][0]), xu=float(s["xu"][0]), xn=float(s["xn"][0]))


def profits(lam, m, tau, phi):
    par = Par(lam=lam, m=m, tau=tau)
    cf = closed_forms(par)
    rr_md = cf["pi_MD"] if lam < cf["lam_bar"] else np.nan
    rr_u = cf["pi_U"]
    nn = ((1 - phi) * 1.0 + m * tau) / 2
    rn = subgame_RN(lam, m, tau, phi)
    return dict(rr_md=rr_md, rr_u=rr_u, nn=nn, rn=rn, cf=cf)


def equilibria(rr, nn, a_rn, b_rn):
    """Pure Nash equilibria of the symmetric 2x2 game. a_rn: R against N; b_rn: N against R."""
    out = []
    if rr >= b_rn - 1e-9:
        out.append("RR")
    if nn >= a_rn - 1e-9:
        out.append("NN")
    if a_rn >= nn - 1e-9 and b_rn >= rr - 1e-9:
        out.append("RN")
    return "/".join(out) if out else "none"


if __name__ == "__main__":
    tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    m = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    print(f"t=1 tau={tau} m={m}   (RR uses the markdown equilibrium when it exists, else uniform)")
    print("  lam   phi |  Pi_RR   Pi_NN  Pi_R|N  Pi_N|R | RN prices (pA, P_B, p2A, p2B) xu   ok  skipped | equilibria")
    for lam in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        for phi in [0.0, 0.05, 0.10, 0.15, 0.25]:
            r = profits(lam, m, tau, phi)
            rr = r["rr_md"] if not np.isnan(r["rr_md"]) else r["rr_u"]
            rn = r["rn"]
            print(f"  {lam:.2f}  {phi:.2f} | {rr:.4f}  {r['nn']:.4f}  {rn['piA']:.4f}  {rn['piB']:.4f} | "
                  f"{rn['pA']:.3f} {rn['pB']:.3f} {rn['p2A']:.3f} {rn['p2B']:.3f} {rn['xu']:.3f} "
                  f"{'ok ' if rn['ok'] else 'NO '} {rn['skip']:4d} | {equilibria(rr, r['nn'], rn['piA'], rn['piB'])}",
                  flush=True)
