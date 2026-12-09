"""Setting B (same-hotel rebooking, both refundable): do the closed-form candidates survive
every unilateral period-1 deviation?  Also searches for ANY symmetric pure equilibrium.

Run:  python3 02_same_hotel_check.py
"""
import sys
import numpy as np
from model import Par, solve, check_symmetric, closed_forms

TOL = 1e-6


def scan(tau, m, lams, verbose=True):
    rows = []
    for lam in lams:
        par = Par(lam=lam, m=m, t=1.0, tau=tau)
        cf = closed_forms(par)
        r = dict(lam=lam, pi0=cf["pi0"])
        # markdown candidate: p1 = t
        if lam < cf["lam_bar"]:
            s = solve(np.array([1.0]), 1.0, par)
            c = check_symmetric(1.0, par)
            r.update(MD_ok=c["gain"] < TOL, MD_gain=c["gain"], MD_br=c["br"], MD_pi=c["pi"], MD_skip=c["unresolved"],
                     MD_p2=float(s["p2A"][0]), MD_pi_cf=cf["pi_MD"], MD_p2_cf=cf["p2_MD"])
        # uniform candidate: p1 = p2 = p_U
        if lam >= cf["lam_U"]:
            s = solve(np.array([cf["p_U"]]), cf["p_U"], par)
            c = check_symmetric(cf["p_U"], par)
            r.update(U_ok=c["gain"] < TOL, U_gain=c["gain"], U_br=c["br"], U_pi=c["pi"], U_skip=c["unresolved"],
                     U_p2=float(s["p2A"][0]), U_pi_cf=cf["pi_U"], p_U=cf["p_U"])
        rows.append(r)
        if verbose:
            md = (f"MD p2={r['MD_p2']:.4f}(cf {r['MD_p2_cf']:.4f}) pi={r['MD_pi']:.4f} "
                  f"gain={r['MD_gain']:+.5f} br={r['MD_br']:.3f} {'OK ' if r['MD_ok'] else 'FAIL'} "
                  f"skipped={r['MD_skip']}") if "MD_ok" in r else "MD n/a" + " " * 52
            u = (f"U p={r['p_U']:.4f} p2={r['U_p2']:.4f} pi={r['U_pi']:.4f} gain={r['U_gain']:+.5f} "
                 f"br={r['U_br']:.3f} {'OK ' if r['U_ok'] else 'FAIL'} skipped={r['U_skip']}") if "U_ok" in r else "U n/a"
            print(f"lam={lam:.3f} pi0={cf['pi0']:.4f} | {md} | {u}")
    return rows


if __name__ == "__main__":
    tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    m = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    par = Par(m=m, tau=tau)
    cf = closed_forms(par)
    print(f"t=1 tau={tau} m={m}: lam_U={cf['lam_U']:.4f} lam_bar={cf['lam_bar']:.4f} p_U={cf['p_U']:.4f}")
    scan(tau, m, np.round(np.linspace(0.0, 1.0, 21), 3))
