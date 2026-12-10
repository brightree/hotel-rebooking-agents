"""Figures for the paper (vector PDF, sized for a 6.5-inch text width).

fig_reaction.pdf : period-2 reaction functions in the weak-demand state, with and without agents.
fig_incidence.pdf: (a) equilibrium prices and (b) expected gain or loss per traveller, by group.
fig_profit.pdf   : (a) where hotels gain from the agent; (b) profit change by agent design.

All curves are the closed forms verified by the check scripts.  Output goes to ./figures (override with FIG_DIR).
Run:  python3 make_figures.py
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import Par, closed_forms

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OUT = os.environ.get("FIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 10, "mathtext.fontset": "stix", "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42})


def style(a):
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", os.path.relpath(path))


def fig_reaction(t=1.0, tau=0.6, m=1.0, lam=0.3):
    """Hotel A's best response as a function of B's late price, and B's as a function of A's."""
    shift = tau * (lam / 2) / m                      # tau u / m with u = lam / 2 users on board
    p_star = tau * (1 + lam / m)
    q = np.linspace(0.35, 1.75, 600)                 # rival's late price
    plain = (tau + q) / 2
    kinked = np.median(np.stack([plain, np.full_like(q, t), plain + shift]), axis=0)
    fig, a = plt.subplots(figsize=(4.6, 3.9))
    style(a)
    a.plot(plain, q, color=INK2, lw=1.1, ls=(0, (4, 2)))                  # A, no agents
    a.plot(q, plain, color=INK2, lw=1.1, ls=(0, (4, 2)), label="No agents")
    a.plot(kinked, q, color=BLUE, lw=2.0, label="Hotel A, with agents")
    a.plot(q, kinked, color=ORANGE, lw=2.0, label="Hotel B, with agents")
    a.plot([tau], [tau], "o", ms=6, mfc="white", mec=INK, mew=1.3, zorder=5)
    a.plot([p_star], [p_star], "o", ms=6, color=INK, zorder=5)
    lead = dict(arrowstyle="-", color=INK2, lw=0.7, shrinkB=4)
    a.annotate(r"no agents: $p_2=\tau$", (tau, tau), (1.06, 0.47), fontsize=9, ha="left", va="center", arrowprops=lead)
    a.annotate(r"with agents: $p_2^{*}=\tau(1+\lambda/m)$", (p_star, p_star), (1.06, 0.63), fontsize=9, ha="left",
               va="center", arrowprops=lead)
    a.annotate("price-cut\nbranch", (0.865, 0.95), (0.40, 1.17), color=BLUE, fontsize=8.5, ha="left", va="center",
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkB=3))
    a.text(1.035, 1.31, "flat section\n" + r"($p_{2A}=p_1$)", color=BLUE, fontsize=8.5, ha="left", va="center")
    a.text(1.19, 1.62, "ordinary\nbranch", color=BLUE, fontsize=8.5, ha="left", va="center")
    a.axvline(t, color=AXIS, lw=0.8, ls=":")
    a.axhline(t, color=AXIS, lw=0.8, ls=":")
    a.text(t, 0.37, r"$p_1$", color=INK2, fontsize=9, ha="center", va="bottom", backgroundcolor="white")
    a.text(0.37, t, r"$p_1$", color=INK2, fontsize=9, ha="left", va="center", backgroundcolor="white")
    a.set_xlim(0.35, 1.75)
    a.set_ylim(0.35, 1.75)
    a.set_aspect("equal")
    a.set_xlabel(r"Late price of hotel A, $p_{2A}$")
    a.set_ylabel(r"Late price of hotel B, $p_{2B}$")
    a.legend(loc="upper left", handlelength=2.2)
    save(fig, "fig_reaction.pdf")


def fig_incidence(t=1.0, tau=0.6, m=1.0, th=0.5):
    lam = np.linspace(0.0, 0.6, 241)
    p1 = np.array([closed_forms(Par(lam=x, m=m, t=t, tau=tau, theta=th))["p1_MD"] for x in lam])
    p2 = tau * (1 + lam / m)
    dpi = th * lam / 2 * (tau * (2 + lam / m) - t) + (1 - lam * th) * (p1 - t) / 2
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.95))
    a = ax[0]
    style(a)
    a.plot(lam, p1, color=BLUE, lw=2.0, label=r"Early price $p_1^{*}$")
    a.plot(lam, p2, color=ORANGE, lw=2.0, ls="--", label=r"Late price, weak demand $p_2^{*}$")
    a.axhline(t, color=INK2, lw=1.0, ls=":")
    a.axhline(tau, color=INK2, lw=1.0, ls=":", label="No agents")
    a.text(0.45, t - 0.012, r"$t$", color=INK2, fontsize=9, ha="center", va="top")
    a.text(0.45, tau + 0.012, r"$\tau$", color=INK2, fontsize=9, ha="center", va="bottom")
    a.set_xlim(0, 0.6)
    a.set_ylim(0.5, 1.42)
    a.set_xlabel(r"Share of early travellers using an agent, $\lambda$")
    a.set_ylabel("Price")
    a.set_title("(a) Equilibrium prices", loc="left", fontsize=10)
    a.legend(loc="upper left")
    b = ax[1]
    style(b)
    b.axhline(0, color=AXIS, lw=0.9)
    b.plot(lam, th * (t - p2) - (1 - th) * (p1 - t), color=BLUE, lw=2.0, label="Agent users")
    b.plot(lam, -(p1 - t), color=AQUA, lw=2.0, ls="-.", label="Non-users")
    b.plot(lam, -th * tau * lam / m, color=ORANGE, lw=2.0, ls="--", label="Late travellers")
    b.plot(lam, dpi, color=INK, lw=1.4, ls=":", label="Hotel (profit)")
    b.set_xlim(0, 0.6)
    b.set_xlabel(r"Share of early travellers using an agent, $\lambda$")
    b.set_ylabel("Expected change")
    b.set_ylim(-0.2, 0.3)
    b.set_title("(b) Expected gain or loss, by group", loc="left", fontsize=10)
    b.legend(loc="upper right", ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_incidence.pdf")


def p1_star(th, tau, lam, m, t):
    """Early price (8)."""
    return t * (1 + lam * th * (1 - th) * (3 * t - 2 * tau)
                / (3 * t * (1 - lam) + 3 * t * lam * (1 - th) ** 2 + 2 * th * tau * lam * (1 - lam) / m))


def dpi_star(th, tau, lam, m, t):
    """Profit change (10)."""
    p2 = tau * (1 + lam / m)
    return th * tau * lam / 2 - th * lam * (t - p2) / 2 + (1 - lam * th) * (p1_star(th, tau, lam, m, t) - t) / 2


def dpi_root(th, lam, m, t):
    """tau/t at which (10) changes sign, by bisection below lam_bar (Assumption 1)."""
    lo, hi = 1e-6, m / (m + lam) - 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if dpi_star(th, mid * t, lam, m, t) > 0 else (mid, hi)
    return (lo + hi) / 2


def fig_profit(t=1.0, tau=0.6, m=1.0):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.95))
    a = ax[0]
    style(a)
    th = np.linspace(0.0, 1.0, 201)
    cut = 3 * th / (4 + 2 * th)
    a.fill_between(th, cut, 1.0, color=BLUE, alpha=0.10, lw=0)
    a.fill_between(th, 0.0, cut, color=ORANGE, alpha=0.10, lw=0)
    a.plot(th, cut, color=INK, lw=1.6, label=r"$\lambda\to0$")
    a.text(0.62, 0.75, "hotels gain", color=INK, fontsize=9.5, ha="center")
    a.text(0.72, 0.13, "hotels lose", color=INK, fontsize=9.5, ha="center")
    a.annotate(r"$\tau/t = 3\theta/(4+2\theta)$", (0.55, 3 * 0.55 / 5.1), (0.17, 0.42), fontsize=9,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    # exact boundary Delta Pi = 0 from (10) at higher adoption, where Assumption 3 can hold (q_hat >= p1* + t)
    for lam_k, ls in [(0.1, "--"), (0.3, ":")]:
        th_k = np.linspace(0.02, 1.0, 197)
        r_k = np.array([dpi_root(x, lam_k, m, t) for x in th_k])
        p1_k = np.array([p1_star(x, r * t, lam_k, m, t) for x, r in zip(th_k, r_k)])
        ok = (m + lam_k) ** 2 * r_k * t / (m * lam_k) >= p1_k + t
        a.plot(th_k[ok], r_k[ok], color=INK, lw=1.1, ls=ls, label=rf"$\lambda={lam_k:g}$")
    a.legend(loc="upper left", fontsize=8, handlelength=2.2)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_xlabel(r"Probability of weak late demand, $\theta$")
    a.set_ylabel(r"Late relative to early differentiation, $\tau/t$")
    a.set_title("(a) Sign of the profit effect", loc="left", fontsize=10)
    b = ax[1]
    style(b)
    lam_bar = m * (t - tau) / tau
    lam = np.linspace(0.0, 0.4, 161)    # up to lambda_U = 0.40, where a second equilibrium appears (uniform_threshold.py)
    assert lam[-1] < lam_bar
    same1 = lam / 2 * (tau * (2 + lam / m) - t)
    p1h = np.array([closed_forms(Par(lam=x, m=m, t=t, tau=tau, theta=0.5))["p1_MD"] for x in lam])
    same5 = 0.5 * same1 + (1 - 0.5 * lam) * (p1h - t) / 2
    cross = -lam * m * (t - tau) ** 2 / (2 * (m * t + lam * tau))
    b.axhline(0, color=AXIS, lw=0.9)
    b.plot(lam, same1, color=BLUE, lw=2.0, label=r"Same hotel, $\theta=1$")
    b.plot(lam, same5, color=AQUA, lw=2.0, ls="-.", label=r"Same hotel, $\theta=0.5$")
    b.plot(lam, cross, color=ORANGE, lw=2.0, ls="--", label=r"Across hotels, $\theta=1$")
    b.set_xlim(0, 0.4)
    b.set_xlabel(r"Share of early travellers using an agent, $\lambda$")
    b.set_ylabel(r"Profit change per hotel, $\Delta\Pi$")
    b.set_title("(b) Profit effect by agent design", loc="left", fontsize=10)
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_profit.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_reaction()
    fig_incidence()
    fig_profit()
