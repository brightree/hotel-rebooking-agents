"""Overview figure: how agent adoption changes hotel profit and prices in the duopoly settings.

Left : profit per hotel vs adoption share (same-hotel rebooking agent vs wait-and-buy agent).
Right: prices paid by each traveller group under the same-hotel rebooking agent.
Parameters: t = 1, tau = 0.6, m = 1.  Curves use the closed forms verified in 01-03.

Run:  python3 07_figure_overview.py
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import Par, closed_forms, check_symmetric

T, TAU, M = 1.0, 0.6, 1.0
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

cf0 = closed_forms(Par(lam=0.0, m=M, tau=TAU))
lam_bar, pi0, pU, piU = cf0["lam_bar"], cf0["pi0"], cf0["p_U"], cf0["pi_U"]

# adoption level from which the uniform-price equilibrium survives deviations (numerical)
lo, hi = cf0["lam_U"], 1.0
for _ in range(14):
    mid = 0.5 * (lo + hi)
    ok = check_symmetric(pU, Par(lam=mid, m=M, tau=TAU))["gain"] < 2e-6
    lo, hi = (lo, mid) if ok else (mid, hi)
lam_U_num = hi
print(f"lam_bar={lam_bar:.3f}  uniform equilibrium exists from lam={lam_U_num:.3f}  p_U={pU:.3f}")

lam = np.linspace(0, 1, 401)
md = lam < lam_bar
p2_same = TAU * (1 + lam / M)
pi_same = (1 - lam) * T / 2 + TAU * (lam + M) ** 2 / (2 * M)
p2_wait = (M + lam) * T * TAU / (M * T + lam * TAU)
pi_wait = (1 - lam) * T / 2 + (M + lam) * p2_wait / 2

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 11, "mathtext.fontset": "stix", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.9))
for a in ax:
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_xlim(0, 1)
    a.set_xlabel(r"Share of early travellers using an agent, $\lambda$")
    a.axvspan(lam_bar, 1, color="#f4f4f4", lw=0)

# ---- left: profit
a = ax[0]
a.axhline(pi0, color=INK2, lw=1.2, ls=(0, (1, 2)), label="No agent")
a.plot(lam[md], pi_same[md], color=BLUE, lw=2, label="Agent rebooks at the same hotel")
a.plot(lam, pi_wait, color=ORANGE, lw=2, ls="--", label="Agent waits and buys at the cheaper hotel")
u = lam >= lam_U_num
a.plot(lam[u], np.full(u.sum(), piU), color=BLUE, lw=1.2, ls=":", label="Same hotel: uniform-price equilibrium")
a.set_ylabel("Profit per hotel")
a.set_ylim(0.70, 1.02)
a.text(0.33, 0.895, "same-hotel\nrebooking", color=INK, ha="right", va="bottom")
a.text(0.20, 0.776, "wait-and-buy", color=INK, ha="center", va="top")
a.text(0.985, pi0 + 0.005, "no agent", color=INK2, ha="right", va="bottom")
a.text(0.80, piU - 0.006, "uniform price", color=INK2, ha="center", va="top", fontsize=9.5)
a.text(lam_bar + 0.015, 1.005, "markdown equilibrium\nno longer exists", color=INK2, ha="left", va="top", fontsize=9.5)
a.set_title("(a) Hotel profit", loc="left", fontsize=11.5, color=INK)
a.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

# ---- right: prices under same-hotel rebooking
b = ax[1]
b.plot(lam[md], np.full(md.sum(), T), color=AQUA, lw=2, ls="-.", label="Early price (non-users pay)")
b.plot(lam[md], p2_same[md], color=BLUE, lw=2, label=r"Late price $p_2=\tau(1+\lambda/m)$ (agent users, late travellers)")
b.axhline(TAU, color=INK2, lw=1.2, ls=(0, (1, 2)), label="Late price without agents")
b.plot(lam[u], np.full(u.sum(), pU), color=BLUE, lw=1.2, ls=":", label="Uniform-price equilibrium")
b.set_ylabel("Price")
b.set_ylim(0.5, 1.08)
b.text(0.30, T + 0.012, r"early price $p_1=t$", color=INK, ha="center", va="bottom")
b.text(0.27, 0.80, r"late price $p_2$", color=INK, ha="right", va="bottom")
b.text(0.03, TAU - 0.012, r"no agent: $p_2=\tau$", color=INK2, ha="left", va="top")
b.text(0.84, pU + 0.012, r"$p_U$", color=INK, ha="center", va="bottom")
b.set_title("(b) Prices, same-hotel rebooking agent", loc="left", fontsize=11.5, color=INK)
b.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

fig.tight_layout()
fig.text(0.5, -0.03, rf"$t={T:g}$, $\tau={TAU:g}$, $m={M:g}$.  The uniform-price equilibrium coexists from $\lambda={lam_U_num:.2f}$.  Shaded: $\lambda \geq \bar\lambda={lam_bar:.2f}$.",
         ha="center", color=INK2, fontsize=9.5)
out = os.environ.get("FIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
os.makedirs(out, exist_ok=True)
path = os.path.abspath(os.path.join(out, "fig_overview.png"))
fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
print("saved", os.path.relpath(path))
