# When the Guest Never Stops Watching: replication code

Code for the paper *When the Guest Never Stops Watching: Involuntary Price Protection in Agentic
Hotel Booking* (December 2026).

The scripts derive the closed forms in the paper (with `sympy`), check them against a numerical
solver of the full game, compute every number quoted in the text, and draw Figures 2–4.

## Requirements and use

Python 3.10 or later.

```bash
pip install -r requirements.txt
python3 closed_forms.py          # any script runs on its own
```

To run everything and save the output (about 18 minutes on a laptop; `equilibrium_map.py`, the
`check_*.py` scripts except `check_same_hotel.py`, `shielding_game.py` and `rebooking_fee.py` take
1–5 minutes each, the rest seconds):

```bash
for f in *.py; do [ "$f" = model.py ] || python3 "$f" > "output/${f%.py}.txt"; done
```

Each script prints its results to the terminal. The output of every script, as run for the paper,
is saved in [`output/`](output/), so the results can be checked without running anything.
Figures are written to [`figures/`](figures/) (override with the environment variable `FIG_DIR`).

## Where each result comes from

| Script | What it does | Paper |
|---|---|---|
| `model.py` | Numerical solver: period-2 best responses (Lemma 1, including corner prices), the users' split, period-1 best responses, deviation checks. Used by most scripts. | Appendix B |
| `closed_forms.py` | Symbolic closed forms without uncertainty: same-hotel agent, switching agent, shielding game, monopoly case. Section E (linear demand) is a robustness check not reported in the paper. | Props 1, 3(i), 4, 5; Sec 6.1; App A |
| `closed_forms_uncertainty.py` | Symbolic closed forms with demand uncertainty ($\theta<1$) and with adoption costs. | Props 1–3; Sec 6.2 |
| `uniform_threshold.py` | Symbolic threshold $\lambda_U$ at which the second (uniform-price) equilibrium appears. | App B, "Other equilibria" |
| `check_same_hotel.py` | Checks the equilibrium of Proposition 1 ($\theta=1$) and the uniform-price candidate against every early-price deviation on a grid. | Prop 1; App B |
| `check_deviations.py` | Base model, $\theta=1$: 84 cases, deviations at 3,001 early prices below $\hat q$. | Assumption 3; App B, "Base model, $\theta=1$" |
| `check_uncertainty.py` | Base model, $\theta<1$: 108 points, closed forms against the solver and deviation checks for three bounds on $\tau_H$. | Assumption 2; App B, "Base model, $\theta<1$" |
| `check_uniqueness.py` | Search for other symmetric equilibria below $\lambda_U$ (24 cases). | Sec 4.3; App B |
| `equilibrium_map.py` | Over $(\tau, m)$: where each equilibrium survives, and any other symmetric equilibria. | App B, "Other equilibria" |
| `check_switching_agent.py` | Switching agent: closed forms against the solver, and early-price deviations. | Prop 4; App B, "Extensions" |
| `shielding_game.py` | Shielding game: the four subgame profits and the Nash equilibria of the $2\times2$ policy game over $(\lambda, \phi)$. | Prop 5; Sec 6.2; App B |
| `rebooking_fee.py` | Rebooking fee: closed forms and solver checks, including fees at or above the markdown. | Prop 6; App B |
| `weak_state_valuation.py` | Weak demand as a lower late valuation instead of a lower mismatch cost: closed forms against a grid search. | Sec 6.1 |
| `paper_numbers.py` | Numbers quoted in the text that no other script prints (Section 5 illustrations and calibration, including the cost-per-room caveat; Section 6.2). | Secs 5, 6.2 |
| `make_figures.py` | Figures 2–4 (`fig_reaction.pdf`, `fig_incidence.pdf`, `fig_profit.pdf`), including the exact sign boundary of $\Delta\Pi$ at $\lambda=0.1, 0.3$ in Figure 4a. | Figs 2–4 |

## Notation in the code

The code uses a few names that differ from the paper.

| Code | Paper |
|---|---|
| transport cost `t`, `tau`, `tau_H` | mismatch cost $t$, $\tau$, $\tau_H$ |
| `lam`, `m`, `theta`, `phi` | $\lambda$, $m$, $\theta$, $\phi$ |
| MD (markdown) equilibrium | the equilibrium of Proposition 1 |
| U (uniform-price) equilibrium, `lam_U` | the second equilibrium of Appendix B, $\lambda_U$ |
| `agent="same"` / `agent="cross"` | same-hotel agent / switching agent (Sec 6.1) |
| `RA`, `RB` = refundable (R) or not (N) | rebookable or shielded policy (Sec 6.2) |
| Settings A–E in the docstrings | monopoly, same-hotel, switching, shielding, linear demand |
| "skipped" / "left out" | deviation prices with no pure-strategy continuation (App B) |

## Note on AI use

An AI assistant (Claude) was used to write and check this code. The author is responsible for it.
