# When the Guest Never Stops Watching: replication code

Code for *When the Guest Never Stops Watching: Involuntary Price Protection in Agentic Hotel Booking*
(December 2026). The scripts derive the closed forms (with `sympy`), check them against a numerical
solver, print every number quoted in the text and draw Figures 2–4. The output of each script, as run
for the paper, is saved in [`output/`](output/).

```bash
pip install -r requirements.txt   # Python 3.10 or later
python3 closed_forms.py           # each script runs on its own
```

| Script | Content | Paper |
|---|---|---|
| `model.py` | Numerical solver used by the other scripts | App B |
| `closed_forms.py` | Closed forms without demand uncertainty | Props 1, 3(i), 4, 5; Sec 6.1; App A |
| `closed_forms_uncertainty.py` | Closed forms with demand uncertainty and adoption costs | Props 1–3; Sec 6.2 |
| `uniform_threshold.py` | Threshold $\lambda_U$ of the second (uniform-price) equilibrium | App B |
| `check_*.py`, `equilibrium_map.py` | Closed forms against the solver; deviation and uniqueness checks | Assumptions 2–3; Props 1, 4; Sec 4.3; App B |
| `shielding_game.py` | Shielding game | Prop 5; Sec 6.2 |
| `rebooking_fee.py` | Rebooking fee | Prop 6 |
| `weak_state_valuation.py` | Weak demand as a lower late valuation | Sec 6.1 |
| `paper_numbers.py` | Other numbers quoted in the text | Secs 5, 6.2 |
| `make_figures.py` | Figures 2–4, written to `figures/` | Figs 2–4 |

In the code, `tau` is the mismatch cost $\tau$, MD is the equilibrium of Proposition 1, U is the
second equilibrium of Appendix B, and `agent="cross"` is the switching agent.
