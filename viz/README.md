# Visualisation suite

Trimmed to the cost sweeps (2026-07-30). The convergence / performance / property-space /
feasibility / coverage-ablation scripts and their figures were deleted; recover them from git
history (`git show HEAD:viz/convergence.py`) if ever needed. Palette and matplotlib defaults
live in [`style.py`](style.py).

## Figures

| Script | Output | What it shows |
|---|---|---|
| `ratio_sweep_fixedbudget.py` | `figures/ratio_sweep_fixedbudget/ratio_sweep_fullrange.png` | **Fixed effort.** All 50 SCBOs always run, so one-stage always spends 2500 u and two-stage's overspend past that line is its property-screening bill. Columns = property-screen price (0/1/2/5 u). |
| `ratio_sweep_fixedbudget.py` | `figures/ratio_sweep_fixedbudget/ratio_sweep_fixedbudget.png` | **Fixed resource.** Every arm spends B=2500 u, so a dearer property screen costs two-stage evaluations (50/49/48/45 mixture). |
| `ratio_sweep.py` | `figures/ratio_sweep/` | **Stale / unreproducible.** Pre-fix sweep over `bench/final*`; its `final_pc50` / `final_pcfree` trees are gone. Kept for the rendered PNG only. |

```bash
python viz/ratio_sweep_fixedbudget.py   # renders both views
```

Both views re-cost the single `bench/overnight` campaign (one SCBO = 50 units fixed; the
property-screen price is the swept variable). Cost never influences the search, so re-pricing one
trajectory is exact — but see CLAUDE.md §6 for what that framing can and cannot answer. NB
"screen" here always means a *property screen* (one lab-scale lookup of one chemical's
properties), not the `step8_proposal="screen"` forward-screening proposal strategy — though note
`bench/overnight`'s two-stage arm did run that ablation strategy rather than the paper's inverse
design (CLAUDE.md §7).

`figures/ratio_sweep_fixedbudget/budget_frontiers.png` is an orphan: its generator was lost with
an old scratchpad and it predates the current framing.

## Prior finding worth keeping (from the deleted `coverage_ablation.py`)

Sweeping `n_property_targets` over {8, 20, 40} on the pre-fix `bench/cov08` / `full3` / `cov40`
trees left best η **flat-to-declining** with coverage (pure: 0.1327 → 0.1310 → 0.1284) — it never
rose. More cheap screening did **not** help: the SCBO evaluations are the only source of
efficiency information and therefore the bottleneck, and with the Tc band off, denser coverage
mildly misled the reachability GPC toward reachable-but-inoperable fluids. Caveat: those are
pre-pinch-fix absolute numbers (η ~13 %), so treat the *direction* as the finding, not the level.
This is the main piece of evidence against simply screening more.
