"""Generate the culled ("hard") fluid libraries for the hard-library campaign.

The full 61-fluid library has a thick band of ~15 fluids whose mixtures all reach ~12.0-12.1 %,
which is why one-stage and two-stage tie on it (bench/campaign_v2: paired diff -0.03 pp,
p = 0.30) -- both arms find a near-ceiling combo without needing to search well. This script
removes the top-K best-performing fluids so that near-optimal combos become RARE while the
outcome distribution stays continuous up to the (lower) optimum: no engineered needle or gap,
just less redundancy among good fluids.

Ranking: a fluid's score is the best feasible eta achieved by ANY evaluated combo containing
it (pure or as either mixture component), pooled over the three big post-fix campaigns --
bench/campaign_v2, bench/repr_ablation/descriptor, bench/hpc_campaign (~37.8k feasible
evaluations, ~12.7k distinct combos at the time of generation). Those trees are NOT committed,
so the generated CSVs are; re-running this script needs the bench data locally.

Outputs (committed):
  orc_bo/data/Joback_Refrigerants_cull10.csv   (51 fluids)
  orc_bo/data/Joback_Refrigerants_cull20.csv   (41 fluids)

Survivor rows are byte-identical to the original file (header included); only whole rows are
dropped. Point a run at one via ORC_BO_DATA_CSV (config.load_config reads it) -- do NOT edit
the packaged Joback_Refrigerants.csv, which every test pins.

Usage:  python scripts/make_culled_library.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "orc_bo" / "data" / "Joback_Refrigerants.csv"
TREES = [
    "bench/campaign_v2",
    "bench/repr_ablation/descriptor",
    "bench/hpc_campaign",
]
ETA_CEIL = 0.135   # one spurious REFPROP row (cis-2-Butene+HeavyWater, 24.2 %) sits above this
CULLS = [10, 20]


def pooled_evaluations() -> pd.DataFrame:
    frames = []
    for tree in TREES:
        for f in glob.glob(str(REPO / tree / "*" / "seed_*" / "scbo_results.csv")):
            frames.append(pd.read_csv(
                f, usecols=lambda c: c in {"phase", "mixture", "comp1", "comp2", "eta"}))
    if not frames:
        raise SystemExit(f"no scbo_results.csv found under {TREES} -- run from a machine "
                         "with the bench trees present")
    df = pd.concat(frames, ignore_index=True)
    df["eta"] = pd.to_numeric(df["eta"], errors="coerce")
    return df[(df["eta"] > 0) & (df["eta"] < ETA_CEIL)]


def rank_fluids(df: pd.DataFrame) -> list[tuple[str, float]]:
    """Fluids ordered by the best feasible eta of any combo containing them."""
    best: dict[str, float] = {}
    for col in ("comp1", "comp2"):
        for name, eta in df.groupby(col)["eta"].max().items():
            if isinstance(name, str) and name:
                best[name] = max(best.get(name, 0.0), float(eta))
    return sorted(best.items(), key=lambda kv: -kv[1])


def landscape(df: pd.DataFrame, removed: set[str]) -> str:
    keep = df[~df["comp1"].isin(removed) & ~df["comp2"].fillna("").isin(removed)]
    init = keep[keep["phase"] == "INIT"]
    ceiling = keep["eta"].max()
    near = (init["eta"] >= ceiling - 0.003).mean()
    top = keep.groupby("mixture")["eta"].max().sort_values(ascending=False).head(3)
    lines = [f"    new ceiling {ceiling * 100:.2f} %   P(random init >= 10.5 %) "
             f"{(init['eta'] >= 0.105).mean():.3f}   P(init within 0.3 pp of ceiling) {near:.4f}"]
    lines += [f"    top: {m}  {v * 100:.2f} %" for m, v in top.items()]
    return "\n".join(lines)


def main() -> None:
    df = pooled_evaluations()
    print(f"pooled feasible evaluations: {len(df):,}  distinct combos: {df['mixture'].nunique():,}")
    ranking = rank_fluids(df)

    lines = LIBRARY.read_text().splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    library_names = [r.split(",", 1)[0] for r in rows]

    for k in CULLS:
        removed = [name for name, _ in ranking[:k]]
        missing = [n for n in removed if n not in library_names]
        if missing:
            raise SystemExit(f"ranked fluids not in the library CSV: {missing}")
        out = LIBRARY.with_name(f"{LIBRARY.stem}_cull{k}.csv")
        survivors = [r for r in rows if r.split(",", 1)[0] not in set(removed)]
        out.write_text(header + "".join(survivors))
        print(f"\n{out.name}: {len(survivors)} fluids  (removed {k}: "
              + ", ".join(f"{n} {v*100:.2f}" for n, v in ranking[:k]) + ")")
        print(landscape(df, set(removed)))


if __name__ == "__main__":
    main()
