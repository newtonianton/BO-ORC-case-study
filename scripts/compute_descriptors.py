"""Compute the curated physico-chemical descriptor table, offline, with RDKit.

Reads ``orc_bo/data/fluid_smiles.csv`` (hand-curated, formula-verified) and writes
``orc_bo/data/fluid_descriptors.csv``. Run this ONCE locally after any change to the SMILES
table; the result is committed and read at runtime, so **RDKit is never needed on the cluster**
and is not a runtime dependency of ``orc_bo``.

    ./venv/Scripts/python.exe scripts/compute_descriptors.py

The descriptor set is deliberately small (7 features) because the library has only ~58 unique
fluids: a Gaussian-process surrogate over so few points cannot support a high-dimensional input
without overfitting. Each feature is chosen for its bearing on ORC-relevant behaviour --
volatility, polarity, and hydrogen bonding (the last is what makes ethanol anomalous):

    MolWt              molecular weight        (sets volatility / critical scale)
    MolLogP            Crippen logP            (polarity / hydrophobicity)
    TPSA               polar surface area      (polarity)
    NumHDonors         H-bond donors           (association)
    NumHAcceptors      H-bond acceptors        (association)
    NumRotatableBonds  chain flexibility       (long alkanes / esters vs rings)
    RingCount          ring count              (cyclics, aromatics, siloxane rings)
"""
from __future__ import annotations

import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

REPO = Path(__file__).resolve().parents[1]
SMILES_CSV = REPO / "orc_bo" / "data" / "fluid_smiles.csv"
OUT_CSV = REPO / "orc_bo" / "data" / "fluid_descriptors.csv"

# (column name, callable(mol) -> float). Column order is the descriptor-vector order and MUST
# stay stable -- orc_bo/descriptors.py reads these columns by name, but any reordering would
# still change nothing there; keep it stable anyway so committed CSVs diff cleanly.
DESCRIPTORS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Crippen.MolLogP),
    ("TPSA", rdMolDescriptors.CalcTPSA),
    ("NumHDonors", Lipinski.NumHDonors),
    ("NumHAcceptors", Lipinski.NumHAcceptors),
    ("NumRotatableBonds", Lipinski.NumRotatableBonds),
    ("RingCount", rdMolDescriptors.CalcNumRings),
]


def main() -> int:
    with open(SMILES_CSV, encoding="utf-8") as fh:
        smiles = list(csv.DictReader(fh))

    rows = []
    for r in smiles:
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            raise SystemExit(f"SMILES for {r['fluid']} failed to parse: {r['smiles']}")
        rows.append([r["fluid"]] + [f"{fn(mol):.6g}" for _, fn in DESCRIPTORS])

    header = ["fluid"] + [name for name, _ in DESCRIPTORS]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {len(rows)} fluids x {len(DESCRIPTORS)} descriptors -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
