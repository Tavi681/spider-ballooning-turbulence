# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Concatenate Stage B sweep shards; reject duplicates; report missing runs.

Usage (from Tema 1/):
  python scripts/merge_sweep_shards.py
  python scripts/merge_sweep_shards.py --shards results/sweep_shard_*.csv
  python scripts/merge_sweep_shards.py --out results/sweep.csv
  python scripts/merge_sweep_shards.py --ext-set A   # results/ext/A/
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ballooning import sweep as SB

RESULTS = ROOT / "results"
HEADER = [
    "N", "N_t", "sigma_w", "ell", "x", "Fbar_l", "q_nC", "seed", "split",
    "outcome", "exit_time", "R_over_L_mean", "R_over_L_std", "theta_L_mean",
    "dmin_min_um", "entangled", "newton_failures", "wall_time_s", "hdf5_path",
]


def _key(r: dict) -> tuple:
    N = int(r["N"])
    sigma_w = float(r["sigma_w"])
    x = int(float(r["x"]))
    seed = int(r["seed"])
    split = str(r.get("split", "main") or "main")
    M = SB.realizations_for(x, split)
    for i in range(M + 8):
        if SB.sweep_seed(N, sigma_w, x, i) == seed:
            return (N, sigma_w, x, i)
    return (N, sigma_w, x, seed)


def _prod_key(pt: SB.SweepPoint) -> tuple:
    return (pt.N, pt.sigma_w, pt.x, pt.i)


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "" if v != v else f"{v:.9e}"  # NaN -> empty
    return str(v)


def merge_ext(set_id: str, shards: list[Path] | None, out: Path | None) -> int:
    """Merge one extension ensemble's shards and rebuild its tab_ext.csv."""
    sid = str(set_id).upper()
    ext_dir = RESULTS / "ext" / sid
    if shards:
        paths = list(shards)
    else:
        paths = sorted(ext_dir.glob("sweep_shard_*.csv"))
        if not paths and (ext_dir / "sweep.csv").exists():
            paths = [ext_dir / "sweep.csv"]
    if not paths:
        print(f"no ext-{sid} shard CSVs found under {ext_dir}", file=sys.stderr)
        return 2
    for p in paths:
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 2

    rows: list[dict] = []
    seen: dict[tuple, str] = {}
    dupes = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                k = SB.ext_row_key(r)
                if k in seen:
                    dupes.append((k, seen[k], str(p)))
                    continue
                seen[k] = str(p)
                rows.append(r)

    expected = {pt.ext_key: pt for pt in SB.ext_points(sid)}
    missing = [pt for k, pt in expected.items() if k not in seen]

    out = out or (ext_dir / "sweep.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = SB.EXT_SWEEP_HEADER
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in header})

    tab = SB.aggregate_ext(rows)
    tab_path = ext_dir / "tab_ext.csv"
    with open(tab_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SB.EXT_TAB_HEADER)
        for rec in tab:
            w.writerow([_fmt(rec[h]) for h in SB.EXT_TAB_HEADER])

    print(f"merged {len(paths)} ext-{sid} shard(s) → {out}")
    print(f"  rows written: {len(rows)}")
    print(f"  duplicates rejected: {len(dupes)}")
    print(f"  missing vs set {sid}: {len(missing)} / {len(expected)}")
    print(f"  aggregated {len(tab)} group(s) → {tab_path}")
    if dupes:
        print("  first duplicates:")
        for k, a, b in dupes[:10]:
            print(f"    {k} in {a} and {b}")
    if missing:
        print("  first missing:")
        for pt in missing[:10]:
            print(f"    N={pt.N} sigma_w={pt.sigma_w} ell={pt.ell} "
                  f"m_mg={pt.m_mg} x={pt.x} z_E={pt.z_E} "
                  f"Fbar_peak={pt.fbar_peak} i={pt.i}")
    return 1 if dupes or missing else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", default=None,
                    help="shard CSVs (default: results/sweep_shard_*.csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="merged CSV (default: results/sweep.csv, or "
                         "results/ext/<SET>/sweep.csv with --ext-set)")
    ap.add_argument("--ext-set", choices=list(SB.EXT_SETS), default=None,
                    help="merge results/ext/<SET>/sweep_shard_*.csv and "
                         "rebuild tab_ext.csv instead of the B1+B2 sweep")
    ns = ap.parse_args()

    if ns.ext_set:
        return merge_ext(ns.ext_set,
                         [Path(p) for p in ns.shards] if ns.shards else None,
                         ns.out)

    out_path = ns.out or (RESULTS / "sweep.csv")
    if ns.shards:
        paths = [Path(p) for p in ns.shards]
    else:
        paths = sorted(RESULTS.glob("sweep_shard_*.csv"))
        if (RESULTS / "sweep.csv").exists() and not paths:
            paths = [RESULTS / "sweep.csv"]
    if not paths:
        print("no shard CSVs found", file=sys.stderr)
        return 2
    for p in paths:
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 2

    rows: list[dict] = []
    seen: dict[tuple, str] = {}
    dupes = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                k = _key(r)
                if k in seen:
                    dupes.append((k, seen[k], str(p)))
                    continue
                seen[k] = str(p)
                rows.append(r)

    expected = {_prod_key(pt): pt for pt in SB.iter_production_points()}
    missing = [pt for k, pt in expected.items() if k not in seen]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in HEADER})

    print(f"merged {len(paths)} shard(s) → {out_path}")
    print(f"  rows written: {len(rows)}")
    print(f"  duplicates rejected: {len(dupes)}")
    print(f"  missing vs production grid: {len(missing)} / {len(expected)}")
    if dupes:
        print("  first duplicates:")
        for k, a, b in dupes[:10]:
            print(f"    {k} in {a} and {b}")
    if missing:
        print("  first missing:")
        for pt in missing[:10]:
            print(f"    N={pt.N} sigma_w={pt.sigma_w} x={pt.x} i={pt.i} "
                  f"split={pt.split}")
    return 1 if dupes or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
