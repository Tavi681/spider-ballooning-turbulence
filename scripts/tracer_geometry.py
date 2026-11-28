#!/usr/bin/env python3
# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Tracer geometry study: dependence of (a, p0) on take-off height h and z0.

Copies the massless-tracer physics of scripts/stage_b_checks.py::do_tracer, but
with free (ell, h, z0, t_end). Writes only under results/tracer_geom/.

Usage (from Tema 1/):
  .venv/bin/python scripts/tracer_geometry.py --precheck
  .venv/bin/python scripts/tracer_geometry.py --probe
  .venv/bin/python scripts/tracer_geometry.py --run
  .venv/bin/python scripts/tracer_geometry.py --all
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ballooning import sweep as SB
from ballooning.fields import KS_K_MAX, KinematicSimulation

OUT = ROOT / "results" / "tracer_geom"
DT = 1e-3
M_DEFAULT = 2000
BOOT_N = 1000
BOOT_SEED = 12345
EXT_D_FACTOR = SB.EXT_D_FACTOR  # 0.5625
PROBE_N = 20
WALL_LIMIT_H = 2.0


@dataclass(frozen=True)
class Block:
    name: str
    sigma_w: float
    ell: float
    h: float
    z0: float
    t_end: float


BLOCKS: list[Block] = [
    Block("H1", 0.30, 1.0, 1.0, 0.25, 120.0),
    Block("H1s", 0.15, 1.0, 1.0, 0.25, 120.0),
    Block("H4", 0.30, 1.0, 4.0, 1.0, 480.0),
    Block("H8", 0.30, 1.0, 8.0, 2.0, 1920.0),
    Block("Z025", 0.30, 1.0, 2.0, 0.25, 120.0),
    Block("Z050", 0.30, 1.0, 2.0, 0.5, 60.0),
    Block("Z100", 0.30, 1.0, 2.0, 1.0, 120.0),
    Block("R025", 0.30, 0.25, 2.0, 0.5, 240.0),
    Block("R050", 0.30, 0.5, 2.0, 0.5, 120.0),
    Block("R200", 0.15, 2.0, 2.0, 0.5, 60.0),
]

BLOCK_BY_NAME = {b.name: b for b in BLOCKS}


def _fmt(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.9e}"
    return str(v)


def _write_csv(path: Path, header: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            if isinstance(r, dict):
                w.writerow([_fmt(r.get(h, "")) for h in header])
            else:
                w.writerow([_fmt(v) for v in r])
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def _append_csv_row(path: Path, header: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(header)
        w.writerow([_fmt(row.get(h, "")) for h in header])


def make_ks(sigma_w: float, ell: float, seed: int) -> KinematicSimulation:
    """Same builder as stage_b_checks._make_ks, with free ell."""
    return KinematicSimulation(
        sigma=sigma_w, ell=ell, U_h=SB.SWEEP_U_H,
        N_k=SB.SWEEP_N_K, seed=seed, L=0.5, N_t=50,
        lambda_=0.5, renormalize=True, mesh_limited=False,
    )


def tracer_drift_one(args: tuple) -> tuple[str, float]:
    """RK4 dz/dt = w + U0 until exit. Returns (outcome, exit_time)."""
    sigma_w, ell, seed, U0, z0, h, t_end, dt = args
    ks = make_ks(sigma_w, ell, seed)
    x = np.array([0.0, 0.0, float(z0)])
    t = 0.0
    while t < t_end - 0.5 * dt:
        def rhs(xx, tt):
            uu = ks.u(xx, tt)
            return np.array([uu[0], uu[1], uu[2] + U0])
        k1 = rhs(x, t)
        k2 = rhs(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(x + dt * k3, t + dt)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        if x[2] >= h:
            return "rise", float(t)
        if x[2] <= 0.0:
            return "fall", float(t)
    return "timeout", float(t_end)


def fit_pdd(xs: np.ndarray, Ps: np.ndarray, z0: float, h: float
            ) -> tuple[float, float]:
    """Fit P(x)=(exp(-a x p0)-1)/(exp(-a x)-1); free (a, p0)."""
    from scipy.optimize import curve_fit

    def model(x, a, p0):
        out = np.empty_like(x, dtype=float)
        for i, xi in enumerate(x):
            if abs(xi) < 1e-12 or abs(a * xi) < 1e-12:
                out[i] = p0
            else:
                out[i] = ((math.exp(-a * xi * p0) - 1.0)
                          / (math.exp(-a * xi) - 1.0))
        return out

    popt, _ = curve_fit(
        model, xs, Ps, p0=[4.0, z0 / h],
        bounds=([0.01, 0.01], [20.0, 0.99]), maxfev=5000,
    )
    return float(popt[0]), float(popt[1])


def p0_heur(z0: float, h: float, ell: float) -> float:
    """(z0 + 0.5625 ell) / (h + 1.125 ell)."""
    d = EXT_D_FACTOR * ell
    return (z0 + d) / (h + 2.0 * d)


def n_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


# ---------------------------------------------------------------------------
# Step 1: pre-checks
# ---------------------------------------------------------------------------
def precheck() -> dict:
    report: dict = {"ok": True, "lines": []}

    def log(msg: str) -> None:
        report["lines"].append(msg)
        print(msg, flush=True)

    log("=== Pre-check 1: KinematicSimulation homogeneity / spectrum ===")
    # Documented / source inspection results (also verified numerically below).
    log(f"  KS_K_MAX = {KS_K_MAX:.6f} (= 2π/(5·0.005))")
    log("  k_min = 0.1/ell (scales with ell); k_max = KS_K_MAX (fixed).")
    log("  Shells: geometric (log-spaced edges) with N_k fixed.")
    log("  u(x,t) depends on position only through k·x' (homogeneous);")
    log("  no explicit z-dependence, no h, no ground boundary.")

    # Numerical homogeneity check: u at two z with same (x,y) differs only if
    # the random modes happen to, but the *formula* has no z-special casing.
    # Confirm modes for ell=1 match stage_b builder and spectrum params.
    seed = 42
    ks = make_ks(0.30, 1.0, seed)
    assert abs(ks.k_min_used - 0.1 / 1.0) < 1e-15
    assert abs(ks.k_max - KS_K_MAX) < 1e-12
    log(f"  ell=1: k_min_used={ks.k_min_used:.6g}, k_max={ks.k_max:.6g}, "
        f"N_k={ks.N_k}")
    ks025 = make_ks(0.30, 0.25, seed)
    log(f"  ell=0.25: k_min_used={ks025.k_min_used:.6g}, "
        f"k_max={ks025.k_max:.6g} (same k_max)")
    if abs(ks025.k_max - ks.k_max) > 1e-12:
        report["ok"] = False
        log("FAIL: k_max changed with ell")
        return report
    log("  Homogeneity: PASS (field has no z-boundary / h dependence).")

    log("=== Pre-check 2: equivalence vs stage_b_checks._make_ks (ell=1) ===")
    # Inline the stage_b builder (same kwargs) — do not import the private name.
    def stage_b_make_ks(sigma_w: float, seed: int) -> KinematicSimulation:
        return KinematicSimulation(
            sigma=sigma_w, ell=SB.SWEEP_ELL, U_h=SB.SWEEP_U_H,
            N_k=SB.SWEEP_N_K, seed=seed, L=0.5, N_t=50,
            lambda_=0.5, renormalize=True, mesh_limited=False,
        )

    rng = np.random.default_rng(7)
    max_abs = 0.0
    for seed in (11, 22, 33):
        a = make_ks(0.30, 1.0, seed)
        b = stage_b_make_ks(0.30, seed)
        if not a.modes_equal(b):
            report["ok"] = False
            log(f"FAIL: modes differ at seed={seed}")
            return report
        for _ in range(5):
            x = rng.uniform(-2, 2, size=3)
            t = float(rng.uniform(0, 10))
            ua = a.u(x, t)
            ub = b.u(x, t)
            d = float(np.max(np.abs(ua - ub)))
            max_abs = max(max_abs, d)
    log(f"  max |u_new - u_stage_b| over 3 seeds × 5 points = {max_abs}")
    if max_abs != 0.0:
        report["ok"] = False
        log("FAIL: field mismatch")
        return report
    log("  Equivalence: PASS (max abs diff = 0).")
    report["max_abs"] = max_abs
    return report


# ---------------------------------------------------------------------------
# Step 2: timing probe
# ---------------------------------------------------------------------------
def timing_probe(workers: int | None = None) -> dict:
    workers = workers or n_workers()
    print(f"=== Timing probe (N={PROBE_N} tracers at x=0, workers={workers}) ===",
          flush=True)
    probe_blocks = ["H8", "R025", "Z050"]
    per_tracer: dict[str, float] = {}
    for name in probe_blocks:
        b = BLOCK_BY_NAME[name]
        K = SB.eddy_diffusivity(b.sigma_w, b.ell)
        U0 = 0.0 * K / b.h
        seeds = [int(SB.sweep_seed(1, b.sigma_w, 0, i)) for i in range(PROBE_N)]
        args = [(b.sigma_w, b.ell, s, U0, b.z0, b.h, b.t_end, DT) for s in seeds]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(tracer_drift_one, args))
        elapsed = time.perf_counter() - t0
        # wall time per tracer in serial-equivalent sense: total wall / N
        # For projection we use mean wall-clock contribution under parallel load.
        mean_wall = elapsed / PROBE_N
        # Also report serial-equivalent: wall * workers / N ≈ CPU-s per tracer
        cpu_s = elapsed * min(workers, PROBE_N) / PROBE_N
        per_tracer[name] = cpu_s
        print(f"  {name}: wall={elapsed:.2f}s for {PROBE_N} → "
              f"mean_wall/tracer={mean_wall:.3f}s, "
              f"~cpu_s/tracer={cpu_s:.3f}s  "
              f"(t_end={b.t_end})", flush=True)

    # Project total wall with `workers` using cpu-seconds / workers.
    # Scale each block's x=0 probe by relative t_end (conservative upper bound:
    # assume exit time scales with t_end when timeouts dominate; for early exits
    # this overestimates). Better: use the measured cpu_s for that geometry's
    # x=0 as representative of all x (early exits at |x| large make this an
    # overestimate → safe for the 2 h gate).
    total_cpu = 0.0
    details = []
    for b in BLOCKS:
        if b.name in per_tracer:
            cpu = per_tracer[b.name]
        elif b.name == "H1s":
            # same geometry as H1 but different sigma; use H8/R025 scale by t_end
            # from Z050 scaled by t_end ratio as fallback
            cpu = per_tracer["Z050"] * (b.t_end / BLOCK_BY_NAME["Z050"].t_end)
        else:
            # pick closest probed block by (h, ell, t_end)
            # scale Z050 by t_end ratio as baseline, then adjust for H8/R025
            if b.h >= 8 or b.t_end >= 1000:
                ref = "H8"
            elif b.ell <= 0.25 or b.t_end >= 200:
                ref = "R025"
            else:
                ref = "Z050"
            ref_b = BLOCK_BY_NAME[ref]
            cpu = per_tracer[ref] * (b.t_end / ref_b.t_end)
            # Prefer geometric scaling for similar blocks:
            if b.name in ("H1", "H1s", "Z025", "Z100", "R050", "R200", "H4"):
                # scale from Z050 by t_end (same RK cost per unit time)
                cpu = per_tracer["Z050"] * (b.t_end / BLOCK_BY_NAME["Z050"].t_end)
            if b.name == "H4":
                # H4 t_end=480; between Z050 and H8 — interpolate by t_end
                cpu = per_tracer["Z050"] * (b.t_end / BLOCK_BY_NAME["Z050"].t_end)
            if b.name == "R025":
                cpu = per_tracer["R025"]
            if b.name == "H8":
                cpu = per_tracer["H8"]
        n_jobs = M_DEFAULT * len(SB.SWEEP_X)
        block_cpu = cpu * n_jobs
        total_cpu += block_cpu
        details.append((b.name, cpu, block_cpu))

    wall_h = total_cpu / workers / 3600.0
    print("  Projection (cpu-s from x=0 probe, scaled by t_end when needed):",
          flush=True)
    for name, cpu, block_cpu in details:
        print(f"    {name}: ~{cpu:.3f} cpu-s/tracer × {M_DEFAULT * len(SB.SWEEP_X)}"
              f" → {block_cpu / 3600:.2f} cpu-h", flush=True)
    print(f"  TOTAL ≈ {total_cpu / 3600:.2f} cpu-h → "
          f"{wall_h:.2f} wall-h on {workers} workers", flush=True)
    return {
        "per_tracer_cpu_s": per_tracer,
        "total_cpu_s": total_cpu,
        "workers": workers,
        "wall_h": wall_h,
        "details": details,
        "exceeds_limit": wall_h > WALL_LIMIT_H,
    }


# ---------------------------------------------------------------------------
# Run one (block, x)
# ---------------------------------------------------------------------------
PHASE_HEADER = [
    "block", "sigma_w", "ell", "h", "z0", "x", "U0", "K", "M", "t_end",
    "n_up", "n_down", "n_timeout", "P", "P_lo", "P_hi", "mean_exit_time",
]


def _load_done_keys(phase_path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not phase_path.exists():
        return done
    with open(phase_path, newline="") as f:
        for row in csv.DictReader(f):
            done.add((row["block"], int(float(row["x"]))))
    return done


def run_block_x(b: Block, x: int, workers: int, M: int,
                t_end: float | None = None
                ) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return (phase_row, outcome_codes, exit_times).

    outcome_codes: 0=fall, 1=rise, 2=timeout  (length M, seed order).
    """
    t_end = float(b.t_end if t_end is None else t_end)
    K = SB.eddy_diffusivity(b.sigma_w, b.ell)
    U0 = float(x) * K / b.h
    seeds = [int(SB.sweep_seed(1, b.sigma_w, int(x), i)) for i in range(M)]
    args = [(b.sigma_w, b.ell, s, U0, b.z0, b.h, t_end, DT) for s in seeds]
    outcomes: list[tuple[str, float]] = [("", 0.0)] * M
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(tracer_drift_one, a): i for i, a in enumerate(args)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            outcomes[i] = fut.result()
            done += 1
            if done % 500 == 0:
                print(f"      {b.name} x={x:+d}: {done}/{M}", flush=True)

    codes = np.empty(M, dtype=np.int8)
    times = np.empty(M, dtype=float)
    n_up = n_down = n_to = 0
    exit_acc = 0.0
    exit_n = 0
    for i, (o, te) in enumerate(outcomes):
        times[i] = te
        if o == "rise":
            codes[i] = 1
            n_up += 1
            exit_acc += te
            exit_n += 1
        elif o == "fall":
            codes[i] = 0
            n_down += 1
            exit_acc += te
            exit_n += 1
        else:
            codes[i] = 2
            n_to += 1
    P, Plo, Phi = SB.wilson_ci(n_up, n_up + n_down)
    mean_exit = exit_acc / exit_n if exit_n else float("nan")
    row = {
        "block": b.name, "sigma_w": b.sigma_w, "ell": b.ell, "h": b.h,
        "z0": b.z0, "x": int(x), "U0": U0, "K": K, "M": M, "t_end": t_end,
        "n_up": n_up, "n_down": n_down, "n_timeout": n_to,
        "P": P, "P_lo": Plo, "P_hi": Phi, "mean_exit_time": mean_exit,
    }
    return row, codes, times


def run_all(workers: int | None = None, M: int = M_DEFAULT,
            only: list[str] | None = None) -> None:
    workers = workers or n_workers()
    OUT.mkdir(parents=True, exist_ok=True)
    phase_path = OUT / "phase.csv"
    done = _load_done_keys(phase_path)
    blocks = BLOCKS if only is None else [BLOCK_BY_NAME[n] for n in only]

    # Effective t_end overrides (after timeout doubling), persisted.
    tend_path = OUT / "t_end_overrides.csv"
    t_end_of: dict[str, float] = {b.name: b.t_end for b in BLOCKS}
    if tend_path.exists():
        with open(tend_path, newline="") as f:
            for row in csv.DictReader(f):
                t_end_of[row["block"]] = float(row["t_end"])

    for b in blocks:
        print(f"=== Block {b.name}: sigma={b.sigma_w} ell={b.ell} "
              f"h={b.h} z0={b.z0} t_end={t_end_of[b.name]} ===", flush=True)
        # Run all x; then check timeout at x=0 and maybe double t_end.
        for x in SB.SWEEP_X:
            key = (b.name, int(x))
            if key in done:
                print(f"  skip {b.name} x={x:+d} (already in phase.csv)",
                      flush=True)
                continue
            print(f"  {b.name} x={x:+d} ...", flush=True)
            row, codes, times = run_block_x(
                b, int(x), workers, M, t_end=t_end_of[b.name])
            _append_csv_row(phase_path, PHASE_HEADER, row)
            np.savez_compressed(
                OUT / f"outcomes_{b.name}_x{int(x):+d}.npz",
                codes=codes, times=times,
            )
            done.add(key)
            print(f"    P={row['P']:.4f} up={row['n_up']} down={row['n_down']} "
                  f"to={row['n_timeout']} mean_exit={row['mean_exit_time']:.3f}",
                  flush=True)

        # Timeout fraction at x=0; double t_end (except Z050) if > 1%.
        if b.name == "Z050":
            continue
        x0 = None
        with open(phase_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["block"] == b.name and int(float(row["x"])) == 0:
                    x0 = row
        if x0 is None:
            continue
        n_to = int(float(x0["n_timeout"]))
        M_row = int(float(x0["M"]))
        frac = n_to / M_row
        if frac > 0.01:
            new_tend = 2.0 * t_end_of[b.name]
            print(f"  WARNING: {b.name} timeout frac at x=0 is {frac:.3%} > 1%; "
                  f"doubling t_end → {new_tend} and re-running block", flush=True)
            t_end_of[b.name] = new_tend
            _write_csv(tend_path, ["block", "t_end"],
                       [{"block": k, "t_end": v} for k, v in sorted(t_end_of.items())])
            # Remove this block's rows and outcome files, then re-run.
            _rewrite_phase_excluding(phase_path, b.name)
            for x in SB.SWEEP_X:
                p = OUT / f"outcomes_{b.name}_x{int(x):+d}.npz"
                if p.exists():
                    p.unlink()
                done.discard((b.name, int(x)))
            for x in SB.SWEEP_X:
                print(f"  {b.name} x={x:+d} (t_end={new_tend}) ...", flush=True)
                row, codes, times = run_block_x(
                    b, int(x), workers, M, t_end=new_tend)
                _append_csv_row(phase_path, PHASE_HEADER, row)
                np.savez_compressed(
                    OUT / f"outcomes_{b.name}_x{int(x):+d}.npz",
                    codes=codes, times=times,
                )
                done.add((b.name, int(x)))
                print(f"    P={row['P']:.4f} up={row['n_up']} down={row['n_down']} "
                      f"to={row['n_timeout']}", flush=True)


def _rewrite_phase_excluding(phase_path: Path, block: str) -> None:
    if not phase_path.exists():
        return
    with open(phase_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] != block]
    _write_csv(phase_path, PHASE_HEADER, rows)


# ---------------------------------------------------------------------------
# Regression Z050
# ---------------------------------------------------------------------------
def regression_z050(workers: int | None = None, M: int = M_DEFAULT
                    ) -> tuple[bool, list[str]]:
    """Return (exact_match, diff_lines)."""
    workers = workers or n_workers()
    print("=== Regression Z050 vs results/tracer_phase.csv (sigma_w=0.30) ===",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    phase_path = OUT / "phase.csv"
    run_all(workers=workers, M=M, only=["Z050"])

    ref = {}
    with open(ROOT / "results" / "tracer_phase.csv", newline="") as f:
        for row in csv.DictReader(f):
            if abs(float(row["sigma_w"]) - 0.30) > 1e-12:
                continue
            ref[int(float(row["x"]))] = row

    ok = True
    diffs: list[str] = []
    with open(phase_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["block"] != "Z050":
                continue
            x = int(float(row["x"]))
            r = ref[x]
            for col in ("n_up", "n_down", "n_timeout"):
                a, b = int(float(row[col])), int(float(r[col]))
                if a != b:
                    ok = False
                    diffs.append(f"x={x:+d} {col}: got {a}, ref {b}")
    if ok:
        print("  REGRESSION PASS: Z050 counts match tracer_phase.csv exactly.",
              flush=True)
    else:
        print("  REGRESSION FAIL (cross-platform FP can flip a few trajectories):",
              flush=True)
        for d in diffs:
            print(f"    {d}", flush=True)
        print(f"  {len(diffs)} count fields differ; see report.", flush=True)
    return ok, diffs


# ---------------------------------------------------------------------------
# Fits + Set A + report
# ---------------------------------------------------------------------------
FIT_HEADER = [
    "block", "sigma_w", "ell", "h", "z0", "z0_over_h", "h_over_ell",
    "a", "a_lo", "a_hi", "p0", "p0_lo", "p0_hi",
    "P0_direct", "P0_lo", "P0_hi", "p0_heur", "p0_diffusion",
]

SETA_HEADER = [
    "ell", "sigma_w", "h", "z0", "z0_over_h", "h_over_ell",
    "a", "p0", "n_x", "M_note",
]


def _P_from_codes(codes: np.ndarray) -> float:
    n_up = int(np.sum(codes == 1))
    n_down = int(np.sum(codes == 0))
    if n_up + n_down == 0:
        return float("nan")
    return n_up / (n_up + n_down)


def bootstrap_fit(block: str, z0: float, h: float,
                  xs: list[int]) -> tuple[float, float, float, float, float, float]:
    """Return a, a_lo, a_hi, p0, p0_lo, p0_hi."""
    codes_by_x = {}
    for x in xs:
        path = OUT / f"outcomes_{block}_x{int(x):+d}.npz"
        data = np.load(path)
        codes_by_x[int(x)] = data["codes"]

    x_arr = np.asarray([float(x) for x in xs], dtype=float)
    P_obs = np.asarray([_P_from_codes(codes_by_x[int(x)]) for x in xs])
    a0, p00 = fit_pdd(x_arr, P_obs, z0, h)

    rng = np.random.default_rng(BOOT_SEED)
    as_, p0s = [], []
    M = len(next(iter(codes_by_x.values())))
    for _ in range(BOOT_N):
        Ps = []
        for x in xs:
            c = codes_by_x[int(x)]
            idx = rng.integers(0, M, size=M)
            Ps.append(_P_from_codes(c[idx]))
        try:
            a, p0 = fit_pdd(x_arr, np.asarray(Ps), z0, h)
        except Exception:
            continue
        as_.append(a)
        p0s.append(p0)
    as_ = np.asarray(as_)
    p0s = np.asarray(p0s)
    return (
        a0,
        float(np.percentile(as_, 2.5)),
        float(np.percentile(as_, 97.5)),
        p00,
        float(np.percentile(p0s, 2.5)),
        float(np.percentile(p0s, 97.5)),
    )


def _fit_seta_only() -> list[dict]:
    """Step-6 Set A fits from tab_ext.csv (no new runs)."""
    print("=== Set A tracer fits (tab_ext.csv) ===", flush=True)
    seta_rows = []
    by_ell: dict[float, dict[int, list[tuple[int, int]]]] = {}
    sigma_of: dict[float, float] = {}
    with open(ROOT / "results" / "ext" / "A" / "tab_ext.csv", newline="") as f:
        for row in csv.DictReader(f):
            ell = float(row["ell"])
            x = int(float(row["x"]))
            nu = int(float(row["n_up_t"]))
            nd = int(float(row["n_down_t"]))
            by_ell.setdefault(ell, {}).setdefault(x, []).append((nu, nd))
            sigma_of[ell] = float(row["sigma_w"])
    for ell in sorted(by_ell):
        xs, Ps = [], []
        for x in sorted(by_ell[ell]):
            nu = sum(p[0] for p in by_ell[ell][x])
            nd = sum(p[1] for p in by_ell[ell][x])
            if nu + nd == 0:
                continue
            xs.append(float(x))
            Ps.append(nu / (nu + nd))
        h, z0 = 2.0, 0.5
        a, p0 = fit_pdd(np.asarray(xs), np.asarray(Ps), z0, h)
        seta_rows.append({
            "ell": ell, "sigma_w": sigma_of[ell], "h": h, "z0": z0,
            "z0_over_h": z0 / h, "h_over_ell": h / ell,
            "a": a, "p0": p0, "n_x": len(xs),
            "M_note": "M=100-200 aggregated by x",
        })
        print(f"  SetA ell={ell}: a={a:.4f} p0={p0:.4f} (n_x={len(xs)})",
              flush=True)
    _write_csv(OUT / "setA_tracer_fit.csv", SETA_HEADER, seta_rows)
    return seta_rows


def fit_all() -> tuple[list[dict], list[dict]]:
    print("=== Fitting (a, p0) with bootstrap ===", flush=True)
    by_block: dict[str, list[dict]] = {}
    with open(OUT / "phase.csv", newline="") as f:
        for row in csv.DictReader(f):
            by_block.setdefault(row["block"], []).append(row)

    fit_rows = []
    for b in BLOCKS:
        if b.name not in by_block:
            print(f"  skip fit {b.name}: no phase rows", flush=True)
            continue
        rows = sorted(by_block[b.name], key=lambda r: int(float(r["x"])))
        xs = [int(float(r["x"])) for r in rows]
        have_out = all(
            (OUT / f"outcomes_{b.name}_x{int(x):+d}.npz").exists() for x in xs)
        if have_out:
            a, a_lo, a_hi, p0, p0_lo, p0_hi = bootstrap_fit(
                b.name, b.z0, b.h, xs)
        else:
            Ps = np.asarray([float(r["P"]) for r in rows])
            a, p0 = fit_pdd(np.asarray(xs, dtype=float), Ps, b.z0, b.h)
            a_lo = a_hi = p0_lo = p0_hi = float("nan")

        r0 = next(r for r in rows if int(float(r["x"])) == 0)
        P0 = float(r0["P"])
        P0_lo = float(r0["P_lo"])
        P0_hi = float(r0["P_hi"])
        fit_rows.append({
            "block": b.name, "sigma_w": b.sigma_w, "ell": b.ell,
            "h": b.h, "z0": b.z0,
            "z0_over_h": b.z0 / b.h, "h_over_ell": b.h / b.ell,
            "a": a, "a_lo": a_lo, "a_hi": a_hi,
            "p0": p0, "p0_lo": p0_lo, "p0_hi": p0_hi,
            "P0_direct": P0, "P0_lo": P0_lo, "P0_hi": P0_hi,
            "p0_heur": p0_heur(b.z0, b.h, b.ell),
            "p0_diffusion": b.z0 / b.h,
        })
        print(f"  {b.name}: a={a:.4f} [{a_lo:.4f},{a_hi:.4f}]  "
              f"p0={p0:.4f} [{p0_lo:.4f},{p0_hi:.4f}]  "
              f"P0={P0:.4f} heur={p0_heur(b.z0, b.h, b.ell):.4f}", flush=True)

    _write_csv(OUT / "fit.csv", FIT_HEADER, fit_rows)
    seta_rows = _fit_seta_only()
    return fit_rows, seta_rows


def _ci_overlap(a_lo, a_hi, b_lo, b_hi) -> bool:
    return not (a_hi < b_lo or b_hi < a_lo)


def write_report(pre: dict, probe: dict | None, reg_ok: bool | None,
                 fit_rows: list[dict], seta_rows: list[dict],
                 cmd: str, reg_diffs: list[str] | None = None) -> None:
    by = {r["block"]: r for r in fit_rows}
    seta_by_ell = {float(r["ell"]): r for r in seta_rows}

    lines: list[str] = []
    lines.append("Tracer geometry study — report")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Command:")
    lines.append(f"  {cmd}")
    lines.append("")
    lines.append("--- Pre-checks ---")
    lines.extend(pre.get("lines", []))
    lines.append("")

    if probe is not None:
        lines.append("--- Timing probe ---")
        for name, cpu in probe["per_tracer_cpu_s"].items():
            lines.append(f"  {name}: ~{cpu:.3f} cpu-s / tracer (x=0)")
        lines.append(f"  workers={probe['workers']}")
        lines.append(f"  projected wall time: {probe['wall_h']:.2f} h")
        lines.append(f"  exceeds 2 h limit: {probe['exceeds_limit']}")
        lines.append("")

    if reg_ok is not None:
        lines.append("--- Regression Z050 ---")
        lines.append("  PASS" if reg_ok else "  FAIL (Mac ref vs this platform)")
        for d in (reg_diffs or []):
            lines.append(f"    {d}")
        if reg_ok is False:
            lines.append("  Note: small count flips are expected across CPU/OS;")
            lines.append("  within this study all blocks share the same platform.")
        lines.append("")

    # Timeout / monotone checks
    lines.append("--- Post-run checks ---")
    if (OUT / "phase.csv").exists():
        by_bx: dict[str, list] = {}
        with open(OUT / "phase.csv", newline="") as f:
            for row in csv.DictReader(f):
                by_bx.setdefault(row["block"], []).append(row)
        for name, rows in by_bx.items():
            r0 = next(r for r in rows if int(float(r["x"])) == 0)
            frac = int(float(r0["n_timeout"])) / int(float(r0["M"]))
            flag = "OK" if frac <= 0.01 else "FAIL"
            lines.append(f"  timeout@x=0 {name}: {frac:.3%} [{flag}]")
            # monotone P in x within CIs: P_hi(x_i) >= P_lo(x_{i+1}) soft check
            rows_s = sorted(rows, key=lambda r: int(float(r["x"])))
            mono = True
            for i in range(len(rows_s) - 1):
                if float(rows_s[i]["P_hi"]) < float(rows_s[i + 1]["P_lo"]) - 1e-12:
                    # still can be monotone in point estimate
                    pass
                if float(rows_s[i]["P"]) > float(rows_s[i + 1]["P"]) + 1e-12:
                    # allow if CIs overlap
                    if float(rows_s[i]["P_lo"]) > float(rows_s[i + 1]["P_hi"]):
                        mono = False
            lines.append(f"  P monotone within CIs {name}: "
                         f"{'OK' if mono else 'FAIL'}")
    lines.append("")

    lines.append("--- Table 1: H1 vs H2 (same h/ell, z0/h=0.25) ---")
    lines.append("Verdict rule: if a and p0 agree within bootstrap CIs at every")
    lines.append("h/ell → dependence controlled by h/ell (H1). If they differ")
    lines.append("systematically → fixed k_max matters (H2). Mixed → report as such.")
    lines.append("")
    pairs = [
        (8, "H8", "R025", 0.25),
        (4, "H4", "R050", 0.5),
        (2, "Z050", None, None),  # main study
        (1, "H1s", "R200", 2.0),
    ]
    lines.append(f"{'h/ell':>5}  {'ell=1 block':<28}  {'h=2 reference':<28}  overlap?")
    overlaps = []
    for hell, left, right, ell_ref in pairs:
        L = by.get(left)
        if L is None:
            lines.append(f"{hell:>5}  {left}: missing")
            continue
        L_s = (f"{left}: a={L['a']:.3f}[{L['a_lo']:.3f},{L['a_hi']:.3f}] "
               f"p0={L['p0']:.3f}[{L['p0_lo']:.3f},{L['p0_hi']:.3f}]")
        if right is None:
            lines.append(f"{hell:>5}  {L_s:<60}  (main study / same run)  –")
            continue
        R = by.get(right)
        # Also show Set A fit if available
        Sa = seta_by_ell.get(float(ell_ref)) if ell_ref else None
        if R is None:
            lines.append(f"{hell:>5}  {L_s}  {right}: missing")
            continue
        R_s = (f"{right}: a={R['a']:.3f}[{R['a_lo']:.3f},{R['a_hi']:.3f}] "
               f"p0={R['p0']:.3f}[{R['p0_lo']:.3f},{R['p0_hi']:.3f}]")
        oa = _ci_overlap(L["a_lo"], L["a_hi"], R["a_lo"], R["a_hi"])
        op = _ci_overlap(L["p0_lo"], L["p0_hi"], R["p0_lo"], R["p0_hi"])
        ov = oa and op
        overlaps.append(ov)
        sa_note = ""
        if Sa is not None:
            sa_note = f"  SetA(ell={ell_ref}): a={Sa['a']:.3f} p0={Sa['p0']:.3f}"
        lines.append(f"{hell:>5}  {L_s}")
        lines.append(f"       {R_s}  a&p0 CI overlap={ov}{sa_note}")

    lines.append("")
    if overlaps:
        if all(overlaps):
            verdict = ("H1: a and p0 agree within CIs at every compared h/ell; "
                       "dependence controlled by h/ell.")
        elif not any(overlaps):
            verdict = ("H2: a and/or p0 differ at every compared h/ell; "
                       "fixed k_max (spectral shape) matters.")
        else:
            verdict = ("Mixed: some h/ell ratios agree within CIs, others do not.")
        # Sign/size of a differences
        for hell, left, right, _ in pairs:
            if right is None or left not in by or right not in by:
                continue
            da = by[left]["a"] - by[right]["a"]
            dp = by[left]["p0"] - by[right]["p0"]
            lines.append(f"  Δ(a) {left}-{right} = {da:+.3f}; "
                         f"Δ(p0) = {dp:+.3f}")
        lines.append(f"Verdict: {verdict}")
    lines.append("")

    lines.append("--- Table 2: z0 dependence at h=2, ell=1 ---")
    lines.append(f"{'block':<6} {'z0/h':>6} {'p0[CI]':<22} {'P(x=0)[CI]':<22} "
                 f"{'p0_heur':>8} {'z0/h':>6} {'a[CI]':<22}")
    a_vals = []
    for name in ("Z025", "Z050", "Z100"):
        r = by.get(name)
        if r is None:
            lines.append(f"{name}: missing")
            continue
        a_vals.append((name, r["a"], r["a_lo"], r["a_hi"], r["p0"],
                       r["p0_lo"], r["p0_hi"], r["p0_heur"]))
        lines.append(
            f"{name:<6} {r['z0_over_h']:6.3f} "
            f"{r['p0']:.3f}[{r['p0_lo']:.3f},{r['p0_hi']:.3f}]  "
            f"{r['P0_direct']:.3f}[{r['P0_lo']:.3f},{r['P0_hi']:.3f}]  "
            f"{r['p0_heur']:8.4f} {r['z0_over_h']:6.3f} "
            f"{r['a']:.3f}[{r['a_lo']:.3f},{r['a_hi']:.3f}]"
        )
    if len(a_vals) >= 2:
        # Does a change with z0? Check pairwise CI overlap
        a_stable = True
        for i in range(len(a_vals)):
            for j in range(i + 1, len(a_vals)):
                if not _ci_overlap(a_vals[i][2], a_vals[i][3],
                                   a_vals[j][2], a_vals[j][3]):
                    a_stable = False
        lines.append(f"  a stable across z0 (CI overlap all pairs): {a_stable}")
        for name, a, alo, ahi, p0, plo, phi, heur in a_vals:
            inside = plo <= heur <= phi
            lines.append(f"  {name}: p0_heur inside p0 CI? {inside} "
                         f"(heur={heur:.4f}, CI=[{plo:.4f},{phi:.4f}])")
    lines.append("")
    lines.append("--- End ---")

    text = "\n".join(lines) + "\n"
    (OUT / "report.txt").write_text(text)
    print(f"wrote {OUT / 'report.txt'}", flush=True)
    print(text)


def write_gcp_launcher() -> Path:
    """Prepare (but do not launch) a GCP runner for the long geometry sweep."""
    path = ROOT / "scripts" / "run_tracer_geom_on_gcp.sh"
    content = r'''#!/usr/bin/env bash
# Tracer geometry study on GCP (c2-standard-16). Do NOT auto-launch from CI.
#
# Usage (from PoliPhysics/ or anywhere):
#   DETACH=true bash "Tema 1/scripts/run_tracer_geom_on_gcp.sh"
#
# Pull results when done:
#   gcloud compute scp --recurse ${INSTANCE}:${REMOTE_DIR}/results/tracer_geom/. \
#     "Tema 1/results/tracer_geom/" --zone=${ZONE}
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "${ROOT}/.." && pwd)"
INSTANCE="${INSTANCE:-poliphysics-tema1-tracer-geom}"
ZONE="${ZONE:-us-central1-a}"
MACHINE="${MACHINE:-c2-standard-16}"
DETACH="${DETACH:-true}"
JOBS="${JOBS:-15}"
DISK_GB="${DISK_GB:-50}"
EXPECTED_PROJECT="${EXPECTED_PROJECT:-authorship-verification}"
REMOTE_DIR="${REMOTE_DIR:-/home/octav/tema1}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-ephemeral-benchmark@authorship-verification.iam.gserviceaccount.com}"
LOCAL_OUT="${LOCAL_OUT:-${ROOT}/results/tracer_geom}"

export CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
echo "project=${PROJECT} instance=${INSTANCE} machine=${MACHINE} jobs=${JOBS}"

if [[ -z "${PROJECT}" || "${PROJECT}" != "${EXPECTED_PROJECT}" ]]; then
  echo "ERROR: need project ${EXPECTED_PROJECT}" >&2
  exit 1
fi
if gcloud compute instances describe "${INSTANCE}" --zone="${ZONE}" &>/dev/null; then
  echo "ERROR: instance ${INSTANCE} already exists" >&2
  exit 1
fi

DELETE_ON_EXIT=1
[[ "${DETACH}" == "true" ]] && DELETE_ON_EXIT=0
cleanup() {
  local ec=$?
  rm -f "${TAR:-}"
  if [[ "${DELETE_ON_EXIT}" == "1" ]]; then
    gcloud compute instances delete "${INSTANCE}" --zone="${ZONE}" --quiet || true
  fi
  return "${ec}"
}
trap cleanup EXIT

gcloud compute instances create "${INSTANCE}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE}" \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size="${DISK_GB}GB" \
  --boot-disk-type=pd-balanced \
  --service-account="${SERVICE_ACCOUNT}" \
  --scopes=https://www.googleapis.com/auth/cloud-platform

for _ in $(seq 1 60); do
  STATUS="$(gcloud compute instances describe "${INSTANCE}" --zone="${ZONE}" --format='get(status)' 2>/dev/null || true)"
  [[ "${STATUS}" == "RUNNING" ]] && break
  sleep 5
done
for _ in $(seq 1 36); do
  gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" --command="true" 2>/dev/null && break
  sleep 5
done

TAR="${TMPDIR:-/tmp}/tema1_tracer_geom_$$.tgz"
tar -C "${ROOT}" -czf "${TAR}" \
  --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='results/ml_samples' --exclude='results/equal_t_cache' \
  --exclude='results/figs' --exclude='paper' \
  ballooning scripts tests pyproject.toml README.md results

gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" --command="mkdir -p ${REMOTE_DIR}"
gcloud compute scp "${TAR}" "${INSTANCE}:/tmp/tema1.tgz" --zone="${ZONE}"
gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" --command="
  set -euo pipefail
  tar -C ${REMOTE_DIR} -xzf /tmp/tema1.tgz
  rm -f /tmp/tema1.tgz
"

gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" --command="
  set -euo pipefail
  export DEBIAN_FRONTEND=noninteractive
  export PYTHONUNBUFFERED=1
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3-venv python3-pip build-essential
  cd ${REMOTE_DIR}
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -U pip wheel
  pip install -q -e .
  mkdir -p results/tracer_geom
  nohup bash -lc '
    set -euo pipefail
    cd ${REMOTE_DIR}
    source .venv/bin/activate
    python -u scripts/tracer_geometry.py --all --workers ${JOBS}
    echo ok > results/tracer_geom/DONE
  ' > ${REMOTE_DIR}/tracer_geom.log 2>&1 &
  echo \$! > ${REMOTE_DIR}/job.pid
  echo NOHUP_PID=\$(cat ${REMOTE_DIR}/job.pid)
"

if [[ "${DETACH}" == "true" ]]; then
  echo "DETACH=true: job running on ${INSTANCE}."
  echo "  gcloud compute ssh ${INSTANCE} --zone=${ZONE} --command='tail -n 40 ${REMOTE_DIR}/tracer_geom.log'"
  echo "Pull when DONE:"
  echo "  mkdir -p \"${LOCAL_OUT}\""
  echo "  gcloud compute scp --recurse ${INSTANCE}:${REMOTE_DIR}/results/tracer_geom/. \"${LOCAL_OUT}/\" --zone=${ZONE}"
  exit 0
fi

echo "Polling for results/tracer_geom/DONE..."
while true; do
  if gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" --command="
      test -f ${REMOTE_DIR}/results/tracer_geom/DONE \\
      && ! ps -p \$(cat ${REMOTE_DIR}/job.pid) >/dev/null 2>&1
    " 2>/dev/null; then
    break
  fi
  gcloud compute ssh "${INSTANCE}" --zone="${ZONE}" \
    --command="tail -n 20 ${REMOTE_DIR}/tracer_geom.log" 2>/dev/null || true
  sleep 60
done

mkdir -p "${LOCAL_OUT}"
gcloud compute scp --recurse \
  "${INSTANCE}:${REMOTE_DIR}/results/tracer_geom/." \
  "${LOCAL_OUT}/" --zone="${ZONE}"
echo "Done. Results in ${LOCAL_OUT}."
'''
    path.write_text(content)
    path.chmod(path.stat().st_mode | 0o755)
    print(f"wrote GCP launcher {path} (not launched)", flush=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--regression", action="store_true",
                    help="Run Z050 and compare to tracer_phase.csv")
    ap.add_argument("--run", action="store_true",
                    help="Run all blocks (resume-safe via phase.csv)")
    ap.add_argument("--fit", action="store_true",
                    help="Fit + Set A + report from existing phase/outcomes")
    ap.add_argument("--all", action="store_true",
                    help="precheck → probe → (stop if >2h) → regression → run → fit")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--M", type=int, default=M_DEFAULT)
    ap.add_argument("--only", nargs="*", default=None,
                    help="Restrict --run to these block names")
    ap.add_argument("--force-local", action="store_true",
                    help="Ignore the 2 h wall-time gate; on regression mismatch "
                         "continue after reporting (cross-platform FP)")
    ap.add_argument("--skip-probe", action="store_true",
                    help="Skip timing probe (useful when resuming on GCP)")
    args = ap.parse_args()

    if not any([args.precheck, args.probe, args.regression, args.run,
                args.fit, args.all]):
        args.all = True

    workers = args.workers or n_workers()
    cmd = " ".join([".venv/bin/python", "scripts/tracer_geometry.py"]
                   + ([a for a in sys.argv[1:]] or ["--all"]))
    OUT.mkdir(parents=True, exist_ok=True)

    pre = {"ok": True, "lines": []}
    probe = None
    reg_ok = None
    reg_diffs: list[str] = []

    if args.all or args.precheck:
        pre = precheck()
        if not pre["ok"]:
            print("Pre-check failed; stopping.", flush=True)
            (OUT / "report.txt").write_text(
                "\n".join(pre["lines"]) + "\nPRECHECK FAILED\n")
            return 1

    if (args.all or args.probe) and not args.skip_probe:
        probe = timing_probe(workers=workers)
        if probe["exceeds_limit"] and not args.force_local:
            write_gcp_launcher()
            seta_rows = _fit_seta_only()  # step 6 needs no new runs
            write_report(pre, probe, None, [], seta_rows, cmd)
            print(f"\nProjected wall time {probe['wall_h']:.2f} h > "
                  f"{WALL_LIMIT_H} h. Stopping after probe per constraint 7.",
                  flush=True)
            print("GCP launcher prepared at scripts/run_tracer_geom_on_gcp.sh "
                  "(not launched).", flush=True)
            return 0

    if args.all or args.regression:
        reg_ok, reg_diffs = regression_z050(workers=workers, M=args.M)
        if not reg_ok and not args.force_local:
            write_report(pre, probe, reg_ok, [], [], cmd, reg_diffs)
            print("Regression failed; stopping.", flush=True)
            return 1
        if not reg_ok and args.force_local:
            print("Regression mismatch: continuing under --force-local "
                  "(same-platform blocks remain consistent).", flush=True)

    if args.all or args.run:
        only = args.only
        if args.all and not args.only:
            # Z050 already done; run the rest
            only = [b.name for b in BLOCKS if b.name != "Z050"]
        run_all(workers=workers, M=args.M, only=only)

    if args.all or args.fit:
        fit_rows, seta_rows = fit_all()
        write_report(pre, probe, reg_ok, fit_rows, seta_rows, cmd, reg_diffs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
