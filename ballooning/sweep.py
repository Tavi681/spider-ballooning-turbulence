# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Stage B production sweep (Algorithm alg:sweep).

Grid, seed hash, per-realization rows, Wilson CI aggregates, and P_dd
(Eq. (eq:Pdd)). Orchestration / resume / parallelism live in
``scripts/stage_b.py``. This module must not be imported by
``scripts/produce_results.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .params import Params
from .geometry import Topology
from .integrator import simulate
from . import observables
from .studies import WC_E, charge_for_lift_ratio


# ---------------------------------------------------------------------------
# Grid (Stage B production -- final spec B1/B2)
# ---------------------------------------------------------------------------
SWEEP_N = (1, 2, 4, 8)
SWEEP_SIGMA_W = (0.15, 0.30)
SWEEP_ELL = 1.0
SWEEP_U_H = 1.0
SWEEP_M_KG = 1e-6  # 1 mg
SWEEP_Z0 = 0.5
SWEEP_H = 2.0
SWEEP_T_END = 60.0
SWEEP_X = (-4, -2, -1, 0, 1, 2, 4)
SWEEP_X_CORE = (-1, 0, 1)      # M=200 (dense near the transition)
SWEEP_M_CORE = 200            # realizations for x in SWEEP_X_CORE
SWEEP_M_WING = 100            # realizations for the other x
SWEEP_M_REALIZATIONS = 200   # legacy uniform-M default (cost probe / smoke / tests)
SWEEP_N_K = 200
SWEEP_N_T = 50               # Stage B production resolution (B0/T2 validated)
SWEEP_OUTPUT_DT = 0.01       # HDF5 / ML cadence (B3)
SWEEP_SNAPSHOT_DT = 0.25     # fig:snapshot cadence (subsampled from HDF5 frames)
SWEEP_DT_MAX = 1e-2          # default; overridden by B0/T3 via results/b0_config.json
SWEEP_E = WC_E

# --- B2 generalization groups -------------------------------------------
SWEEP_GEN_N = (3, 6)          # gen_N: new thread counts
SWEEP_GEN_N_SIGMA = 0.30
SWEEP_GEN_SIGMA = 0.22        # gen_sigma: new sigma_w
SWEEP_GEN_SIGMA_N = (2, 4)
SWEEP_GEN_X = (-1, 0, 1)
SWEEP_M_GEN = 50

# Relative per-run cost weights for shard balancing. Seeded from the stored
# cost probe (mean wall s at N_t=100, N in 1/2/4/8); N=3/6 linearly
# interpolated/extrapolated. Only relative magnitudes matter, so the N_t/dt
# rescaling cancels and these are safe to bake in for deterministic sharding.
SWEEP_COST_WEIGHTS = {
    1: 675.71, 2: 1754.44, 3: 2165.30, 4: 2576.15, 6: 4298.90, 8: 6021.62,
}

# --- Extension ensembles A/B/C (opt-in; never part of the B1/B2 grid) ------
# A: eddy size ell relative to the thread length; B: spider mass (inertia);
# C: an electric field that decays with height. Everything else is fixed at the
# Stage B production values (U_h=1, z0=0.5, h=2, N_t=50, tip charge, clamped
# release, turb_renormalize=True, N_k=200).
EXT_SETS = ("A", "B", "C")

# A: (ell [m], sigma_w [m/s], t_end [s]) at N=4, plus one N=8 block.
EXT_A_GROUPS = ((0.25, 0.30, 240.0), (0.5, 0.30, 120.0), (2.0, 0.15, 60.0))
EXT_A_N = 4
EXT_A_X = (-2, -1, 0, 1, 2)
EXT_A_X_CORE = (-1, 0, 1)      # M=200; the |x|=2 wings use M=100
EXT_A_M_CORE = 200
EXT_A_M_WING = 100
EXT_A_N8 = 8
EXT_A_N8_ELL = 0.25
EXT_A_N8_SIGMA_W = 0.30
EXT_A_N8_X = (-1, 0, 1)
EXT_A_N8_M = 200
EXT_A_N8_T_END = 240.0

# B: spider mass (the 1 mg main sweep is the third, already-computed point).
EXT_B_M_KG = (0.3e-6, 3e-6)
EXT_B_N = 4
EXT_B_SIGMA_W = 0.30
EXT_B_ELL = 1.0
EXT_B_X = (-1, 0, 1)
EXT_B_M = 200
EXT_B_T_END = 60.0

# C: prominence field, (z_E [m], Fbar_peak) pairs.
EXT_C_N = 4
EXT_C_SIGMA_W = 0.30
EXT_C_ELL = 1.0
EXT_C_GRID = ((1.0, 1.2), (1.0, 1.5), (1.0, 1.8),
              (2.0, 1.1), (2.0, 1.2), (2.0, 1.5))
EXT_C_M = 200
EXT_C_T_END = 300.0
EXT_E_FAR = 120.0            # far field of the prominence model [V/m]

# Phase-model constants fitted on the tracer study (results/tracer_phase.csv):
# P(x) = (exp(-a x p0) - 1)/(exp(-a x) - 1), i.e. Eq. (eq:Pdd) with an
# effective diffusivity K_eff = sigma_w ell / a and an effective start p0.
EXT_PRED_A = 4.2
EXT_PRED_P0 = 0.34
# p0(ell) variant: absorbing walls pushed out by d = EXT_D_FACTOR * ell.
EXT_D_FACTOR = 0.5625
EXT_PRED_N_GRID = 20001      # grid points for the set-C drift-diffusion integral


def eddy_diffusivity(sigma_w: float, ell: float = SWEEP_ELL) -> float:
    """K = sigma_w * ell."""
    return float(sigma_w) * float(ell)


def settling_speed(P: Params) -> float:
    """w_s = m g / (N eta_par L + zeta_s)."""
    return P.m * P.g / (P.N * P.eta_par * P.L + P.zeta_s)


def fbar_from_x(N: int, sigma_w: float, x: int, m: float = SWEEP_M_KG,
                L: float = 0.5, N_t: int = 100,
                ell: float = SWEEP_ELL) -> float:
    """Fbar_l = 1 + x * K / (w_s h), with K = sigma_w * ell."""
    P = Params(N=N, N_t=N_t, L=L, m=m)
    w_s = settling_speed(P)
    K = eddy_diffusivity(sigma_w, ell)
    return 1.0 + float(x) * K / (w_s * SWEEP_H)


def sweep_seed(N: int, sigma_w: float, x: int, i: int) -> int:
    """Deterministic seed from the grid key (N, sigma_w, x, i).

    Formula (documented):
        key = f\"{N}|{sigma_w:.6g}|{int(x)}|{int(i)}\"   # ASCII
        seed = int.from_bytes(blake2b(key, digest_size=8), \"little\") % (2**31 - 1)

    Uses blake2b so the mapping is stable across processes and independent of
    Python's salted ``hash()``.
    """
    key = f"{int(N)}|{float(sigma_w):.6g}|{int(x)}|{int(i)}".encode("ascii")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def ext_sweep_seed(seed_tag: str, N: int, sigma_w: float, ell: float, x: int,
                   i: int, z_E: float | None = None,
                   fbar_peak: float | None = None) -> int:
    """Deterministic seed for a tagged extension point.

    Formula (documented):
        key  = f\"{seed_tag}|{N}|{sigma_w:.6g}|{ell:.6g}|{int(x)}|{int(i)}\"
        key += f\"|{z_E:.6g}|{fbar_peak:.6g}\"          # prominence points only
        seed = int.from_bytes(blake2b(key, digest_size=8), \"little\") % (2**31 - 1)

    The ``ell`` term separates set A's eddy sizes; the ``z_E``/``fbar_peak``
    terms separate set C's configurations, which share ``x = 0`` in the key
    because ``x`` is not used there (``Fbar_peak`` fixes the charge instead).
    An empty ``seed_tag`` is not a valid input here: those points reuse
    :func:`sweep_seed`, i.e. the main sweep's field (see ``SweepPoint.seed``).
    """
    if not seed_tag:
        raise ValueError("ext_sweep_seed needs a non-empty seed_tag")
    prominence = fbar_peak is not None
    x_key = 0 if prominence else int(x)
    key = (f"{seed_tag}|{int(N)}|{float(sigma_w):.6g}|{float(ell):.6g}"
           f"|{x_key}|{int(i)}")
    if prominence:
        key += f"|{float(z_E):.6g}|{float(fbar_peak):.6g}"
    digest = hashlib.blake2b(key.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def P_dd(U0: float, K: float, z0: float = SWEEP_Z0, h: float = SWEEP_H) -> float:
    """Analytic rise probability, Eq. (eq:Pdd).

    Brownian motion with drift ``U0`` and diffusivity ``K`` between absorbing
    barriers at 0 and ``h``, starting at ``z0``:

        P_dd = (exp(-U0 z0 / K) - 1) / (exp(-U0 h / K) - 1)

    with the zero-drift limit ``P_dd -> z0 / h``. Here
    ``U0 = w_s (Fbar_l - 1)`` and ``K = sigma_w * ell``.
    """
    if K <= 0.0:
        return float("nan")
    if abs(U0) < 1e-30 * (abs(K) + 1.0):
        return z0 / h
    a = U0 / K
    num = math.exp(-a * z0) - 1.0
    den = math.exp(-a * h) - 1.0
    if abs(den) < 1e-300:
        return z0 / h
    return num / den


def wilson_ci(n_success: int, n_total: int, z: float = 1.959963984540054):
    """Wilson score 95% CI for a binomial proportion.

    Returns ``(P, P_lo, P_hi)``. If ``n_total == 0`` all NaN.
    """
    if n_total <= 0:
        return float("nan"), float("nan"), float("nan")
    p = n_success / n_total
    z2 = z * z
    den = 1.0 + z2 / n_total
    centre = (p + z2 / (2.0 * n_total)) / den
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_total)) / n_total)
              / den)
    return p, max(0.0, centre - margin), min(1.0, centre + margin)


@dataclass(frozen=True)
class SweepPoint:
    N: int
    sigma_w: float
    x: int
    i: int  # realization index in 0 .. M-1
    split: str = "main"  # "main" (B1), "gen_N" or "gen_sigma" (B2)
    # --- extension ensembles A/B/C; the defaults reproduce the B1/B2 grid ---
    ell: float = SWEEP_ELL          # eddy / integral length scale [m] (set A)
    m_kg: float = SWEEP_M_KG        # spider mass [kg] (set B)
    field: str = "constant"         # "constant" or "prominence" (set C)
    z_E: float | None = None        # prominence decay length [m] (set C)
    fbar_peak: float | None = None  # Fbar_l at the peak field; x unused (set C)
    t_end: float | None = None      # per-point timeout [s]; None = caller's
    seed_tag: str = ""              # "" reuses the main-sweep seed / KS field
    ext_set: str = ""               # "", "A", "B" or "C"

    @property
    def seed(self) -> int:
        if not self.seed_tag:
            return sweep_seed(self.N, self.sigma_w, self.x, self.i)
        return ext_sweep_seed(self.seed_tag, self.N, self.sigma_w, self.ell,
                              self.x, self.i, z_E=self.z_E,
                              fbar_peak=self.fbar_peak)

    @property
    def Fbar_l(self) -> float:
        if self.fbar_peak is not None:
            return float(self.fbar_peak)
        return fbar_from_x(self.N, self.sigma_w, self.x, m=self.m_kg,
                           ell=self.ell)

    @property
    def K(self) -> float:
        return eddy_diffusivity(self.sigma_w, self.ell)

    @property
    def m_mg(self) -> float:
        return self.m_kg * 1e6

    @property
    def key(self) -> tuple:
        """Resume / dedup key (N, sigma_w, x, seed)."""
        return (self.N, self.sigma_w, self.x, self.seed)

    @property
    def ext_key(self) -> tuple:
        """Resume / dedup key for extension points (includes every knob)."""
        return (self.ext_set, self.N, self.sigma_w, self.ell, self.m_kg,
                self.field, self.z_E, self.fbar_peak, self.x, self.i)


def realizations_for(x: int, split: str = "main") -> int:
    """M (number of realizations) for a (x, split) group."""
    if split == "main":
        return SWEEP_M_CORE if x in SWEEP_X_CORE else SWEEP_M_WING
    return SWEEP_M_GEN


def iter_grid_points(M: int = SWEEP_M_REALIZATIONS,
                     N_values=SWEEP_N) -> list[SweepPoint]:
    """Uniform-M grid (cost probe / smoke / tests): N=1,2,4 then N=8.

    This helper keeps a single M for every (sigma_w, x); the production grid with
    per-x M and the B2 generalization set is built by :func:`iter_production_points`.
    """
    ordered = [n for n in (1, 2, 4, 8) if n in set(N_values)]
    out: list[SweepPoint] = []
    for N in ordered:
        for sigma_w in SWEEP_SIGMA_W:
            for x in SWEEP_X:
                for i in range(M):
                    out.append(SweepPoint(N=N, sigma_w=sigma_w, x=x, i=i))
    return out


def b1_groups() -> list[tuple]:
    """(N, sigma_w, x, M, split) for the B1 main grid (N outer, 1/2/4/8)."""
    out = []
    for N in (1, 2, 4, 8):
        for sigma_w in SWEEP_SIGMA_W:
            for x in SWEEP_X:
                out.append((N, sigma_w, x, realizations_for(x, "main"), "main"))
    return out


def b2_groups() -> list[tuple]:
    """(N, sigma_w, x, M, split) for the B2 generalization set."""
    out = []
    for N in SWEEP_GEN_N:                       # gen_N: N in {3,6}, sigma_w=0.30
        for x in SWEEP_GEN_X:
            out.append((N, SWEEP_GEN_N_SIGMA, x, SWEEP_M_GEN, "gen_N"))
    for N in SWEEP_GEN_SIGMA_N:                 # gen_sigma: N in {2,4}, sigma_w=0.22
        for x in SWEEP_GEN_X:
            out.append((N, SWEEP_GEN_SIGMA, x, SWEEP_M_GEN, "gen_sigma"))
    return out


def iter_production_points() -> list[SweepPoint]:
    """Full B1+B2 grid in run order: B2 first, then B1 N in {1,2,4}, then N=8.

    B1: N in {1,2,4,8} x sigma_w in {0.15,0.30} x x in {-4,-2,-1,0,1,2,4};
        M=200 for x in {-1,0,1}, else M=100  ->  8000 runs (split="main").
    B2: gen_N (N in {3,6}, sigma_w=0.30) + gen_sigma (N in {2,4}, sigma_w=0.22),
        x in {-1,0,1}, M=50  ->  300+300 runs.
    """
    out: list[SweepPoint] = []
    for (N, sigma_w, x, M, split) in b2_groups():
        for i in range(M):
            out.append(SweepPoint(N, sigma_w, x, i, split))
    b1 = b1_groups()
    for N_sel in ((1, 2, 4), (8,)):
        for (N, sigma_w, x, M, split) in b1:
            if N not in N_sel:
                continue
            for i in range(M):
                out.append(SweepPoint(N, sigma_w, x, i, split))
    return out


def ext_points(set_id: str) -> list[SweepPoint]:
    """Grid for one extension ensemble: A (3000), B (1200) or C (1200 runs).

    A: ell in {0.25, 0.5, 2} m at N=4 (x in -2..2, M=200 for |x|<=1 else 100,
       t_end 240/120/60 s) plus N=8 at ell=0.25 (x in {-1,0,1}, M=200, 240 s).
    B: m in {0.3, 3} mg at N=4, sigma_w=0.30, ell=1, x in {-1,0,1}, M=200, 60 s.
       The empty seed tag makes every run reuse the seed -- hence the whole KS
       field -- of the main-sweep 1 mg run with the same (N, sigma_w, x, i).
    C: prominence field at N=4, sigma_w=0.30, ell=1, six (z_E, Fbar_peak)
       pairs, M=200, 300 s.
    """
    sid = str(set_id).upper()
    if sid not in EXT_SETS:
        raise ValueError(f"unknown extension set {set_id!r}, expected one of "
                         f"{EXT_SETS}")
    out: list[SweepPoint] = []
    if sid == "A":
        for (ell, sigma_w, t_end) in EXT_A_GROUPS:
            for x in EXT_A_X:
                M = EXT_A_M_CORE if x in EXT_A_X_CORE else EXT_A_M_WING
                for i in range(M):
                    out.append(SweepPoint(
                        N=EXT_A_N, sigma_w=sigma_w, x=x, i=i, ell=ell,
                        t_end=t_end, seed_tag="A", ext_set="A"))
        for x in EXT_A_N8_X:
            for i in range(EXT_A_N8_M):
                out.append(SweepPoint(
                    N=EXT_A_N8, sigma_w=EXT_A_N8_SIGMA_W, x=x, i=i,
                    ell=EXT_A_N8_ELL, t_end=EXT_A_N8_T_END, seed_tag="A",
                    ext_set="A"))
    elif sid == "B":
        for m_kg in EXT_B_M_KG:
            for x in EXT_B_X:
                for i in range(EXT_B_M):
                    out.append(SweepPoint(
                        N=EXT_B_N, sigma_w=EXT_B_SIGMA_W, x=x, i=i,
                        ell=EXT_B_ELL, m_kg=m_kg, t_end=EXT_B_T_END,
                        seed_tag="", ext_set="B"))
    else:
        for (z_E, fbar_peak) in EXT_C_GRID:
            for i in range(EXT_C_M):
                out.append(SweepPoint(
                    N=EXT_C_N, sigma_w=EXT_C_SIGMA_W, x=0, i=i, ell=EXT_C_ELL,
                    field="prominence", z_E=z_E, fbar_peak=fbar_peak,
                    t_end=EXT_C_T_END, seed_tag="C", ext_set="C"))
    if sid in ("A", "B"):
        # Negative Fbar_l would mean a negative charge; the main grid excluded
        # such points. Minima are 0.48 (A) and 0.13 (B).
        worst = min(pt.Fbar_l for pt in out)
        if not worst > 0.0:
            raise ValueError(f"set {sid}: min Fbar_l = {worst:.6g} <= 0")
    return out


def ext_config_key(pt: SweepPoint) -> tuple:
    """Distinct-configuration key (``ext_key`` without the realization index)."""
    return pt.ext_key[:-1]


def ext_config_id(pt: SweepPoint) -> str:
    """Short string id of a configuration, for the cost-probe JSON."""
    tag = (f"zE{float(pt.z_E):.2f}_Fp{float(pt.fbar_peak):.2f}"
           if pt.field == "prominence" else f"x{pt.x:+d}")
    return (f"{pt.ext_set}_N{pt.N}_sw{pt.sigma_w:.2f}_ell{pt.ell:.2f}"
            f"_m{pt.m_mg:.2f}mg_{tag}")


def ext_cost_weight(pt: SweepPoint, cost_means: dict | None = None,
                    probe: dict | None = None) -> float:
    """Shard weight for an ext point: ``cost_weight(N)`` x expected flight time.

    Runs stop when the spider exits, so cost scales with the flight duration,
    not with ``t_end``. ``probe`` (``results/ext/<SET>/cost_probe.json``, keyed
    by :func:`ext_config_id`) supplies the measured mean exit time when it
    exists; until then ``t_end / SWEEP_T_END`` is the placeholder.
    """
    t_end = float(pt.t_end) if pt.t_end is not None else float(SWEEP_T_END)
    scale = t_end / float(SWEEP_T_END)
    if probe:
        rec = probe.get(ext_config_id(pt))
        if isinstance(rec, dict):
            mean_exit = rec.get("mean_exit_time")
            if mean_exit is not None and float(mean_exit) > 0.0:
                scale = float(mean_exit) / float(SWEEP_T_END)
    return cost_weight(pt.N, cost_means) * scale


# ---------------------------------------------------------------------------
# Extension-set predictions (pure functions; no simulation)
# ---------------------------------------------------------------------------
def P_eq15(x: float, a: float = EXT_PRED_A, p0: float = EXT_PRED_P0) -> float:
    """Eq. (15): P = (exp(-a x p0) - 1) / (exp(-a x) - 1), with P -> p0 at x = 0.

    This is Eq. (eq:Pdd) rewritten in grid units, with the effective
    diffusivity ``K_eff = sigma_w ell / a`` and effective release height
    ``p0 h`` fitted on the tracer study (a = 4.2, p0 = 0.34).
    """
    ax = float(a) * float(x)
    if abs(ax) < 1e-12:
        return float(p0)
    return (math.exp(-ax * float(p0)) - 1.0) / (math.exp(-ax) - 1.0)


def p0_from_ell(ell: float, z0: float = SWEEP_Z0, h: float = SWEEP_H,
                d_factor: float = EXT_D_FACTOR) -> float:
    """p0(ell) = (z0 + d)/(h + 2 d) with d = d_factor * ell.

    A finite eddy cannot resolve the absorbing walls sharper than its own size,
    so both barriers are pushed out by ``d``; this is the set-A variant of the
    fitted constant ``p0``.
    """
    d = float(d_factor) * float(ell)
    return (float(z0) + d) / (float(h) + 2.0 * d)


def prominence_E(z: float, z_E: float, E_far: float = EXT_E_FAR,
                 E_peak: float = SWEEP_E, z_ref: float | None = None) -> float:
    """``ProminenceField.E`` without building a field object."""
    if z_ref is None:
        z_ref = SWEEP_Z0 + 0.5
    return E_far + (E_peak - E_far) * math.exp(
        -max(float(z) - float(z_ref), 0.0) / float(z_E))


def prominence_z_star(z_E: float, fbar_peak: float, L: float = 0.5,
                      E_far: float = EXT_E_FAR, E_peak: float = SWEEP_E,
                      z_ref: float | None = None) -> float:
    """Spider height where ``fbar_peak * E(z + L) / E_peak = 1`` (drift zero).

    NaN when the prominence never decays that far, i.e.
    ``E_peak / fbar_peak < E_far``.
    """
    if z_ref is None:
        z_ref = SWEEP_Z0 + L
    target = float(E_peak) / float(fbar_peak)
    ratio = (target - float(E_far)) / (float(E_peak) - float(E_far))
    if ratio <= 0.0 or ratio > 1.0:
        return float("nan")
    return float(z_ref) - float(L) - float(z_E) * math.log(ratio)


def prominence_prediction(z_E: float, fbar_peak: float, *, N: int = EXT_C_N,
                          m: float = SWEEP_M_KG, sigma_w: float = EXT_C_SIGMA_W,
                          ell: float = EXT_C_ELL, L: float = 0.5,
                          z0: float = SWEEP_Z0, h: float = SWEEP_H,
                          a: float = EXT_PRED_A, E_far: float = EXT_E_FAR,
                          E_peak: float = SWEEP_E,
                          n_grid: int = EXT_PRED_N_GRID) -> dict:
    """Drift-diffusion rise probability in a height-dependent drift.

        P = int_0^z0 phi dz / int_0^h phi dz,
        phi(z) = exp(-int_0^z U0(z')/K dz'),  K = sigma_w ell / a,
        U0(z) = w_s (fbar_peak E(z + L) / E_peak - 1),

    i.e. Eq. (eq:Pdd) generalized to a non-constant drift. ``U0`` is evaluated
    at the tip height ``z + L``, where the charge sits. Returns
    ``{"P_pred", "z_star", "w_s", "K"}``.
    """
    w_s = settling_speed(Params(N=int(N), N_t=100, L=L, m=float(m)))
    K = eddy_diffusivity(sigma_w, ell) / float(a)
    z = np.linspace(0.0, float(h), int(n_grid))
    E_tip = np.array([prominence_E(zz + L, z_E, E_far=E_far, E_peak=E_peak,
                                   z_ref=z0 + L) for zz in z])
    U0 = w_s * (float(fbar_peak) * E_tip / float(E_peak) - 1.0)
    # cumulative trapezoid of U0/K, then phi = exp(-I) shifted so that phi <= 1
    integ = U0 / K
    dz = np.diff(z)
    I = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * dz)])
    phi = np.exp(-(I - I.min()))  # constant shift cancels in the ratio
    Phi = np.concatenate([[0.0], np.cumsum(0.5 * (phi[1:] + phi[:-1]) * dz)])
    P = float(np.interp(float(z0), z, Phi) / Phi[-1])
    return {
        "P_pred": P,
        "z_star": prominence_z_star(z_E, fbar_peak, L=L, E_far=E_far,
                                    E_peak=E_peak, z_ref=z0 + L),
        "w_s": float(w_s),
        "K": float(K),
    }


def load_b0_config(path=None) -> dict:
    """Read ``results/b0_config.json`` (T3 ``dt_max`` / factor). Empty if absent."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / "results" / "b0_config.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def load_dt_max(path=None) -> float:
    """``dt_max`` chosen by B0/T3, else the Stage B default 0.01."""
    cfg = load_b0_config(path)
    if "dt_max" in cfg:
        return float(cfg["dt_max"])
    return float(SWEEP_DT_MAX)


def cost_weight(N: int, cost_means: dict | None = None) -> float:
    """Relative per-run cost weight for shard balancing."""
    if cost_means:
        cm = {int(k): float(v) for k, v in cost_means.items()}
        if N in cm:
            return cm[N]
    return SWEEP_COST_WEIGHTS.get(int(N), float(N) * 1000.0)


def shard_assignment(points: list[SweepPoint], num_shards: int,
                     cost_means: dict | None = None,
                     weights: list[float] | None = None) -> list[int]:
    """Deterministic LPT (longest-processing-time) balanced shard index per point.

    Depends only on the (ordered) point list, ``num_shards`` and the cost
    weights, so every VM derives the same assignment and resume is stable.
    ``weights`` optionally overrides ``cost_weight(N)`` per point (the ext sets
    scale it by the expected flight duration, see :func:`ext_cost_weight`).
    """
    if num_shards <= 1:
        return [0] * len(points)
    if weights is None:
        w = [cost_weight(pt.N, cost_means) for pt in points]
    else:
        if len(weights) != len(points):
            raise ValueError("weights must have one entry per point")
        w = [float(v) for v in weights]
    load = [0.0] * num_shards
    assign = [0] * len(points)
    order = sorted(range(len(points)), key=lambda j: w[j], reverse=True)
    for j in order:
        s = min(range(num_shards), key=lambda k: load[k])
        assign[j] = s
        load[s] += w[j]
    return assign


def sweep_params(pt: SweepPoint, N_t: int = SWEEP_N_T, t_end: float = SWEEP_T_END,
                 output_dt: float = SWEEP_OUTPUT_DT,
                 dt_max: float = SWEEP_DT_MAX,
                 clamp_relax_time: float | None = None) -> Params:
    """Params for one Stage B realization (clamped release into turbulence).

    ``clamp_relax_time`` is optional: when set (>0), phase 1 holds the spider
    for that fixed still-air duration instead of the default steady-window stop.
    Default ``None`` preserves commit 507637e clamp-to-steady behaviour.

    Extension points override ``ell``, ``m``, ``t_end`` and the field model;
    with default ``SweepPoint`` fields the result is the production ``Params``.
    """
    fbar = pt.Fbar_l
    kw = dict(
        N=pt.N, N_t=N_t, L=0.5, m=pt.m_kg, Q_s=0.0, charge_model="tip",
        field_model="constant", E_constant=SWEEP_E,
        flow_model="kinematic",
        sigma_w=pt.sigma_w, ell=pt.ell, U_h=SWEEP_U_H,
        turb_N_k=SWEEP_N_K, turb_seed=pt.seed, turb_renormalize=True,
        z0=SWEEP_Z0, h=SWEEP_H,
        t_end=(t_end if pt.t_end is None else float(pt.t_end)),
        release_mode="clamped",
        use_alg2_stopping=True, stop_on_steady=False,
        adaptive_dt=True, dt0=1e-4, dt_max=dt_max, output_dt=output_dt,
        delta=1e-6, t_w=0.05,
        clamp_relax_time=clamp_relax_time,
    )
    if pt.field == "prominence":
        # z_ref=None -> z0 + L, so E(tip) = E_peak = SWEEP_E at release and the
        # charge below still gives Fbar_l = fbar_peak there.
        kw.update(field_model="prominence", E_far=EXT_E_FAR, E_peak=SWEEP_E,
                  z_E=float(pt.z_E), z_ref=None)
    P = Params(**kw)
    P.Q_t = charge_for_lift_ratio(P, SWEEP_E, fbar)
    return P


def _subsample_indices(t: np.ndarray, dt: float) -> np.ndarray:
    """Frame indices closest to multiples of ``dt`` (for snapshot subsampling)."""
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return np.array([], dtype=int)
    out: list[int] = []
    target = 0.0
    tmax = float(t[-1])
    while target <= tmax + 1e-9:
        j = int(np.searchsorted(t, target - 1e-12))
        if j >= t.size:
            j = t.size - 1
        if not out or out[-1] != j:
            out.append(j)
        target += dt
    if out[-1] != t.size - 1:
        out.append(t.size - 1)
    return np.asarray(out, dtype=int)


def _trajectory_observables(P: Params, traj) -> dict:
    """Time averages of R/L and theta_L after release; min d_min over the run.

    Vectorized over frames (same numerics as the per-frame loop for N>=1).
    """
    topo = Topology(P)
    X = np.asarray(traj.x, dtype=float)
    if X.ndim != 3 or X.shape[0] == 0:
        return {
            "R_over_L_mean": float("nan"),
            "R_over_L_std": float("nan"),
            "theta_L_mean": float("nan"),
            "dmin_min_um": float("nan"),
        }
    tips = np.asarray(topo.tip_nodes, dtype=int)
    axis_xy = X[:, 0, :2]
    tip_xy = X[:, tips, :2]
    R = np.linalg.norm(tip_xy - axis_xy[:, None, :], axis=-1).mean(axis=1) / P.L

    th = np.empty(X.shape[0], dtype=float)
    for k in range(X.shape[0]):
        th[k] = observables.tip_angle(topo, X[k])

    if topo.N < 2:
        dmin_um = float("nan")
    else:
        dmin = np.full(X.shape[0], np.inf)
        for ja in range(topo.N):
            na = np.asarray(topo.thread_nodes[ja][2:], dtype=int)
            if na.size == 0:
                continue
            for jb in range(ja + 1, topo.N):
                nb = np.asarray(topo.thread_nodes[jb][2:], dtype=int)
                if nb.size == 0:
                    continue
                A = X[:, na, :]
                B = X[:, nb, :]
                d = np.linalg.norm(A[:, :, None, :] - B[:, None, :, :], axis=-1)
                dmin = np.minimum(dmin, d.reshape(X.shape[0], -1).min(axis=1))
        finite = dmin[np.isfinite(dmin)]
        dmin_um = float(np.min(finite) * 1e6) if finite.size else float("nan")
    return {
        "R_over_L_mean": float(np.mean(R)),
        "R_over_L_std": float(np.std(R)),
        "theta_L_mean": float(np.mean(th)),
        "dmin_min_um": dmin_um,
    }


def _parse_solver_fail(msg: str) -> tuple[float | None, float | None]:
    import re

    t_fail = dt_fail = None
    m = re.search(r"at t=([\d.eE+-]+)", msg)
    if m:
        t_fail = float(m.group(1))
    m = re.search(r"dt=([\d.eE+-]+)", msg)
    if m:
        dt_fail = float(m.group(1))
    return t_fail, dt_fail


def _spec_float(spec: dict, key: str) -> float | None:
    """Optional float spec entry; '' / None / False all mean "not set"."""
    val = spec.get(key, None)
    return float(val) if val not in (None, "", False) else None


def sweep_point_from_spec(spec: dict) -> SweepPoint:
    """Build a :class:`SweepPoint` from a worker spec dict.

    Extension keys (``ell``, ``m_kg``, ``field``, ``z_E``, ``fbar_peak``,
    ``t_end_pt``, ``seed_tag``, ``ext_set``) are optional and default to the
    production values, so existing specs produce exactly today's point.
    """
    return SweepPoint(
        N=int(spec["N"]), sigma_w=float(spec["sigma_w"]),
        x=int(spec["x"]), i=int(spec["i"]),
        split=str(spec.get("split", "main")),
        ell=float(spec.get("ell", SWEEP_ELL)),
        m_kg=float(spec.get("m_kg", SWEEP_M_KG)),
        field=str(spec.get("field", "constant") or "constant"),
        z_E=_spec_float(spec, "z_E"),
        fbar_peak=_spec_float(spec, "fbar_peak"),
        t_end=_spec_float(spec, "t_end_pt"),
        seed_tag=str(spec.get("seed_tag", "") or ""),
        ext_set=str(spec.get("ext_set", "") or ""),
    )


def ext_h5_name(pt: SweepPoint) -> str:
    """HDF5 file name for an extension realization (see ``_H5_NAME_EXT``)."""
    return f"{ext_config_id(pt)}_i{pt.i:04d}.h5"


def ext_row_extras(pt: SweepPoint, P: Params, t_end: float,
                   tracer: dict | None) -> dict:
    """The extra ``sweep.csv`` columns written for extension rows only."""
    w_s = settling_speed(P)
    return {
        "ext_set": pt.ext_set,
        "m_mg": pt.m_mg,
        "field": pt.field,
        "z_E": "" if pt.z_E is None else float(pt.z_E),
        "Fbar_peak": "" if pt.fbar_peak is None else float(pt.fbar_peak),
        "t_end": float(t_end),
        "w_s": float(w_s),
        "t_s": float(w_s) / P.g,
        "tracer_outcome": (tracer or {}).get("outcome", ""),
        "tracer_exit_time": (tracer or {}).get("exit_time", ""),
    }


def run_paired_tracer(pt: SweepPoint, P: Params, t_end: float,
                      dt: float = 1e-3) -> dict:
    """Massless tracer in the bundle's own KS field, with the bundle's drift.

    The field is rebuilt from ``P`` with the spec'd KS arguments and checked
    against the flow the integrator used (``modes_equal``). The imposed drift is
    the quasi-steady ``U0 = w_s (Fbar_l - 1)``, evaluated at the tip height
    ``z + L`` for the prominence field.
    """
    from .fields import KinematicSimulation, make_field, make_flow
    from .tracers import paired_tracer

    ks = KinematicSimulation(
        sigma=P.sigma_w, ell=P.ell, U_h=P.U_h, N_k=P.turb_N_k,
        seed=P.turb_seed, L=P.L, N_t=P.N_t, lambda_=P.turb_lambda,
        renormalize=True, mesh_limited=False,
    )
    bundle_flow = make_flow(P)
    assert ks.modes_equal(bundle_flow), (
        "paired tracer field differs from the bundle field "
        f"(seed={P.turb_seed}, sigma_w={P.sigma_w}, ell={P.ell})"
    )
    w_s = settling_speed(P)
    if pt.field == "prominence":
        field = make_field(P)
        fbar_peak = float(pt.fbar_peak)

        def U0_of_z(z: float) -> float:
            return w_s * (fbar_peak * field.E(z + P.L) / SWEEP_E - 1.0)
    else:
        U0_const = w_s * (pt.Fbar_l - 1.0)

        def U0_of_z(z: float) -> float:
            return U0_const

    return paired_tracer(ks, U0_of_z, z0=SWEEP_Z0, h=SWEEP_H, t_end=t_end,
                         dt=dt)


def run_sweep_job(spec: dict) -> dict:
    """Pickable worker: run one realization and return a sweep.csv row dict.

    ``spec`` keys: N, sigma_w, x, i, N_t, t_end, output_dt, write_hdf5,
    hdf5_dir, snapshot (bool), snapshot_dir. Optional extension keys (see
    :func:`sweep_point_from_spec`) plus ``paired_tracer`` (bool).
    """
    pt = sweep_point_from_spec(spec)
    N_t = int(spec.get("N_t", SWEEP_N_T))
    t_end = float(spec.get("t_end", SWEEP_T_END))
    output_dt = float(spec.get("output_dt", SWEEP_OUTPUT_DT))
    dt_max = float(spec.get("dt_max", SWEEP_DT_MAX))
    crt = spec.get("clamp_relax_time", None)
    clamp_relax_time = float(crt) if crt not in (None, "", False) else None
    P = sweep_params(pt, N_t=N_t, t_end=t_end, output_dt=output_dt, dt_max=dt_max,
                     clamp_relax_time=clamp_relax_time)

    t0 = time.perf_counter()
    traj = None
    fail_msg = ""
    try:
        traj = simulate(P)
    except Exception as exc:
        fail_msg = f"{type(exc).__name__}: {exc}"
        t_fail, dt_fail = _parse_solver_fail(fail_msg)
        wall = time.perf_counter() - t0
        hdf5_path = ""
        if spec.get("write_hdf5"):
            from pathlib import Path
            from .io_hdf5 import write_ml_hdf5_solver_fail

            out_dir = Path(spec["hdf5_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            h5 = out_dir / (
                ext_h5_name(pt) if pt.ext_set else
                f"N{pt.N}_sw{pt.sigma_w:.2f}_x{pt.x:+d}_i{pt.i:04d}.h5"
            )
            write_ml_hdf5_solver_fail(
                str(h5), P, t_fail=t_fail, dt_fail=dt_fail, message=fail_msg,
            )
            hdf5_path = str(h5)
        fail_row = {
            "N": pt.N,
            "N_t": N_t,
            "sigma_w": pt.sigma_w,
            "ell": pt.ell,
            "x": pt.x,
            "Fbar_l": pt.Fbar_l,
            "q_nC": P.Q_t * 1e9,
            "seed": pt.seed,
            "split": pt.split,
            "outcome": "solver_fail",
            "exit_time": float(t_fail) if t_fail is not None else float("nan"),
            "R_over_L_mean": float("nan"),
            "R_over_L_std": float("nan"),
            "theta_L_mean": float("nan"),
            "dmin_min_um": float("nan"),
            "entangled": False,
            "newton_failures": -1,
            "wall_time_s": wall,
            "hdf5_path": hdf5_path,
            "i": pt.i,
            "renorm_factor": float(P.turb.get("renorm_factor", 1.0)),
            "solver_fail_t": t_fail,
            "solver_fail_dt": dt_fail,
            "solver_fail_message": fail_msg,
        }
        if pt.ext_set:
            fail_row.update(ext_row_extras(pt, P, P.t_end, None))
            if pt.ext_set == "C":
                fail_row["x"] = ""
        return fail_row
    wall = time.perf_counter() - t0

    obs = _trajectory_observables(P, traj)
    diag = traj.outcome.get("diag", {})
    status = traj.outcome.get("status", "timeout")
    exit_time = traj.outcome.get("exit_time")
    if exit_time is None:
        exit_time = float(traj.t[-1])
    topo = Topology(P)
    R_release = float(observables.tip_radius(topo, traj.x[0]) / P.L)

    from .io_hdf5 import git_provenance
    prov = git_provenance()

    row = {
        "N": pt.N,
        "N_t": N_t,
        "sigma_w": pt.sigma_w,
        "ell": pt.ell,
        "x": pt.x,
        "Fbar_l": pt.Fbar_l,
        "q_nC": P.Q_t * 1e9,
        "seed": pt.seed,
        "split": pt.split,
        "outcome": status,
        "exit_time": float(exit_time),
        "R_over_L_release": R_release,
        "R_over_L_mean": obs["R_over_L_mean"],
        "R_over_L_std": obs["R_over_L_std"],
        "theta_L_mean": obs["theta_L_mean"],
        "dmin_min_um": obs["dmin_min_um"],
        "entangled": bool(traj.outcome.get("entangled", False)),
        "newton_failures": int(diag.get("newton_failures", 0)),
        "wall_time_s": wall,
        "hdf5_path": "",
        "git_commit": prov["commit"],
        "git_dirty": bool(prov["dirty"]),
        "clamp_relax_time": clamp_relax_time if clamp_relax_time else "",
        "phase1_t_exit": traj.outcome.get("phase1_t_exit", ""),
        # extras (not in the B3 sweep.csv header, kept for callers/aggregation)
        "i": pt.i,
        "renorm_factor": float(P.turb.get("renorm_factor", 1.0)),
    }

    if pt.ext_set:
        tracer = (run_paired_tracer(pt, P, P.t_end)
                  if spec.get("paired_tracer") else None)
        row.update(ext_row_extras(pt, P, P.t_end, tracer))
        if pt.ext_set == "C":
            row["x"] = ""  # x is not a knob for the prominence set

    # Air velocity at the recorded node positions (same field / seed), reused by
    # both the ML HDF5 (/u_air) and the snapshot subsample.
    u_air = None
    if spec.get("write_hdf5") or spec.get("snapshot"):
        from .fields import make_flow
        flow = make_flow(P)
        u_air = np.stack([flow.u(traj.x[k], float(traj.t[k]))
                          for k in range(len(traj.t))])

    if spec.get("write_hdf5"):
        from pathlib import Path
        from .io_hdf5 import write_ml_hdf5
        out_dir = Path(spec["hdf5_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / (
            ext_h5_name(pt) if pt.ext_set else
            f"N{pt.N}_sw{pt.sigma_w:.2f}_x{pt.x:+d}_i{pt.i:04d}.h5"
        )
        write_ml_hdf5(str(path), P, traj, u_air=u_air, float32=True)
        row["hdf5_path"] = str(path)
        row["hdf5_bytes"] = path.stat().st_size

    if spec.get("snapshot"):
        from pathlib import Path
        out_dir = Path(spec["snapshot_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = _subsample_indices(traj.t, SWEEP_SNAPSHOT_DT)
        path = out_dir / f"N{pt.N}_sw{pt.sigma_w:.2f}_x{pt.x:+d}_seed{pt.seed}.npz"
        np.savez_compressed(
            path,
            t=traj.t[idx], positions=traj.x[idx], u=u_air[idx],
            N=pt.N, sigma_w=pt.sigma_w, x_grid=pt.x, seed=pt.seed, i=pt.i,
            Fbar_l=pt.Fbar_l, outcome=np.array(status),
        )
        row["snapshot_path"] = str(path)

    return row


def aggregate_phase(rows: list[dict]) -> list[dict]:
    """Build tab_phase.csv rows from completed sweep.csv rows."""
    from collections import defaultdict
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (int(r["N"]), float(r["sigma_w"]), int(r["x"]))
        groups[key].append(r)

    out = []
    for (N, sigma_w, x), grp in sorted(groups.items()):
        fbar = float(grp[0]["Fbar_l"])
        n_up = sum(1 for r in grp if r["outcome"] == "rise")
        n_down = sum(1 for r in grp if r["outcome"] == "fall")
        n_timeout = sum(1 for r in grp if r["outcome"] == "timeout")
        M = len(grp)
        n_decided = n_up + n_down
        P, P_lo, P_hi = wilson_ci(n_up, n_decided)
        P_base = Params(N=N, N_t=100, L=0.5, m=SWEEP_M_KG)
        w_s = settling_speed(P_base)
        U0 = w_s * (fbar - 1.0)
        K = eddy_diffusivity(sigma_w)
        mean_exit = float(np.mean([float(r["exit_time"]) for r in grp]))
        out.append({
            "N": N,
            "sigma_w": sigma_w,
            "x": x,
            "Fbar_l": fbar,
            "M": M,
            "n_up": n_up,
            "n_down": n_down,
            "n_timeout": n_timeout,
            "P": P,
            "P_lo": P_lo,
            "P_hi": P_hi,
            "P_dd": P_dd(U0, K),
            "mean_exit_time": mean_exit,
        })
    return out


def mcnemar_exact_p(n_bt: int, n_tb: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts.

    Under H0 each discordant pair is a fair coin flip, so
    ``p = 2 P(X <= min(b, c))`` with ``X ~ Bin(b + c, 1/2)``, clipped at 1.
    Returns 1.0 when there are no discordant pairs.
    """
    b, c = int(n_bt), int(n_tb)
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    else:  # keep the factorials out of float range for absurd M
        ln2 = math.log(2.0)
        tail = math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1)
                                  - math.lgamma(n - j + 1) - n * ln2)
                         for j in range(k + 1))
    return min(1.0, 2.0 * float(tail))


def _num(val, default=float("nan")) -> float:
    """CSV-or-native numeric read; '' / None / unparseable -> ``default``."""
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _opt(val):
    """Optional grid value: '' / None stay ``None``, anything else -> float."""
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val):
    f = _opt(val)
    return None if f is None else int(f)


def _mixed_sort_key(key: tuple) -> tuple:
    """Sort key tolerating None / str / number in the same tuple position."""
    out = []
    for v in key:
        if v is None:
            out.append((0, 0.0, ""))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((1, float(v), ""))
        else:
            out.append((2, 0.0, str(v)))
    return tuple(out)


# results/ext/<SET>/sweep.csv columns: the B3 header, the realization index and
# the ext-only columns from ``ext_row_extras``.
EXT_SWEEP_HEADER = [
    "N", "N_t", "sigma_w", "ell", "x", "Fbar_l", "q_nC", "seed", "split",
    "outcome", "exit_time", "R_over_L_mean", "R_over_L_std", "theta_L_mean",
    "dmin_min_um", "entangled", "newton_failures", "wall_time_s", "hdf5_path",
    "i", "ext_set", "m_mg", "field", "z_E", "Fbar_peak", "t_end", "w_s", "t_s",
    "tracer_outcome", "tracer_exit_time",
]

# tab_ext.csv column order (shared by stage_b.py and merge_sweep_shards.py)
EXT_TAB_HEADER = [
    "ext_set", "N", "sigma_w", "ell", "m_mg", "field", "z_E", "Fbar_peak",
    "x", "Fbar_l", "M", "n_up", "n_down", "n_timeout",
    "P", "P_lo", "P_hi",
    "n_up_t", "n_down_t", "n_timeout_t", "Pt", "Pt_lo", "Pt_hi",
    "n_pairs", "n_pairs_discordant_bt", "n_pairs_discordant_tb", "p_mcnemar",
    "mean_exit_time", "timeout_frac", "P_pred", "P_pred_p0ell", "z_star",
    "P_1mg", "p_mcnemar_vs_1mg",
]


def load_main_sweep_rows(path=None) -> list[dict]:
    """Rows of ``results/sweep.csv`` (the 1 mg main sweep); [] when absent."""
    import csv

    p = Path(path) if path else (Path(__file__).resolve().parents[1]
                                 / "results" / "sweep.csv")
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _pair_key(r: dict) -> tuple:
    """(N, sigma_w, x, seed): identifies one realization across sweeps."""
    return (int(_num(r.get("N"), -1)), _num(r.get("sigma_w")),
            _opt_int(r.get("x")), int(_num(r.get("seed"), -1)))


def ext_point_from_row(r: dict) -> SweepPoint:
    """Rebuild the extension point described by one ext sweep.csv row."""
    ext_set = str(r.get("ext_set", "") or "")
    x = _opt_int(r.get("x"))
    return SweepPoint(
        N=int(_num(r["N"])),
        sigma_w=_num(r["sigma_w"]),
        x=0 if x is None else x,     # set C writes x as "" (unused there)
        i=int(_num(r.get("i"), 0)),
        split=str(r.get("split", "main") or "main"),
        ell=_num(r.get("ell"), SWEEP_ELL),
        m_kg=_num(r["m_mg"]) * 1e-6,
        field=str(r.get("field", "constant") or "constant"),
        z_E=_opt(r.get("z_E")),
        fbar_peak=_opt(r.get("Fbar_peak")),
        t_end=_opt(r.get("t_end")),
        # B reuses the main-sweep seeds (empty tag); A and C are tagged.
        seed_tag="" if ext_set == "B" else ext_set,
        ext_set=ext_set,
    )


def ext_row_key(r: dict) -> tuple:
    """``SweepPoint.ext_key`` for one ext sweep.csv row (resume / dedup).

    ``i`` comes from the CSV column; on a row without it, ``i`` is recovered by
    inverting the seed, as the main sweep does.
    """
    from dataclasses import replace

    pt = ext_point_from_row(r)
    if r.get("i") not in ("", None):
        return pt.ext_key
    seed = int(_num(r["seed"], -1))
    for i in range(EXT_A_M_CORE + 8):
        cand = replace(pt, i=i)
        if cand.seed == seed:
            return cand.ext_key
    return pt.ext_key[:-1] + (seed,)


def aggregate_ext(rows: list[dict], main_rows: list[dict] | None = None,
                  main_sweep_path=None) -> list[dict]:
    """Build tab_ext.csv rows from completed extension sweep.csv rows.

    Groups by ``(ext_set, N, sigma_w, ell, m_mg, field, z_E, Fbar_peak, x)``
    and reports, per group: the bundle outcome counts with a Wilson CI on the
    decided runs, the same for the paired tracer, the exact two-sided McNemar
    test on pairs where both are decided, mean exit time, timeout fraction and
    the analytic prediction (Eq. (15) for A/B, the drift-diffusion integral for
    C). Set B additionally pairs against the main-sweep 1 mg run with the same
    ``(x, i)`` -- the same seed, hence the same KS field -- when
    ``results/sweep.csv`` is available (pass ``main_rows=[]`` to skip).
    """
    from collections import defaultdict

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (
            str(r.get("ext_set", "") or ""),
            int(_num(r.get("N"), -1)),
            _num(r.get("sigma_w")),
            _num(r.get("ell"), SWEEP_ELL),
            _num(r.get("m_mg"), SWEEP_M_KG * 1e6),
            str(r.get("field", "constant") or "constant"),
            _opt(r.get("z_E")),
            _opt(r.get("Fbar_peak")),
            _opt_int(r.get("x")),
        )
        groups[key].append(r)

    if main_rows is None:
        want_main = any(k[0] == "B" for k in groups)
        main_rows = load_main_sweep_rows(main_sweep_path) if want_main else []
    main_outcome = {_pair_key(r): str(r.get("outcome", "")) for r in main_rows}

    out = []
    for key in sorted(groups, key=_mixed_sort_key):
        (ext_set, N, sigma_w, ell, m_mg, field, z_E, fbar_peak, x) = key
        grp = groups[key]
        M = len(grp)
        oc = [str(r.get("outcome", "")) for r in grp]
        oct_ = [str(r.get("tracer_outcome", "") or "") for r in grp]
        n_up = sum(1 for o in oc if o == "rise")
        n_down = sum(1 for o in oc if o == "fall")
        n_timeout = sum(1 for o in oc if o == "timeout")
        P, P_lo, P_hi = wilson_ci(n_up, n_up + n_down)
        n_up_t = sum(1 for o in oct_ if o == "rise")
        n_down_t = sum(1 for o in oct_ if o == "fall")
        n_timeout_t = sum(1 for o in oct_ if o == "timeout")
        Pt, Pt_lo, Pt_hi = wilson_ci(n_up_t, n_up_t + n_down_t)

        decided = {"rise", "fall"}
        pairs = [(a, b) for a, b in zip(oc, oct_)
                 if a in decided and b in decided]
        n_bt = sum(1 for a, b in pairs if a == "rise" and b == "fall")
        n_tb = sum(1 for a, b in pairs if a == "fall" and b == "rise")

        exit_times = [_num(r.get("exit_time")) for r in grp]
        finite = [v for v in exit_times if not math.isnan(v)]
        mean_exit = float(np.mean(finite)) if finite else float("nan")

        rec = {
            "ext_set": ext_set, "N": N, "sigma_w": sigma_w, "ell": ell,
            "m_mg": m_mg, "field": field,
            "z_E": "" if z_E is None else z_E,
            "Fbar_peak": "" if fbar_peak is None else fbar_peak,
            "x": "" if x is None else x,
            "Fbar_l": _num(grp[0].get("Fbar_l")),
            "M": M, "n_up": n_up, "n_down": n_down, "n_timeout": n_timeout,
            "P": P, "P_lo": P_lo, "P_hi": P_hi,
            "n_up_t": n_up_t, "n_down_t": n_down_t, "n_timeout_t": n_timeout_t,
            "Pt": Pt, "Pt_lo": Pt_lo, "Pt_hi": Pt_hi,
            "n_pairs": len(pairs),
            "n_pairs_discordant_bt": n_bt,
            "n_pairs_discordant_tb": n_tb,
            "p_mcnemar": mcnemar_exact_p(n_bt, n_tb),
            "mean_exit_time": mean_exit,
            "timeout_frac": (n_timeout / M) if M else float("nan"),
            "P_pred": float("nan"), "P_pred_p0ell": "", "z_star": "",
            "P_1mg": "", "p_mcnemar_vs_1mg": "",
        }

        if field == "prominence":
            pred = prominence_prediction(
                float(z_E), float(fbar_peak), N=N, m=m_mg * 1e-6,
                sigma_w=sigma_w, ell=ell)
            rec["P_pred"] = pred["P_pred"]
            rec["z_star"] = pred["z_star"]
        else:
            rec["P_pred"] = P_eq15(0.0 if x is None else float(x))
            if ext_set == "A":
                rec["P_pred_p0ell"] = P_eq15(
                    0.0 if x is None else float(x), p0=p0_from_ell(ell))

        if ext_set == "B" and main_outcome:
            paired = []
            for r in grp:
                ref = main_outcome.get(_pair_key(r))
                if ref is None:
                    continue
                own = str(r.get("outcome", ""))
                if own in decided and ref in decided:
                    paired.append((own, ref))
            if paired:
                n_ref_up = sum(1 for _, ref in paired if ref == "rise")
                b = sum(1 for own, ref in paired
                        if own == "rise" and ref == "fall")
                c = sum(1 for own, ref in paired
                        if own == "fall" and ref == "rise")
                rec["P_1mg"] = n_ref_up / len(paired)
                rec["p_mcnemar_vs_1mg"] = mcnemar_exact_p(b, c)
        out.append(rec)
    return out


_H5_NAME = re.compile(
    r"^N(?P<N>\d+)_sw(?P<sw>[\d.]+)_x(?P<x>[+-]?\d+)_i(?P<i>\d+)\.h5$"
)

# Extension-set names, e.g. A_N4_sw0.30_ell0.25_m1.00mg_x+1_i0007.h5 and
# C_N4_sw0.30_ell1.00_m1.00mg_zE2.00_Fp1.50_i0199.h5 (see ``ext_h5_name``).
_H5_NAME_EXT = re.compile(
    r"^(?P<set>[ABC])_N(?P<N>\d+)_sw(?P<sw>[\d.]+)_ell(?P<ell>[\d.]+)"
    r"_m(?P<m_mg>[\d.]+)mg_"
    r"(?:x(?P<x>[+-]\d+)|zE(?P<z_E>[\d.]+)_Fp(?P<fbar_peak>[\d.]+))"
    r"_i(?P<i>\d+)\.h5$"
)


def production_point_lookup() -> dict[tuple, SweepPoint]:
    return {(p.N, p.sigma_w, p.x, p.i): p for p in iter_production_points()}


def sweep_row_from_hdf5(path: Path | str, *, pt: SweepPoint | None = None) -> dict:
    """Rebuild one ``sweep.csv`` row from an ML HDF5 file (source of truth)."""
    import h5py
    from .integrator import Trajectory

    path = Path(path)
    m = _H5_NAME.match(path.name)
    if m is None:
        raise ValueError(f"unexpected HDF5 name: {path.name}")
    N = int(m.group("N"))
    sigma_w = float(m.group("sw"))
    x = int(m.group("x"))
    i = int(m.group("i"))
    if pt is None:
        pt = production_point_lookup().get((N, sigma_w, x, i))
        if pt is None:
            pt = SweepPoint(N=N, sigma_w=sigma_w, x=x, i=i)

    with h5py.File(path, "r") as f:
        N_t = int(f["params"].attrs.get("N_t", SWEEP_N_T))
        q_t = float(f["params"].attrs.get("Q_t", 0.0))
        t = np.asarray(f["t"][:], dtype=float)
        xtr = np.asarray(f["x"][:], dtype=float)
        vtr = np.asarray(f["v"][:], dtype=float)
        twist = np.asarray(f["twist"][:], dtype=float)
        charge = np.asarray(f["charge"][:], dtype=float)
        edges = np.asarray(f["topology/edges"][:])
        thread_id = np.asarray(f["topology/thread_id"][:])
        oc = f["outcome"]
        status = str(oc.attrs.get("status", "timeout"))
        exit_time = oc.attrs.get("exit_time", -1.0)
        if exit_time is not None and float(exit_time) < 0:
            exit_time = float(t[-1]) if t.size else float("nan")
        else:
            exit_time = float(exit_time)
        entangled = bool(oc.attrs.get("entangled", False))
        nf = int(oc.attrs.get("newton_failures", 0))

    traj = Trajectory(
        t=t, x=xtr, v=vtr, theta=twist,
        edges=edges, thread_id=thread_id, q_node=charge,
        outcome={"status": status, "exit_time": exit_time, "entangled": entangled,
                 "diag": {"newton_failures": nf}},
    )
    P = sweep_params(pt, N_t=N_t)
    obs = _trajectory_observables(P, traj)
    valid = pt.Fbar_l > 0.0
    return {
        "N": pt.N,
        "N_t": N_t,
        "sigma_w": pt.sigma_w,
        "ell": SWEEP_ELL,
        "x": pt.x,
        "Fbar_l": pt.Fbar_l,
        "q_nC": q_t * 1e9,
        "seed": pt.seed,
        "split": pt.split,
        "outcome": status,
        "exit_time": exit_time,
        "R_over_L_mean": obs["R_over_L_mean"],
        "R_over_L_std": obs["R_over_L_std"],
        "theta_L_mean": obs["theta_L_mean"],
        "dmin_min_um": obs["dmin_min_um"],
        "entangled": entangled,
        "newton_failures": nf,
        "wall_time_s": "",
        "hdf5_path": str(path.resolve()),
        "valid": valid,
        "i": pt.i,
    }


def is_snapshot_point(pt: SweepPoint) -> bool:
    """Fig. fig:snapshot: N=4, sigma_w=0.30, x=0, first 3 seeds (i=0,1,2)."""
    return (pt.N == 4 and abs(pt.sigma_w - 0.30) < 1e-12
            and pt.x == 0 and pt.i < 3)
