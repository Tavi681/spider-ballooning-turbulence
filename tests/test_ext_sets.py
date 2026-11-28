# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Extension ensembles A/B/C: backward compatibility, field, seeds, predictions.

Section 6 of the extension spec. Everything here is additive: the first group
of tests pins the B1/B2 production behaviour that the paper relies on.
"""

import math
import random
from dataclasses import fields as dc_fields

import numpy as np
import pytest

from ballooning import sweep as SB
from ballooning.fields import (KinematicSimulation, ProminenceField, make_field,
                               make_flow)
from ballooning.params import Params
from ballooning.studies import charge_for_lift_ratio


# ---------------------------------------------------------------------------
# 6.1 Backward compatibility
# ---------------------------------------------------------------------------
def _production_params_before_ext(pt: SB.SweepPoint) -> Params:
    """``sweep_params`` as it read before the A/B/C extension (literal copy)."""
    P = Params(
        N=pt.N, N_t=SB.SWEEP_N_T, L=0.5, m=SB.SWEEP_M_KG, Q_s=0.0,
        charge_model="tip",
        field_model="constant", E_constant=SB.SWEEP_E,
        flow_model="kinematic",
        sigma_w=pt.sigma_w, ell=SB.SWEEP_ELL, U_h=SB.SWEEP_U_H,
        turb_N_k=SB.SWEEP_N_K,
        turb_seed=SB.sweep_seed(pt.N, pt.sigma_w, pt.x, pt.i),
        turb_renormalize=True,
        z0=SB.SWEEP_Z0, h=SB.SWEEP_H, t_end=SB.SWEEP_T_END,
        release_mode="clamped",
        use_alg2_stopping=True, stop_on_steady=False,
        adaptive_dt=True, dt0=1e-4, dt_max=SB.SWEEP_DT_MAX,
        output_dt=SB.SWEEP_OUTPUT_DT,
        delta=1e-6, t_w=0.05,
        clamp_relax_time=None,
    )
    P.Q_t = charge_for_lift_ratio(
        P, SB.SWEEP_E, SB.fbar_from_x(pt.N, pt.sigma_w, pt.x))
    return P


def test_sweep_params_unchanged_for_production_points():
    """Field-by-field equality on 20 random production points."""
    pts = SB.iter_production_points()
    for pt in random.Random(20250101).sample(pts, 20):
        got = SB.sweep_params(pt)
        want = _production_params_before_ext(pt)
        for f in dc_fields(want):
            assert getattr(got, f.name) == getattr(want, f.name), (
                f"{f.name} changed for N={pt.N} sigma_w={pt.sigma_w} "
                f"x={pt.x} i={pt.i}")


def test_new_prominence_params_defaults_are_inert():
    P = Params()
    assert P.E_far == 120.0
    assert P.E_peak == 7.41e3
    assert P.z_ref is None
    assert P.z_E == 1.0
    assert P.field_model == "chamber"
    # a default production Params still selects the constant field
    assert SB.sweep_params(SB.SweepPoint(4, 0.30, 0, 0)).field_model == "constant"


def test_production_seed_and_fbar_unchanged():
    pts = SB.iter_production_points()
    assert len(pts) == 8600
    for pt in pts:
        assert pt.seed == SB.sweep_seed(pt.N, pt.sigma_w, pt.x, pt.i)
        assert pt.Fbar_l == SB.fbar_from_x(pt.N, pt.sigma_w, pt.x)
        assert pt.K == SB.eddy_diffusivity(pt.sigma_w)
        assert pt.ext_set == "" and pt.seed_tag == ""


def test_production_h5_name_regex_unchanged():
    assert SB._H5_NAME.match("N4_sw0.30_x+1_i0007.h5") is not None
    # ext names must not be picked up by the production parser
    for sid in SB.EXT_SETS:
        name = SB.ext_h5_name(SB.ext_points(sid)[0])
        assert SB._H5_NAME.match(name) is None
        assert SB._H5_NAME_EXT.match(name) is not None


# ---------------------------------------------------------------------------
# 6.2 ProminenceField
# ---------------------------------------------------------------------------
def test_prominence_field_shape():
    E0, Ep, z_ref, z_E = 120.0, 7.41e3, 1.0, 1.0
    f = ProminenceField(E0, Ep, z_ref, z_E)
    assert f.E(z_ref) == pytest.approx(Ep)
    assert f.E(z_ref + 50.0) == pytest.approx(E0, rel=1e-12)
    for z in (-1.0, 0.0, 0.5, z_ref - 1e-9):
        assert f.E(z) == pytest.approx(Ep)
        assert f.dE(z) == 0.0
    # one e-folding above z_ref
    assert f.E(z_ref + z_E) == pytest.approx(E0 + (Ep - E0) * math.exp(-1.0))


def test_prominence_field_validation():
    with pytest.raises(ValueError):
        ProminenceField(120.0, 7.41e3, 1.0, 0.0)       # z_E <= 0
    with pytest.raises(ValueError):
        ProminenceField(7.41e3, 120.0, 1.0, 1.0)       # Ep < E0
    with pytest.raises(ValueError):
        ProminenceField(-1.0, 7.41e3, 1.0, 1.0)        # E0 < 0
    with pytest.raises(ValueError):
        Params(field_model="prominence", z_E=-1.0).validate()
    with pytest.raises(ValueError):
        Params(field_model="prominence", E_far=1e5, E_peak=1.0).validate()


def test_prominence_dE_matches_finite_difference():
    f = ProminenceField(120.0, 7.41e3, 1.0, 0.7)
    for z in (1.01, 1.2, 1.5, 2.0, 3.0, 6.0):
        h = 1e-6 * max(1.0, abs(z))
        fd = (f.E(z + h) - f.E(z - h)) / (2.0 * h)
        assert abs(f.dE(z) - fd) <= 1e-6 * abs(fd)


def test_make_field_prominence_resolves_z_ref():
    P = Params(field_model="prominence", z0=0.5, L=0.5, z_E=2.0)
    f = make_field(P)
    assert isinstance(f, ProminenceField)
    assert f.z_ref == pytest.approx(1.0)        # z0 + L
    assert f.E(1.0) == pytest.approx(P.E_peak)
    P2 = Params(field_model="prominence", z0=0.5, L=0.5, z_ref=0.25)
    assert make_field(P2).z_ref == pytest.approx(0.25)


@pytest.mark.parametrize("charge_model", ["tip", "uniform"])
def test_lift_jacobian_fd_prominence(charge_model):
    """test_derivatives-style FD check of d(F_l + F_r)/dxi with this field."""
    from ballooning import forces
    from ballooning.fields import ZeroFlow
    from ballooning.geometry import initial_state

    # z0 above z_ref so every charged node (the spider included) sits where
    # dE != 0; otherwise the check would be vacuous.
    P = Params(N=3, N_t=5, L=0.3, z0=0.2, charge_model=charge_model,
               field_model="prominence", z_ref=0.01, z_E=0.1)
    rng = np.random.default_rng(7)
    xi, _xidot, topo = initial_state(P)
    X = topo.positions(xi).copy()
    X[1:] += 0.01 * rng.standard_normal(X[1:].shape)
    xi[: 3 * topo.n_nodes] = X.reshape(-1)
    topo.thetas(xi)[:] = 0.1 * rng.standard_normal(topo.n_edges)

    q = forces.node_charges(P, topo)
    field = make_field(P)
    # the check is only meaningful where dE != 0, i.e. above the kink
    charged = np.where(q != 0.0)[0]
    assert charged.size > 0
    for node in charged:
        assert X[node, 2] > field.z_ref + 1e-3
        assert field.dE(X[node, 2]) != 0.0

    J = forces.external_position_jacobian(P, topo, xi, field, q).toarray()
    v = np.zeros_like(xi)

    def f(vec):
        return forces.assemble_fext(P, topo, vec, v, field, ZeroFlow(), 0.0, q)

    eps = 1e-7
    n = 3 * topo.n_nodes
    Jfd = np.zeros((n, n))
    for i in range(n):
        d = np.zeros_like(xi)
        d[i] = eps
        Jfd[:, i] = (f(xi + d) - f(xi - d))[:n] / (2 * eps)
    err = (np.linalg.norm(J[:n, :n] - Jfd)
           / (np.linalg.norm(Jfd) + 1e-30))
    assert err < 1e-5


def test_prominence_hdf5_attrs_only_for_prominence(tmp_path):
    import h5py

    from ballooning.geometry import Topology
    from ballooning.integrator import Trajectory
    from ballooning.io_hdf5 import write_ml_hdf5

    def _write(P, name):
        topo = Topology(P)
        T, n, ne = 2, topo.n_nodes, topo.n_edges
        traj = Trajectory(
            t=np.array([0.0, 0.01]), x=np.zeros((T, n, 3)),
            v=np.zeros((T, n, 3)), theta=np.zeros((T, ne)),
            edges=topo.edges.copy(), thread_id=topo.thread_id.copy(),
            q_node=np.zeros(n),
            outcome={"status": "timeout", "exit_time": 0.01,
                     "entangled": False, "diag": {}},
        )
        path = tmp_path / name
        write_ml_hdf5(str(path), P, traj, u_air=np.zeros((T, n, 3)))
        with h5py.File(path, "r") as f:
            return dict(f["params"].attrs)

    base = dict(N=1, N_t=4, L=0.5, z0=0.5)
    keys = ("E_far", "E_peak", "z_ref", "z_E")
    attrs = _write(Params(field_model="constant", **base), "const.h5")
    assert not any(k in attrs for k in keys)
    attrs = _write(Params(field_model="prominence", z_E=2.0, **base), "prom.h5")
    assert [attrs[k] for k in keys] == [120.0, 7.41e3, 1.0, 2.0]


# ---------------------------------------------------------------------------
# 6.3 Seeds / set B pairing
# ---------------------------------------------------------------------------
def test_ext_grid_sizes_and_fbar_minima():
    A, B, C = (SB.ext_points(s) for s in SB.EXT_SETS)
    assert (len(A), len(B), len(C)) == (3000, 1200, 1200)
    assert min(pt.Fbar_l for pt in A) == pytest.approx(0.48, abs=0.005)
    assert min(pt.Fbar_l for pt in B) == pytest.approx(0.13, abs=0.005)
    assert all(pt.Fbar_l > 0 for pt in A + B)
    assert {pt.Fbar_l for pt in C} == {1.1, 1.2, 1.5, 1.8}
    # fixed across the sets
    for pt in A + B + C:
        assert (pt.N, pt.sigma_w) in {(4, 0.30), (8, 0.30), (4, 0.15)}
        P = SB.sweep_params(pt)
        assert (P.U_h, P.z0, P.h, P.N_t) == (1.0, 0.5, 2.0, SB.SWEEP_N_T)
        assert P.charge_model == "tip" and P.release_mode == "clamped"
        assert P.turb_renormalize is True and P.turb_N_k == 200
        break   # sweep_params per point is covered elsewhere; keep this cheap
    assert {pt.t_end for pt in A} == {240.0, 120.0, 60.0}
    assert {pt.t_end for pt in B} == {60.0}
    assert {pt.t_end for pt in C} == {300.0}


def test_set_B_reuses_main_sweep_seed_and_field():
    """B is paired with the 1 mg main sweep: same seed, hence the same KS."""
    B = SB.ext_points("B")
    for pt in B:
        assert pt.seed_tag == ""
        assert pt.seed == SB.sweep_seed(4, 0.30, pt.x, pt.i)
    sampled = [pt for pt in B if pt.i == 0]
    assert len(sampled) == 6      # 2 masses x 3 x values
    for pt in sampled:
        main = SB.SweepPoint(N=4, sigma_w=0.30, x=pt.x, i=pt.i)
        ks_ext = make_flow(SB.sweep_params(pt))
        ks_main = make_flow(SB.sweep_params(main))
        assert ks_ext.modes_equal(ks_main)
        assert SB.sweep_params(pt).m == pt.m_kg != SB.SWEEP_M_KG


def test_set_A_and_C_seeds_differ_from_main_sweep():
    main_seeds = {pt.seed for pt in SB.iter_production_points()}
    for sid in ("A", "C"):
        pts = SB.ext_points(sid)
        seeds = {pt.seed for pt in pts}
        assert len(seeds) == len(pts)            # no internal collisions
        assert not (seeds & main_seeds)


def test_ext_seed_formula_and_key_separation():
    key_a = SB.ext_sweep_seed("A", 4, 0.30, 0.25, 1, 7)
    assert key_a == SB.ext_sweep_seed("A", 4, 0.30, 0.25, 1, 7)
    assert key_a != SB.ext_sweep_seed("A", 4, 0.30, 0.50, 1, 7)   # ell matters
    assert key_a != SB.ext_sweep_seed("C", 4, 0.30, 0.25, 1, 7)   # tag matters
    # set C ignores x and separates on (z_E, Fbar_peak)
    c1 = SB.ext_sweep_seed("C", 4, 0.30, 1.0, 0, 7, z_E=1.0, fbar_peak=1.2)
    c2 = SB.ext_sweep_seed("C", 4, 0.30, 1.0, 3, 7, z_E=1.0, fbar_peak=1.2)
    c3 = SB.ext_sweep_seed("C", 4, 0.30, 1.0, 0, 7, z_E=2.0, fbar_peak=1.2)
    assert c1 == c2 and c1 != c3
    assert 0 <= key_a < 2 ** 31 - 1
    with pytest.raises(ValueError):
        SB.ext_sweep_seed("", 4, 0.30, 1.0, 0, 0)


# ---------------------------------------------------------------------------
# 6.4 Predictions (pure functions, no simulation)
# ---------------------------------------------------------------------------
def test_settling_speed_reference():
    w_s = SB.settling_speed(Params(N=4, N_t=100, L=0.5, m=SB.SWEEP_M_KG))
    assert w_s == pytest.approx(0.576, abs=0.001)


def test_set_C_predictions_reference_values():
    want_P = (0.04, 0.34, 0.84, 0.11, 0.24, 0.76)
    want_zs = (0.69, 0.91, 1.10, 0.69, 0.87, 1.33)
    for (z_E, fbar), P_ref, zs_ref in zip(SB.EXT_C_GRID, want_P, want_zs):
        rec = SB.prominence_prediction(z_E, fbar)
        assert rec["P_pred"] == pytest.approx(P_ref, abs=0.01)
        assert rec["z_star"] == pytest.approx(zs_ref, abs=0.01)
        assert rec["w_s"] == pytest.approx(0.576, abs=0.001)
        assert rec["K"] == pytest.approx(0.30 / 4.2, rel=1e-12)
    # z_star is where the imposed drift changes sign
    for (z_E, fbar) in SB.EXT_C_GRID:
        zs = SB.prominence_prediction(z_E, fbar)["z_star"]
        assert SB.prominence_E(zs + 0.5, z_E) * fbar == pytest.approx(SB.SWEEP_E)
    assert SB.EXT_PRED_N_GRID >= 20001


def test_set_A_p0_ell_predictions():
    want = {0.25: 0.281, 0.5: 0.305, 2.0: 0.382}
    for ell, p0_ref in want.items():
        p0 = SB.p0_from_ell(ell)
        assert p0 == pytest.approx(p0_ref, abs=0.001)
        assert SB.P_eq15(0.0, p0=p0) == pytest.approx(p0_ref, abs=0.001)


def test_P_eq15_shape():
    assert SB.P_eq15(0.0) == pytest.approx(SB.EXT_PRED_P0)
    assert SB.P_eq15(1.0) > SB.P_eq15(0.0) > SB.P_eq15(-1.0)
    assert 0.0 < SB.P_eq15(-4.0) < SB.P_eq15(4.0) < 1.0
    # Eq. (15) is Eq. (eq:Pdd) with K_eff = sigma_w ell / a and z0 = p0 h
    K_eff = SB.eddy_diffusivity(0.30, 1.0) / SB.EXT_PRED_A
    x = 1.5
    U0 = x * SB.eddy_diffusivity(0.30, 1.0) / SB.SWEEP_H
    assert SB.P_eq15(x) == pytest.approx(
        SB.P_dd(U0, K_eff, z0=SB.EXT_PRED_P0 * SB.SWEEP_H, h=SB.SWEEP_H))


def test_mcnemar_exact():
    assert SB.mcnemar_exact_p(0, 0) == 1.0
    assert SB.mcnemar_exact_p(5, 5) == 1.0
    assert SB.mcnemar_exact_p(10, 0) == pytest.approx(2.0 * 0.5 ** 10)
    assert SB.mcnemar_exact_p(0, 10) == SB.mcnemar_exact_p(10, 0)
    assert SB.mcnemar_exact_p(9, 1) == pytest.approx(2.0 * 11 * 0.5 ** 10)
    assert 0.0 < SB.mcnemar_exact_p(30, 15) < 0.05


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _ext_row(pt, outcome, tracer_outcome, exit_time=10.0):
    P = SB.sweep_params(pt)
    row = {
        "N": pt.N, "N_t": SB.SWEEP_N_T, "sigma_w": pt.sigma_w, "ell": pt.ell,
        "x": "" if pt.ext_set == "C" else pt.x, "Fbar_l": pt.Fbar_l,
        "seed": pt.seed, "split": pt.split, "outcome": outcome,
        "exit_time": exit_time, "i": pt.i,
    }
    row.update(SB.ext_row_extras(pt, P, P.t_end, {
        "outcome": tracer_outcome, "exit_time": exit_time}))
    return row


def test_aggregate_ext_counts_wilson_and_mcnemar():
    pts = [pt for pt in SB.ext_points("A")
           if pt.ell == 0.25 and pt.N == 4 and pt.x == 0][:10]
    outcomes = (["rise"] * 5 + ["fall"] * 4 + ["timeout"])
    tracers = (["rise"] * 3 + ["fall"] * 2 + ["rise"] * 2 + ["fall"] * 2
               + ["timeout"])
    rows = [_ext_row(pt, o, t) for pt, o, t in zip(pts, outcomes, tracers)]
    out = SB.aggregate_ext(rows, main_rows=[])
    assert len(out) == 1
    rec = out[0]
    assert (rec["M"], rec["n_up"], rec["n_down"], rec["n_timeout"]) == (10, 5, 4, 1)
    assert rec["P"] == pytest.approx(5 / 9)
    assert rec["P_lo"] < rec["P"] < rec["P_hi"]
    assert (rec["n_up_t"], rec["n_down_t"], rec["n_timeout_t"]) == (5, 4, 1)
    assert rec["Pt"] == pytest.approx(5 / 9)
    assert rec["n_pairs"] == 9
    assert rec["n_pairs_discordant_bt"] == 2      # bundle rise, tracer fall
    assert rec["n_pairs_discordant_tb"] == 2      # bundle fall, tracer rise
    assert rec["p_mcnemar"] == pytest.approx(SB.mcnemar_exact_p(2, 2))
    assert rec["timeout_frac"] == pytest.approx(0.1)
    assert rec["mean_exit_time"] == pytest.approx(10.0)
    assert rec["P_pred"] == pytest.approx(SB.EXT_PRED_P0)
    assert rec["P_pred_p0ell"] == pytest.approx(SB.p0_from_ell(0.25))
    assert rec["z_star"] == "" and rec["P_1mg"] == ""
    assert set(SB.EXT_TAB_HEADER) == set(rec)


def test_aggregate_ext_set_C_groups_and_prediction():
    pts = [pt for pt in SB.ext_points("C") if pt.i < 4]
    rows = [_ext_row(pt, "rise" if pt.i % 2 else "fall", "rise") for pt in pts]
    out = SB.aggregate_ext(rows, main_rows=[])
    assert len(out) == len(SB.EXT_C_GRID)
    for rec in out:
        assert rec["x"] == "" and rec["field"] == "prominence"
        ref = SB.prominence_prediction(rec["z_E"], rec["Fbar_peak"])
        assert rec["P_pred"] == pytest.approx(ref["P_pred"])
        assert rec["z_star"] == pytest.approx(ref["z_star"])
        assert rec["P_pred_p0ell"] == ""


def test_aggregate_ext_set_B_pairs_against_1mg():
    pts = [pt for pt in SB.ext_points("B")
           if pt.m_kg == 0.3e-6 and pt.x == 0 and pt.i < 8]
    rows = [_ext_row(pt, "fall" if pt.i < 6 else "rise", "fall") for pt in pts]
    main = []
    for pt in pts:
        ref = SB.SweepPoint(N=4, sigma_w=0.30, x=pt.x, i=pt.i)
        main.append({"N": 4, "sigma_w": 0.30, "x": 0, "seed": ref.seed,
                     "outcome": "rise" if pt.i < 5 else "fall"})
    rec = SB.aggregate_ext(rows, main_rows=main)[0]
    assert rec["P_1mg"] == pytest.approx(5 / 8)
    # i<5: 0.3 mg falls while 1 mg rises (5 pairs); i in {6,7}: the reverse.
    assert rec["p_mcnemar_vs_1mg"] == pytest.approx(SB.mcnemar_exact_p(2, 5))
    assert rec["P"] == pytest.approx(2 / 8)
    assert rec["P_pred"] == pytest.approx(SB.EXT_PRED_P0)


def test_ext_row_key_round_trip():
    for sid in SB.EXT_SETS:
        pts = SB.ext_points(sid)
        for pt in (pts[0], pts[len(pts) // 2], pts[-1]):
            row = _ext_row(pt, "rise", "rise")
            assert SB.ext_row_key(row) == pt.ext_key
            # a row without the i column recovers it from the seed
            row_no_i = dict(row, i="")
            assert SB.ext_row_key(row_no_i) == pt.ext_key


def test_ext_cost_weight_scales_with_flight_time():
    A = SB.ext_points("A")
    short = next(pt for pt in A if pt.t_end == 60.0)
    long = next(pt for pt in A if pt.t_end == 240.0)
    assert SB.ext_cost_weight(long) == pytest.approx(
        4.0 * SB.ext_cost_weight(short) * SB.cost_weight(long.N)
        / SB.cost_weight(short.N))
    probe = {SB.ext_config_id(long): {"mean_exit_time": 30.0}}
    assert SB.ext_cost_weight(long, probe=probe) == pytest.approx(
        0.5 * SB.cost_weight(long.N))


def test_shard_assignment_default_unchanged_and_ext_balanced():
    pts = SB.iter_production_points()
    assert SB.shard_assignment(pts, 3) == SB.shard_assignment(pts, 3, None, None)
    ext = SB.ext_points("A")
    w = [SB.ext_cost_weight(pt) for pt in ext]
    assign = SB.shard_assignment(ext, 4, weights=w)
    loads = [0.0] * 4
    for wi, s in zip(w, assign):
        loads[s] += wi
    assert set(assign) == {0, 1, 2, 3}
    assert max(loads) / min(loads) < 1.05


# ---------------------------------------------------------------------------
# 6.5 Paired tracer / ext job smoke
# ---------------------------------------------------------------------------
def test_paired_tracer_uses_the_bundle_field():
    pt = SB.ext_points("A")[0]
    P = SB.sweep_params(pt, N_t=20, t_end=0.5)
    bundle = make_flow(P)
    ks = KinematicSimulation(
        sigma=P.sigma_w, ell=P.ell, U_h=P.U_h, N_k=P.turb_N_k, seed=P.turb_seed,
        L=P.L, N_t=P.N_t, lambda_=P.turb_lambda, renormalize=True,
        mesh_limited=False)
    assert ks.modes_equal(bundle)
    assert ks.ell == pt.ell == 0.25
    rec = SB.run_paired_tracer(pt, P, 0.2)
    assert rec["outcome"] in ("rise", "fall", "timeout")
    assert rec["exit_time"] > 0.0


def test_paired_tracer_drift_sign():
    """Pure drift (no turbulence) rises for Fbar_l > 1 and falls below 1."""
    from ballooning.tracers import paired_tracer

    class _Still:
        def u(self, x, t):
            return np.zeros(3)

    up = paired_tracer(_Still(), lambda z: 1.0, z0=0.5, h=2.0, t_end=10.0)
    down = paired_tracer(_Still(), lambda z: -1.0, z0=0.5, h=2.0, t_end=10.0)
    none = paired_tracer(_Still(), lambda z: 0.0, z0=0.5, h=2.0, t_end=1.0)
    assert up["outcome"] == "rise"
    assert up["exit_time"] == pytest.approx(1.5, abs=2e-3)
    assert down["outcome"] == "fall"
    assert down["exit_time"] == pytest.approx(0.5, abs=2e-3)
    assert none["outcome"] == "timeout"


def test_paired_tracer_height_dependent_drift():
    """With the prominence drift the tracer turns around near z_star."""
    from ballooning.tracers import paired_tracer

    class _Still:
        def u(self, x, t):
            return np.zeros(3)

    z_E, fbar = 1.0, 1.2
    w_s = SB.settling_speed(Params(N=4, N_t=100, L=0.5, m=SB.SWEEP_M_KG))
    z_star = SB.prominence_prediction(z_E, fbar)["z_star"]

    def U0(z):
        return w_s * (fbar * SB.prominence_E(z + 0.5, z_E) / SB.SWEEP_E - 1.0)

    assert U0(0.0) > 0.0 > U0(SB.SWEEP_H)
    assert U0(z_star) == pytest.approx(0.0, abs=1e-9)
    rec = paired_tracer(_Still(), U0, z0=0.5, h=2.0, t_end=60.0)
    assert rec["outcome"] == "timeout"       # trapped at z_star without turbulence


@pytest.mark.slow
@pytest.mark.parametrize("set_id", SB.EXT_SETS)
def test_short_ext_job_writes_ext_columns_and_hdf5(set_id, tmp_path):
    """One 0.5 s / N_t=20 realization per set, with the paired tracer."""
    pt = SB.ext_points(set_id)[0]
    spec = {
        "N": pt.N, "sigma_w": pt.sigma_w, "x": pt.x, "i": pt.i,
        "ell": pt.ell, "m_kg": pt.m_kg, "field": pt.field,
        "z_E": pt.z_E, "fbar_peak": pt.fbar_peak,
        "t_end_pt": None, "seed_tag": pt.seed_tag, "ext_set": pt.ext_set,
        "paired_tracer": True,
        "N_t": 20, "t_end": 0.5, "output_dt": 0.1,
        "write_hdf5": True, "hdf5_dir": str(tmp_path),
        "snapshot": False, "snapshot_dir": "",
    }
    row = SB.run_sweep_job(spec)

    assert row["outcome"] in ("rise", "fall", "timeout")
    assert row["tracer_outcome"] in ("rise", "fall", "timeout")
    assert float(row["tracer_exit_time"]) > 0.0
    assert row["ext_set"] == set_id
    assert row["ell"] == pt.ell
    assert row["m_mg"] == pytest.approx(pt.m_kg * 1e6)
    assert row["t_end"] == pytest.approx(0.5)
    assert row["w_s"] == pytest.approx(
        SB.settling_speed(SB.sweep_params(pt, N_t=20, t_end=0.5)))
    assert row["t_s"] == pytest.approx(row["w_s"] / 9.81)
    if set_id == "C":
        assert row["x"] == ""
        assert row["field"] == "prominence"
        assert row["Fbar_peak"] == pt.fbar_peak
        assert row["Fbar_l"] == pt.fbar_peak
    else:
        assert row["x"] == pt.x
        assert row["field"] == "constant"
        assert row["Fbar_peak"] == ""

    h5 = tmp_path / SB.ext_h5_name(pt)
    assert h5.exists()
    assert row["hdf5_path"] == str(h5)
    assert SB._H5_NAME_EXT.match(h5.name) is not None
    assert set(SB.EXT_SWEEP_HEADER) <= set(row)
