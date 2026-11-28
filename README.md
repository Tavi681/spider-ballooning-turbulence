# Turbulent take-off of ballooning spiders with multiple electrostatically lifted silk threads

Simulation code accompanying the manuscript of the same title. A charged multi-thread silk bundle is modelled as discrete elastic rods with tip charges subject to Coulomb repulsion, gravity, resistive-force-theory drag, and a prescribed electric field. Turbulent take-off is driven by a kinematic-simulation air-velocity field. Massless tracers provide a drift–diffusion comparison with the elastic bundle.

## Requirements

- Python ≥ 3.11
- Install (editable, with tests):

```bash
pip install -e ".[test]"
```

- `pandas` is required by `plot_results.py` (install separately if needed: `pip install pandas`).

## Layout

### Package `ballooning/`

| Module | Role |
|--------|------|
| `__init__.py` | Package entry; exposes `Params`. |
| `params.py` | Physical and numerical parameters. |
| `vec3.py` | Small 3-vector helpers. |
| `geometry.py` | Geometry, DOF packing and topology. |
| `frames.py` | Reference and material frames. |
| `elastic.py` | Elastic energy (stretch, bend, twist) with analytic gradients and Hessians. |
| `fields.py` | Electric field and air-velocity models. |
| `forces.py` | External forces (weight, viscous, electric lift, …). |
| `integrator.py` | Implicit DER time stepping. |
| `observables.py` | Derived observables. |
| `tracers.py` | Massless point tracers paired with a bundle run. |
| `io_hdf5.py` | HDF5 output, one file per run. |
| `studies.py` | Named validation runs shared by tests and `produce_results.py`. |
| `sweep.py` | Production sweep over turbulence realisations. |
| `cli.py` | Command-line interface (`ballooning` entry point). |

### Scripts and tools

| Path | Role |
|------|------|
| `scripts/produce_results.py` | Run every still-air / validation study and write `results/`. |
| `scripts/stage_a.py` | Turbulence-generator validation, cheap studies, and pilot. |
| `scripts/stage_b.py` | Production sweep and related harnesses. |
| `scripts/stage_b_checks.py` | Local checks: wall-time fill, entanglement audit, tracers. |
| `scripts/postprocess_stage_b.py` | Post-process HDF5 / rebuild sweep tables. |
| `scripts/merge_sweep_shards.py` | Concatenate sweep shards. |
| `scripts/merge_postprocess_sweeps.py` | Merge shard post-process outputs. |
| `scripts/tracer_geometry.py` | Tracer geometry study: fit parameters vs take-off height. |
| `scripts/clamp_release_check.py` | Clamped-release diagnostic. |
| `scripts/clamp_check_run.py` | Relaxed-clamp release check over an ensemble. |
| `scripts/run_invariance_equal_t.py` | Equal-time invariance study. |
| `scripts/smoke_invariance_equal_t.py` | Smoke tests for the equal-time invariance pipeline. |
| `scripts/check_regression.py` | Compare two directories of produce_results CSVs. |
| `scripts/run_b0.py` | Thin wrapper around `stage_b.py --b0`. |
| `plot_results.py` | Publication figures from `results/*.csv`. |
| `examples/run_single.py` | Single simulation → HDF5 + printed observables. |
| `examples/convergence.py` | Discretization convergence example. |
| `tests/` | Pytest suite (`-m "not slow"` for the fast subset). |

Result tables used in the paper live under `results/` (CSV/TXT/JSON). Full trajectory ensembles are not in this repository.

## How to reproduce

Still-air / validation tables:

```bash
python scripts/produce_results.py
```

Main production sweep and supplemental ensembles A/B/C (`scripts/stage_b.py`):

```bash
python scripts/stage_b.py --sweep
python scripts/stage_b.py --sweep --ext-set A
python scripts/stage_b.py --sweep --ext-set B
python scripts/stage_b.py --sweep --ext-set C
```

Useful flags: `--smoke`, `--cost-probe`, `--uniform-grid` (with `--sweep`), `--ext-smoke` (with `--sweep --ext-set`), `--cost-probe-ext {A,B,C}`, `--workers`, `--M`, `--N`, `--t-end`, `--N-t`, `--output-dt`, `--dt-max`, `--no-hdf5`, `--shard`, `--num-shards`, `--clamp-relax-time`, `--skip-prep`, `--ksvalid`, `--tab-wc-m10`, `--b0`, `--b0-followup`, `--calibrate`.

Tracer checks:

```bash
python scripts/stage_b_checks.py --all
# or selectively: --tab-wc --wall-time --entangle --opening --tracer
```

Tracer geometry study:

```bash
python scripts/tracer_geometry.py --run --fit
```

Figures:

```bash
python plot_results.py
```

The full ensembles were run on cloud VMs (many CPU-hours). HDF5 trajectories: [DOI to be added].

## Citation

If you use this code, please cite: O.-M. Radu, A. Jicu, V. Băutu, and A. Radu, Turbulent take-off of ballooning spiders with multiple electrostatically lifted silk threads (submitted).

## License

See [LICENSE](LICENSE) (MIT).
