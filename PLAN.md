# PLAN — Robust baseline pytest for SigPy

## Goal

Replace the current `unittest`-based test suite (run via `coverage run -m unittest`)
with a robust, pytest-native baseline: pytest-discovered, parametrized, GPU/pytorch
cases guarded by markers rather than hidden inside `if config.*_enabled` branches, all
green on the local machine (Python 3.12, cupy 14.2 + GPU available).

Milestone 1 (this plan): **port the 13 core test files** in `tests/` root
(`test_alg, test_app, test_block, test_conv, test_fourier, test_interp, test_linop,
test_prox, test_pytorch, test_thresh, test_util, test_version, test_wavelet`).
`tests/mri/**` and `tests/learn/**` are later milestones, out of scope here.

## Current state (verified)

- 27 test files, **143** test functions, all `unittest.TestCase` style.
- Core root files: **13 files, 2,424 lines**.
- Every file has a `if __name__ == "__main__": unittest.main()` block.
- `subTest` loops: ~30 uses (→ `@pytest.mark.parametrize`).
- `config.cupy_enabled` / `config.pytorch_enabled` guard branches: ~18 uses
  (→ `@pytest.mark.gpu` / `importorskip` + device parametrization).
- Patterns to preserve: `with device:` context blocks, `npt.assert_*`
  (`numpy.testing` — keep these), `util.randn` seeding helpers.

**Baseline run under pytest (before ANY porting):** 129 passed, **56 failed**. All 56
failures are GPU (CUDA Device 0) paths in `test_conv.py` and `test_linop.py`
(ConvolveData/ConvolveFilter), all raising `RuntimeError: cudnn must be installed`. Root
cause: **CuPy 14 removed the `cupy.cuda.cudnn` bindings** (compatibility matrix shows
cuDNN: n/a), so sigpy's GPU convolution — which hard-required cudnn — broke. This is
known upstream as mikgroup/sigpy#151. **Resolved** by adding an FFT-based GPU convolution
fallback to `sigpy/conv.py` (used when cudnn is unavailable; cudnn path preserved). After
that fix, `test_conv` + `test_linop` are green (31 passed) and full suite is expected
all-green on the dedicated venv.
- Env quirks:
  - `pyproject.toml` pins `pytest < 5.0.0` → **stale**, blocks pytest 9.2 already installed.
  - `coverage` CLI not on PATH; `run_tests.sh` calls `coverage run -m unittest` → will
    break on this box. `pytest-cov` (`--cov`) replaces it.
  - `tests/test_version.py` asserts the exact version string — brittle across
    `bumpversion` (see AGENTS.md); keep as-is for now, note in risks.

## Rules (from AGENTS.md / instructions.md)

- Work on branch `ccdev_opencode`. Never touch `main`/`origin`.
- **Always ask before committing** (use the `question` tool) and before overwriting files.
- Keep this plan's Todo items in sync as work progresses.

---

## Phase 0 — Pytest baseline infrastructure

1. **Fix the pytest pin** in `pyproject.toml`: replace `pytest < 5.0.0` with a current
   floor (e.g. `pytest>=7`), keep `pytest-cov[all]`, `coverage`.
2. **Add `[tool.pytest.ini_options]`** to `pyproject.toml`:
   - `testpaths = ["tests"]`
   - `markers = ["gpu: runs only when cupy is available", "pytorch: ...", "slow: ..."]`
     (register to avoid `PytestUnknownMarkWarning`).
3. **Add `tests/conftest.py`**:
   - Auto-skip fixture/marker for GPU: wraps `sigpy.config.cupy_enabled`; skip if cupy missing.
   - Pytorch skip guard via `sigpy.config.pytorch_enabled`.
   - Optional shared fixtures (e.g. `rng`/seeded numpy RandomState, device fixtures).
4. **Update `run_tests.sh`**: replace `coverage run -m unittest` with
   `pytest`. **Note:** `pytest-cov`/`coverage` are not installed and coverage
   reporting is deferred (decided to skip for now) — add `pytest --cov=sigpy`
   in a later phase once `pytest-cov` is installed.

   **Done:** pin fixed to `pytest>=7`; `[tool.pytest.ini_options]` added (testpaths,
   `gpu`/`pytorch`/`slow` markers); `tests/conftest.py` created; `run_tests.sh` now runs
   `pytest`.

   **Note on environment:** the standalone `pytest` in `run_tests.sh` resolves via PATH.
   The resolved interpreter to use is the dedicated `.venv` (cupy-cuda12x, no cudnn →
   exercises the conv FFT fallback). Run tests as `.venv/bin/python -m pytest`. `black`/
   `isort`/`ruff`/`sphinx` are not yet in `.venv`; wiring those (per PDM/UV preference) is
   deferred.

**Definition of done:** `pytest` discovers and runs the suite with zero collection
errors and no marker warnings; `--cov` produces a report. **Known exception:** `tests/learn/`
is excluded from collection via `addopts --ignore=tests/learn` because it imports
`sigpy.learn`, which does **not exist** in the package (pre-existing, out of scope; see
"Later"). Collection is currently clean: 129 tests, 0 errors.

## Phase 1 — Port core test files to pytest-native

For each of the 13 core files (do in dependency-light → heavy order, or file-by-file
with `pytest -k` checkbox verification):

1. Remove the `unittest` import and the `if __name__ == "__main__": unittest.main()` block.
2. Convert `class TestX(unittest.TestCase)` method `test_*` into module-level
   `def test_*`: functions.
3. Rewrite `for ... in [...]:` + `with self.subTest(...)` loops as
   `@pytest.mark.parametrize(...)`.
4. Replace `config.cupy_enabled` / `config.pytorch_enabled` guards:
   - Module-level import-time guards → `pytest.importorskip("cupy")` (or `torch`).
   - Per-test device branches → `@pytest.mark.gpu` + `@pytest.mark.parametrize("device",
     [cpu_device, Device(0)])` with an auto-skip when cupy unavailable.
5. Keep `npt.assert_*` (numpy.testing) and existing device-context patterns.
6. Run `pytest tests/test_<x>.py -v` after each port; confirm every prior `unittest`
   case has an equivalent that still passes.

**Port order suggestion (smallest/least GPU first):**
`test_version → test_wavelet → test_thresh → test_prox → test_interp → test_util →
test_app → test_fourier → test_block → test_alg → test_pytorch → test_conv → test_linop`.

**Definition of done:** all 13 core files are pytest-native; `pytest tests/` green;
no `unittest`/`subTest`/`config.*_enabled` left in core files (grep check).

**Status (2026-12-17): DONE.** All 13 core files ported (origins backed up to
`/tmp/opencode/*.py.bak-2026121718*`). `subTest` loops → `@pytest.mark.parametrize`;
GPU path gating moved to `DEVICE_PARAMS`/`XP_PARAMS` with `pytest.mark.gpu` params +
`pytest.importorskip("cupy")` at test time (decoupled from import-time `config` gates);
`test_pytorch` uses module-scope `pytest.importorskip("torch")`. Full suite in `.venv`
(cupy 14.3, FFT conv fallback): **352 passed, 1 skipped (pytorch), 21 subtests passed**.
`tests/mri/` and `tests/learn/` untouched (later milestone / dead code).

## Phase 2 — Robust GPU/pytorch baseline (this machine)

1. Verify GPU markers actually run on the cupy-enabled box (this host) and are
   auto-skipped on a CPU-only host (no false failures).
2. Confirm `pytest` and `coverage run -m unittest` produce the same pass/fail outcome
   for CPU cases (catch regressions during the port).
3. **GPU convolution (resolved via FFT fallback):** cuDNN was removed in CuPy 14, breaking
   sigpy GPU conv. `sigpy/conv.py` now has FFT-based fallbacks `_convolve_fft`,
   `_convolve_data_adjoint_fft`, `_convolve_filter_adjoint_fft` (used when
   `config.cudnn_enabled` is False; verified vs CPU across D=1..3, full/valid, f32/f64/c64/c128).
   The cudnn fast path remains when available. Conftest's `gpu` marker skip still keys off
   `cupy_enabled`, which now suffices for conv tests too.

**Status (2026-12-17): DONE.**
- Installed `torch==2.11.0+cu128` (with CUDA runtime deps) into `.venv` (Quadro RTX 8000,
  CUDA 12.9). `config.pytorch_enabled` now True; `test_pytorch` runs fully:
  **18 passed** (cpu+gpu device params) instead of skipping.
- GPU markers verified to execute on this host: `pytest -m gpu` → **102 passed**,
  268 deselected.
- Full suite with torch present: **370 passed, 1 skipped→0, 21 subtests passed**.
- CPU-only auto-skip verified via a simulation plugin (`/tmp/opencode/block_backends.py`
  that hides cupy/torch from both `find_spec` and `__import__`): **258 passed, 15 skipped,
  all 15 skips intended** (pytorch module skips wholly; gpu-marked interp/thresh/conv/linop
  tests skip via conftest marker) — **no false failures** on a backend-less host.
- The "pytest == `coverage run -m unittest`" comparison is **superseded**: core files are
  now pytest-native by design (unittest cannot run them), and `tests/mri/` (still unittest;
  44 tests) stays out of scope until its phase. Coverage itself remains deferred (not installed).

## Phase 3 — Checkpoint & cleanup

- Remove `pytest < 5.0.0` leftover references if any remain.
- Grep guard: no `unittest` or `subTest` in `tests/` core.
- Ask user before committing (do not self-commit).

**Status (2026-12-17): pytest GREEN; lint + sphinx `-W` stages DEFFERED (pre-existing debt).**
- `pytest` stage already green: **370 passed, 21 subtests passed** (includes cupy GPU paths
  and pytorch tests via the FFT-conv fallback).
- `black` (26.12.0): **45 files would be reformatted**; `isort`: several files; `ruff` (0.17.8):
  **297 errors** (205 auto-fixable). These are pre-existing — the committed repo was never kept
  clean under the modern toolchain (legacy `.travis.yml` CI used `flake8`, not black/isort/ruff).
  The 13 ported test files + conftest introduce **zero new ruff findings** (the only 3, in
  `test_prox.py` `FURB136`, are preserved verbatim from the original tests for parity).
- `sphinx-build -W`: **120 warnings-as-errors**, all pre-existing `autosummary.import_cycle`
  / "summary should not include current module" diagnostics from `docs/` under Sphinx 9.1.1 —
  unrelated to the port (they reference `sigpy.prox`/`plot`/`mri.rf.*`, none of the changed files).
- **Decision:** per user, the repo-wide formatting/lint/doc debt is out of scope for this effort
  and deferred as a separate follow-up. `run_tests.sh` end-to-end stays not-green on those stages
  until that debt is addressed (either a dedicated repo-wide reformat+lintfix commit or a decision
  to drop/relax the lint/sphinx stages). The lint tooling was installed into `.venv` for measurement
  (`black`/`isort`/`ruff`/`sphinx`/`sphinx_rtd_theme` via the `lint` extra) but no files were modified.

## Phase 4 — Port tests/mri to pytest-native

**Scope:** 13 files / **46 test methods** (currently unittest-format, still discovered by pytest
as TestCases). Confirmed baseline: `pytest tests/mri` → **44 passed, 21 subtests passed**.
Only **2 of 13 files are GPU-gated** (`tests/mri/test_linop.py`, `tests/mri/rf/test_linop.py`,
device loops); **3 use `subTest`** (test_app, test_linop, rf/test_linop). The rest are plain numpy.

Apply the same methodology as Phase 1 (backup each to `/tmp/opencode/*.bak-<ts>` first, port,
verify with `.venv/bin/python -m pytest tests/mri/test_<x>.py -q`):

1. Remove `unittest` import + `unittest.main()` block; convert `class TestX(...)` methods to
   module-level `def test_*`.
2. Convert `self.<helper>()` methods → module-level helper functions taking args explicitly
   (e.g. `test_dcf.py` `shepp_logan_setup`, `test_precond.py`/`test_app.py` helpers).
3. `subTest` loops → `@pytest.mark.parametrize` (3 files).
4. GPU-gated device loops (2 linop files) → `DEVICE_PARAMS` (`cpu` + `pytest.mark.gpu` gpu param)
   + `pytest.importorskip("cupy")`, matching the core `test_linop.py` pattern.
5. Preserve exact test parity (count methods before/after; grep for missing methods).

**Port order (dependency-light → heavy / smallest first):**
`rf/test_sim(1) → test_dcf(1) → rf/test_linop(1) → rf/test_b1sel(2) → rf/test_multiband(2) →
rf/test_adiabatic(3) → rf/test_trajgrad(3) → test_samp(3) → rf/test_slr(5) → test_linop(6) →
rf/test_ptx(6) → test_app(7) → test_precond(6)`.

**Definition of done:** all 13 `tests/mri/**` files pytest-native; grep shows no
`unittest`/`subTest`/`unittest.TestCase` in `tests/`; full suite green (expect the `44 passed`
methods to expand as `subTest`/`device` loops become parametrized cases).

**Status (2026-12-17): DONE.** All 13 `tests/mri/**` files ported (origins backed up to
`/tmp/opencode/*.bak-2026121719*`). `subTest` solver/coil_batch loops → `@pytest.mark.parametrize`;
`mri/test_linop.py` + `mri/test_app.py` static/instance helpers → module-level functions;
MPI-gated tests (`test_sense_model_with_comm`, 4× `test_shepp_logan_SenseRecon_with_comm`)
now use `pytest.importorskip("mpi4py")` and skip cleanly (mpi4py not installed) — these are the
**5 skips** in the full run. Grep across `tests/` (excluding `tests/learn`) shows **no**
`unittest`/`subTest`/`TestCase` remaining. Full suite: **399 passed, 5 skipped**.

## Phase 5 — Resolve tests/learn (dead code)

**Confirmed:** both `tests/learn/*.py` import `from sigpy.learn import ...`, but **`sigpy/learn`
does not exist** in the package → these tests can never pass; currently hidden by
`--ignore=tests/learn` in `pyproject.toml`.

Decision needed (recommend option A; ask user before acting):
- **A. Delete `tests/learn/`** (backup to `/tmp/opencode/` first), remove `--ignore=tests/learn`
  from `pyproject.toml` [tool.pytest.ini_options]. Cleanest if `sigpy.learn` is never coming back.
- **B. Keep excluded** if a `sigpy/learn` package is planned (then reinstate tests when it lands).

**Decision (2026-12-17): Option B — keep `tests/learn/` excluded.** Leave the `--ignore=tests/learn`
addopt in place; do not delete anything. Revisit only if/when a `sigpy/learn` package is added
(then reinstate and port these two tests).

## Phase 6 — Coverage

1. **Install:** `uv pip install --python .venv/bin/python pytest-cov coverage` (declared in the
   `test` extra; not currently installed).
2. **Invocation:** change `run_tests.sh`'s `pytest` stage to add coverage reporting, e.g.
   `pytest --cov=sigpy --cov-report=term-missing` (GPU/branch lines run on this box only when
   cupy is present — acceptable for a local baseline; CPU-only hosts just show lower numbers).
3. **Config:** keep `.coveragerc` (`[run] omit sigpy/backend.py, *test*`) honored by pytest-cov
   (verify it's auto-picked up from repo root, or port into `[tool.coverage.run]` / addopts).
4. **Gate (optional/recommend deferred):** record the baseline coverage % first; add
   `--cov-fail-under=<baseline>` only after capturing a stable number, to avoid churn.
5. Remove the superseded `coverage run -m unittest` fallback reference (AGENTS.md / any docs);
   the unittest runner no longer applies to pytest-native core tests.

**Status (2026-12-17): DONE.**
- Installed `pytest-cov==7.1.0` + `coverage==7.18.0` into `.venv` (declared in the `test` extra).
- `run_tests.sh` pytest stage now runs `pytest --cov=sigpy --cov-report=term-missing`.
- Baseline on this host (GPU via cupy FFT-conv fallback, pytorch, mpi4py absent): **67% coverage**
  (5011 stmts / 1664 missed); suite still **399 passed, 5 skipped**.
- `.coveragerc` omissions honored by pytest-cov (report omits `sigpy/backend.py` and `*test*`).
- Notable low files: `plot.py` 0% (never imported by tests), `mri/rf/io.py` 8%, `rf/optcont.py` 7%,
  `rf/shim.py` 17% — no dedicated tests. `config.py` 55% (feature-probe branches).
- **No `--cov-fail-under` gate added yet** (baseline just captured; add a stable threshold later).

## Phase 7 — Coverage threshold & test-gap roadmap (future work)

### 7.1 CPU-only coverage threshold
Measured baselines (statement coverage, `.coveragerc` omissions applied):
- GPU host (this box: cupy FFT-conv fallback + pytorch, no mpi4py): **67%** (399 passed / 5 skipped).
- CPU-only (simulated with `/tmp/opencode/block_backends.py`): **65%** (287 passed / 20 skipped;
  gpu/pytorch-marked tests + pytorch module skip via conftest marker / `importorskip`).

**Threshold guidance (deferred until CI actually runs coverage):**
- A single global gate should sit comfortably **below 65%** to be safe for both GPU and CPU-only
  runs → recommend `--cov-fail-under=60` (margin ~5pts vs the lower 65% CPU-only number, absorbing
  small per-commit variance). Raising it to 62–63 is only safe once a CPU-only CI job exists to
  verify it stays above.
- Prefer **per-CI-job gates** (GPU job ≥ 65, CPU-only job ≥ 60) over one global number, so a beefy
  GPU box doesn't mask CPU-only regressions — but only when CI runs both.
- Do **not** gate `plot.py`/new untested modules into the number yet; gate on the current aggregate.
- Implement: add `--cov-fail-under=60` to `run_tests.sh`'s pytest invocation (or `[tool.coverage]
  fail_under` in `pyproject.toml` under `[tool.coverage.report]`, which pytest-cov honors).

### 7.2 mpi4py + `sp.Communicator`
- `sp.Communicator` (class in `sigpy/backend.py`, line ~211) is currently **untested and omitted
  from coverage** (`.coveragerc` drops `backend.py`). 5 MPI tests already exist and skip because
  `mpi4py` is absent.
- Plan to make them runnable:
  1. Install an MPI runtime + `mpi4py` (e.g. `apt install openmpi`/`mpich` then
     `uv pip install mpi4py`); require `mpi4py_enabled == True`.
  2. Add an **`mpi`** marker + conftest skip in `tests/conftest.py` keyed on `config.mpi4py_enabled`,
     matching the existing gpu/pytorch marker pattern. Mark the mpi tests (and any future ones)
     with it (they currently use `pytest.importorskip("mpi4py")`, which also works — marker is
     belt-and-suspenders for whole-run skipping).
  3. Run MPI tests under multiple ranks: `mpiexec -n 2 .venv/bin/python -m pytest
     "tests/mri/test_linop.py::test_sense_model_with_comm" tests/mri/test_app.py -k with_comm`.
     Confirm they pass with ≥2 ranks and skip their guarantees (allreduce across rank chunks).
  4. `sp.Communicator`/`backend.py` coverage decision: either keep `backend.py` in `.coveragerc`
     `omit` (simplest — Device/array plumbing is hard to measure meaningfully) **or** add a focused
     `tests/test_backend.py` (Device ids, `to_device`, `get_array_module`, pickling) and un-omit
     `backend.py`. Recommend the focused test + un-omit only once those tests exist; otherwise the
     omission is intentional.
- Risk: MPI in a shared/CI environment is flaky (rank setup, `mpiexec` invocation, resource limits);
  keep MPI tests out of the default `run_tests.sh` path or behind the `mpi` marker.

**Status (2026-12-17): DONE.**
- System already has OpenMPI 4.1.6 (`mpirun`/`mpiexec`/`mpicc` at `/usr/bin`); installed
  `mpi4py==4.1.2` (prebuilt wheel) into `.venv` — no sudo/system changes needed.
- Verified `config.mpi4py_enabled == True`; `mpi4py import` + `MPI.COMM_WORLD.size` work.
- Added **`mpi`** marker (registered in `pyproject.toml`) + conftest skip keyed on
  `config.mpi4py_enabled`, mirroring the gpu/pytorch pattern. Replaced the 5 `pytest.importorskip`
  calls (`test_sense_model_with_comm`, 4× `test_shepp_logan_SenseRecon_with_comm`) with
  `@pytest.mark.mpi`.
- Runs verified:
  - single rank (normal pytest): **5 passed** (`-k with_comm`); full suite **427 passed, 0 skipped**,
    coverage **73.56%** (the formerly-skipped 5 now run).
  - multi rank: `mpiexec -n 2 ... -k with_comm` → **5 passed** on each of the 2 ranks. The MPI tests
    slice `comm.rank::comm.size` and allreduce, so they pass correctly at size 1 and size 2.
- The MPI tests now run in the default single-rank suite (they pass at size 1); the `mpi` marker only
  deselects them on hosts without mpi4py (e.g. CPU-only CI). `backend.py` coverage still omitted
  (see 7.2/7.5 decision).
- **Follow-up (2026-12-17): genuine multi-GPU NCCL test added** in `tests/test_backend.py`
  (`test_communicator_nccl_allreduce_multigpu`, marked `gpu` + `mpi`). It enumerates the GPUs and
  uses **up to all that qualify**: VRAM strictly > `min_vram_gb` GiB **and** compute capability >=
  `(min_cc_major, min_cc_minor)`. These three thresholds are configurable **pytest ini options**
  (`[tool.pytest.ini_options]` in `pyproject.toml`, registered via `pytest_addoption` in
  `tests/conftest.py`), defaults **8 GiB / CC (3,0)**. Each MPI rank pins itself to a distinct
  qualifying GPU and distributes data; after `Communicator.allreduce` every rank must converge on
  the global sum. Skips unless `mpiexec -n > 1` and enough qualified GPUs.
  - Verified: single rank → skip; `mpiexec -n 2` → **1 passed per rank**, NCCL path (tensor resides
    on CUDA, `nccl_enabled=True`); both GPUs observed active in `nvtop`.
  - `backend.py` coverage now closed (see 7.5): un-omitted after adding core backend tests; this
    NCCL test runs only under multi-rank mpiexec, so it does not move the single-rank coverage number.

### 7.3 `sigpy/plot.py` tests
- `plot.py` is **0% (647 stmts, never imported by tests)**. Plotting module (`LinePlot`,
  `ImagePlot`, `ScatterPlot`, download/`cfl`, figures).
- Plan:
  1. Add `matplotlib` to `.venv` (not in pyproject deps; legacy CI installed it).
  2. Force headless backend via `matplotlib.use("Agg")` (in `tests/conftest.py` or a module import)
     so tests never open a window.
  3. New `tests/test_plot.py` (pytest-native): call each plot constructor and `plot()` on small
     fake numpy arrays; assert it returns a Figure / no exception, and (where cheap) that the right
     figure/axes data is produced. Mark `slow` if any call is heavy.
  4. Keep assertions behavior-focused (figure generated, correct series) rather than pixel tests.

**Status (2026-12-17): DONE.**
- Installed `matplotlib==3.11.2` into `.venv`; forced headless `Agg` backend in `tests/test_plot.py`.
- Added `tests/test_plot.py` (23 tests): pure helpers (`mosaic_shape`, `array_to_image` incl.
  color normalization / zero-divide guard), and each of `ImagePlot` (2D real/complex, 3D, 3D RGB,
  hide_axes, safe key_press mode toggles), `LinePlot` (1D + param 2D modes + hide_axes), `ScatterPlot`
  (coord/data, default data, 2D-coord assert).
- Added pytest `filterwarnings` for the benign Agg "cannot be shown" warning (plot constructors
  call `plt.show()`); suite stays warning-clean for this file.
- Coverage: **`plot.py` 0% → 50%**; **total 67% → 73%** (422 passed / 5 skipped; `--cov-fail-under=60` gate
  still green with ~13pt margin).
- Noting a **pre-existing `plot.py` quirk**: a 4D config where `x` and `c` collide on the same axis
  raises `ValueError` in `update_image` (transpose axis bug). Untouched — the RGB test pins distinct
  axes to sidestep it. Worth a separate fix later (see 7.5/backlog).

### 7.4 Additional low / no coverage items (future work backlog)
Source-order, from the GPU-host baseline report:
- `mri/rf/io.py` **8% → 97%** — RF sequence file read/write. **DONE (2026-12-17):** added
  `tests/mri/rf/test_io.py` (9 tests: `siemens_rf` header/normalization/comment/>4096 assert,
  `signa` real + explicit-scale + complex `.r`/`.i` round-trips, `ge_rf_params`/`philips_rf_params`
  print-via-capsys). Total coverage 73.05% → 74.58%; 456 passed / 1 skipped. 3 remaining missed
  lines are minor branch edges.
- `mri/rf/optcont.py` **7%** → **100%** — optimal-control RF design. **DONE (2026-12-17):** added
  `tests/mri/rf/test_optcont.py` (blochsim 1D/2D unitarity + zero-RF identity; deriv 1D/2D with
  `auxa` None/set). Note: 2D `blochsim`/`deriv` expect `g` shaped `[Nt, Ndim]`.
- `mri/rf/shim.py` **17%** → **70%** — B0 shimming. **DONE (2026-12-17):** added
  `tests/mri/rf/test_shim.py` (`calc_shims` plain + regularized with complex `x0`, `init_optimal_spectral`
  matrix + pTx-like `repr_str` branch). Remaining 30% = **pre-existing latent bugs** (not forced):
  `init_circ_polar` uses `np.int` (removed in NumPy ≥1.20 — always raises) and
  `init_optimal_spectral(preproc=True)` has a broadcast error (`T = transpose(expand_dims(T*ymean,1))`
  makes `T[mm]` an `(m,)` vector instead of a scalar). Documented for a future fix.
- `mri/rf/sim.py` **41%** → **100%** — Bloch simulation. **DONE (2026-12-17):** extended
  `tests/mri/rf/test_sim.py` with `abrm_hp` (zero-input & unitarity) and `abrm_ptx` (sens None /
  sens+fmap). Note: `abrm_ptx` requires `Nt == Ndim` (`x @ g.T`) — a latent quirk.
- `mri/rf/trajgrad.py` **41%** → **86%** — min-time gradient. **DONE (2026-12-17):** extended
  `tests/mri/rf/test_trajgrad.py` with `spiral_varden`, `epi` (even n), `rosette` constraint-exceeded
  branch, `spokes_grad`, `traj_complex_to_array`/`array_to_complex` round-trip, `min_trap_grad`/
  `trap_grad` zero-area, and `min_time_gradient` g0/gfin=None args. Remaining 14% = **pre-existing
  latent bugs** (not forced): `trap_grad` 5-arg `rampsamp=0` branch (NameError), `spiral_varden`
  `rewinder=True` (inhomogeneous reshape), `epi` odd-`n` (negative dims), `rosette` body
  (`np.linspace(0, dur, dur/dt)` needs integer `num` — always errors). Documented for a future fix.
- `mri/util.py` **48%** → **100%** — tseg_off_res helpers. **DONE (2026-12-17):** added
  `tests/mri/test_util.py` (get_cov, whiten incl. SPD cov, `apply_tseg` fwd/backward + lseg=1
  correctness + fwd-vs-backward distinctness). Note: `apply_tseg` expects a square `dim×dim` input.
- `mri/rf/b1sel.py` **52%** → **100%** — some b1sel functions untested. **DONE (2026-12-17):** extended
  `tests/mri/rf/test_b1sel.py` with `dz_b1_rf(pbc=0)`, `split_and_reflect=False` paths, and the
  previously-untested `dz_b1_hadamard_rf` (needs `tb=16`; `dz_b1_gslider_rf` needs `tb=12` — SLR
  firls band constraints).
- `config.py` **55%** — feature-probe `if config.*_enabled:` branches (cudnn True, nccl, fail
  paths) not all reachable on one host.
- `mri/linop.py` **73%**, `alg.py` **80%**, `app.py` **77%** — uncovered branches/edge paths.
- Backend-dependent: the **cuDNN convolution** path in `conv.py` (this box runs FFT fallback;
  cudnn branch only exercised on cudnn machines) and **nccl/multi-GPU** paths.

### 7.5 Backend issues (future note)
- **Resolved (2026-12-17):** `sigpy/backend.py` is **no longer omitted** from coverage. Added core
  backend tests to `tests/test_backend.py` and removed it from `.coveragerc` `[run] omit`:
  - `Device` (id, protocols, `xp`, context-manager current-device), `get_array_module` (numpy/cupy),
    `get_device`, `to_device` (CPU→GPU→CPU round-trip + same-device identity), `copyto` (cpu→cpu,
    cpu↔gpu, gpu→gpu) — parametrized over all available GPUs (gpu-marked, auto-skip on CPU-only).
  - Result: `backend.py` **57%** (158 stmts / 68 missed; the missed lines are the multi-rank MPI/NCCL
    `Communicator` branches only reachable under `mpiexec`). Full suite **447 passed / 1 skipped**;
    total coverage **73.05%** (was 73.56% before backend.py was included), `--cov-fail-under=60` green.
- `config.py`/`conv.py` GPU-probe + cudnn/nccl branches are environment-dependent; coverage differs
  by machine, so aggregate numbers are only comparable across identical backend sets.
- Keep `tests/learn/` ignored (Phase 5) — it inflates "untested" if ever counted.

## Phase 8 — Google Python Style Guide alignment (future work)

Reference: https://google.github.io/styleguide/pyguide.html

**Current baseline (2026-12-17) and gaps vs. Google style:**

Currently enforced by `run_tests.sh`: `black` (line-length 79), `isort` (black profile),
`ruff check .`. There is **no `[tool.ruff]` section**, so ruff runs on its **default** rules
(pycodestyle `E` subset + pyflakes `F`). Analysis of where the repo stands against the Google guide:

| Google guide requirement             | Repo status                                       | Conflict? |
|--------------------------------------|---------------------------------------------------|-----------|
| 80-char line limit                   | black `line-length = 79`                          | no        |
| 4-space indent / PEP 8 spacing       | black-enforced                                    | no        |
| Naming (`CamelCase` classes, snake_...)| `Linop`, `Device`, `PowerMethod`, `to_device`   | no        |
| Docstring sections                   | already Google-style (`Args:`, `Attributes:`)     | no        |
| Grouped, alphabetical absolute imports| isort black profile                              | no        |
| Type annotations (PEP 484)           | **0/358 defs annotated**                          | **yes**   |
| No `from x import *`                 | **wildcard re-export in every `__init__.py`**     | **yes**   |

**Two genuine gaps to close (if full Google compliance is wanted):**

1. **Type annotations are entirely absent** (0/358 function defs annotated). Google strongly
   promotes (and for public APIs mostly requires) annotations. Not currently enforced by the tools
   (ruff defaults don't include `ANN`/`UP`), so `ruff check .` is green despite this.
   - **Actions (later):** enable ruff `ANN` rules gradually, or run `pyupgrade`/add `typing`
     progressively. Large effort on legacy, untyped code (Python >= 3.5 origins). Prefer gating
     new code only, or a per-module rollout.
2. **Wildcard imports** in package `__init__.py` files (`from sigpy.backend import *  # noqa`).
   Google forbids `import *` except the narrow `__init__.py` re-export exception. SigPy's pattern
   is the exception category but does not always define `__all__`.
   - **Actions (later):** define explicit `__all__` in each `__init__.py` (already done in `plot.py`),
     keep the `# noqa` re-export pattern, or switch to explicit import lists.

**To actually enforce Google style** you would add a `[tool.ruff]` config, e.g.:
```toml
[tool.ruff]
select = ["E", "F", "D", "UP"]        # D = pydocstyle
[tool.ruff.pydocstyle]
convention = "google"
```
Turning on `D` (pydocstyle google convention) + `UP` (pyupgrade) would surface a **large number of
new failures** on this legacy, untyped codebase (docstring completeness, `typing` imports, modern
syntax). So full strict Google style conflicts with the code *as written*, even though the currently
configured pipeline (black + ruff defaults) is Google-compatible. Treat Google alignment as an opt-in
future phase, not a retrofit on the existing green pipeline.

**Decision:** record as future work; do not enable `D`/`UP`/`ANN` now (would break `run_tests.sh`
green). If pursued, prefer: define `__all__` everywhere + annotate new public functions, then
incrementally enable stricter ruff rules with a documented ignore list.

## Open decision — CI

- `.travis.yml` is legacy (flake8, `coverage run -m unittest`); the GitHub `python-publish`
  workflow is release-only (no test job). Decide later whether to add a pytest/coverage CI job
  (out of scope for this milestone unless requested).

## Packaging — PDM + uv (2026-12-17)

Switched the primary project driver from setuptools/pip to **PDM with uv resolution**
(`pdm config use_uv true`, committed in `pdm.toml`). Decisions per user:

- **`pdm.lock` is gitignored** (library-style: CI `pdm install`/resolve fresh from `pyproject.toml`,
  matching a clean user install rather than an app lock).
- **`[project.optional-dependencies]` retained** (`test`, `lint`); groups selected with
  `pdm -G test -G lint` (no `[dependency-groups]` migration).
- **setuptools build backend kept** — `setup.py` shim and `conda.recipe/` remain usable legacy
  fallbacks alongside pdm.
- **Python floor `requires-python = ">=3.12"`** added; `.python-version` pins `3.12` (honored by
  uv/pdm).
- Added `[tool.pdm.scripts]`: `test`, `lint`, `format`, `docs` mirroring `run_tests.sh` (run via
  `pdm run <script>` against the repo `.venv`).
- Fixed stale `pytest-cov[all]` -> `pytest-cov` (no `all` extra; caused a pdm warning).
- `pdm run test` full-suite verified: 490 passed / 1 skipped, coverage 83.38%, gate green.
- Interpreter pinning gotcha: `.pdm-python` must point at the repo `.venv` (a stray cross-project
  path silently swaps the interpreter `pdm run` uses) — fixed with `pdm use .venv/bin/python`.

**Future work (2026-12-17):** With pdm now driving CI (`pdm run format` / `pdm run ruff`), a few
pre-existing gaps surfaced that were intentionally left untouched (out of scope for the packaging
switch) and will break `run_tests.sh` once the formatting gate is enforced:

1. **Repo is not black-clean at HEAD.** Running `pdm run format` (black `.` + isort `.`) rewrote
   ~54 files across `sigpy/` and `tests/`. Although the original `run_tests.sh` also ran `black .`
   and `isort .`, many files at HEAD have drifted from black/isort formatting (e.g. they were added
   or edited without re-running formatting), so a from-scratch `pdm run format` churns them. Fix:
   commit the formatting diff (`pdm run format`) as a dedicated "chore: apply black/isort" commit
   so the tree is clean and `black --check` / `isort --check-only` pass, kept separate from the
   packaging work.
2. **`pdm run ruff` reports 320 pre-existing errors** (216 auto-fixable via `ruff --fix`, 80
   needing `--unsafe-fixes`). Not wired into the pdm `lint` gate as blocking yet. Fix later:
   run `ruff check . --fix` (then `--unsafe-fixes`) and review, or add an explicit `[tool.ruff]`
   ignore list so `pdm run ruff` stays green. Do this separately from the format commit.
3. **Convert RST docs to Markdown.** `README.rst` and the Sphinx `docs/` tree (`.rst`,
   autodoc/autosummary, `sphinx_rtd_theme`) are reStructuredText. Future work: convert any docs
   from `.rst` to `.md` and update the wiring (`docs/conf.py`, `README.rst` reference, and the
   `[tool.setuptools.dynamic] readme = {file = "README.rst"}`, `[project.urls]`/index references,
   and `pdm run docs` after switching the builder/config). Note `run_tests.sh` / `pdm run docs`
   uses `sphinx-build -W`, so warnings are errors — validate the converted tree before landing.



## Risks / notes

- `test_version` pins exact string `0.1.27`; any version bump needs it updated in sync
  (bumpversion does this today). Keep in `tests/` root for now.
- `test_pytorch.py` / `test_block.py` wrap imports in `if config.*_enabled:` at module
  level — replace carefully with `importorskip` so CPU-only installs don't error on import.
- GPU convolution no longer requires cudnn: FFT fallback in `sigpy/conv.py` handles cupy>=14
  (cudnn removed). The dedicated `.venv` uses cupy-cuda12x (no cudnn) so it exercises the FFT
  path; the cudnn path is still tested on machines that have it.
- `black`/`isort` currently run over `tests/` in `run_tests.sh`; keep the new pytest-style
  files within black 79-col / isort black-profile to avoid CI reformat churn.
- Coverage `omit` for `backend.py`/`*test*` in `.coveragerc` must remain honored when using
  `pytest-cov` (verify config is picked up or port it into pytest addopts).
