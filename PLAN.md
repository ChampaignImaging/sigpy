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

## Later (out of scope for milestone 1)

- Port `tests/mri/**` (~9 files incl. rf/) the same way.
- **`tests/learn/**` is currently dead code**: it imports `sigpy.learn`, which does not
  exist in the package, so it fails at collection. Fix or delete `tests/learn/` and remove
  the `--ignore=tests/learn` addopt when addressing it.
- Install `pytest-cov`/`coverage` and add `pytest --cov=sigpy` to `run_tests.sh`.
- Reconcile `.coveragerc` (omit `backend.py`, `*test*`) with pytest-cov.
- Decide whether to keep `coverage run -m unittest` as a fallback or remove.
- Consider CI: `.travis.yml` is legacy; python-publish workflow is release-only (no test job).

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
