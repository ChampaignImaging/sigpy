# AGENTS.md

SigPy: signal processing / iterative reconstruction for NumPy (CPU) and CuPy (GPU), with MRI domain submodules. Python >= 3.5.

## Build, lint, test

Everything is driven from the repo root by `run_tests.sh` (the same script CI runs). Order matters:

```bash
bash run_tests.sh   # black . && isort . && ruff check . && coverage run -m unittest && sphinx-build -W docs docs/_build/html
```

- **Tests are `unittest`, not pytest** (pytest is only listed as an optional extra and is not used). The full suite is `coverage run -m unittest`, which discovers the `tests/` package.
- Run just the source-unrelated code: `python -m unittest tests.test_conv` (or `tests.mri.test_app`), or `python -m unittest discover -s tests`.
- Formatting: **black with `line-length = 79`**, **isort `profile = "black"`** (pyproject.toml). `ruff check .` has no autofix; apply fixes manually.
- Docs: Sphinx (`.rst`, autodoc/autosummary) under `docs/`. `run_tests.sh` builds with `sphinx-build -W`, so **warnings are errors** — regenerate cleaned docs with `rm -rf docs/generated/` if you see stale generated content.

## CPU/GPU testing quirk

Feature flags are probed at import in `sigpy/config.py` (`cupy_enabled`, `mpi4py_enabled`, `pytorch_enabled`, etc.). Many tests iterate over devices based on `config.cupy_enabled`, so **GPU test paths only run when cupy is installed** — a CPU-only environment passes the same suite while silently skipping GPU branches. `backend.Device` abstracts numpy (id `-1`) and cupy (id `>= 0`).

## Core architecture (understand before editing)

Layered API, all in `sigpy/`:
- `backend.py` — `Device` abstraction unifying numpy/cupy; array module via `device.xp`.
- `linop.py` — linear operators; `prox.py` — proximal operators; `alg.py` — iterative algorithms; `app.py` — problems wiring Linop+Prox+Alg together.
- `conv.py`, `fourier.py`, `interp.py`, `wavelet.py`, `thresh.py`, `util.py`, `block.py`, `sim.py`, `pytorch.py`.
- Domain submodules: `sigpy/mri/` (recon, incl. `rf/` for pulse design) accessed as `sigpy.mri.*`; `tests/mri/` and `tests/learn/` mirror this layout.

Keep new CPU functions and classes device-agnostic (operate on `xp`), matching the existing pattern.

## Versioning gotcha

The version string is **duplicated across four files**: `sigpy/version.py`, `tests/test_version.py` (asserts the exact string), `conda.recipe/meta.yaml`, and `docs/conf.py`. Don't bump them by hand — `setup.cfg` configures `bumpversion` to update all four and tag/commit. `pyproject.toml` derives the package version dynamically from `sigpy.version.__version__`.

## Release / distribution

- PyPI publish workflow (`.github/workflows/python-publish.yml`) triggers on GitHub release; vanilla CI is the legacy `.travis.yml` (still references `bash run_tests.sh`).
- `conda.recipe/` is the conda build; `setup.py` is a thin `setup()` shim (all config lives in `pyproject.toml`/`setup.cfg`).
- `.coveragerc` omits `sigpy/backend.py` and `*test*` from coverage.

## Git & strong preferences

These rules come from the user's global `instructions.md`; obey them for this repo too.

- **NEVER merge to / touch `main` or `master`**, **never push to `origin`**, and **commit only on a branch whose name contains `opencode`** (current work branch is `ccdev_opencode`). If no suitable branch exists, create `git checkout -b <newname>_opencode_<datetimestamp>`. This repo's `origin` points at GitHub (mikgroup/sigpy); do not push to it.
- **ALWAYS ask permission before committing** — use the `question` tool and wait for explicit approval; never commit unprompted, even for trivial fixes. Keep working on `ccdev_opencode` only.
- **ALWAYS ask before overwriting any file/directory** (offer a timestamped backup first), before any `ssh`/non-local filesystem use, and before touching anything outside `~/src_opencode` or `/tmp` (GVFS mounts are never done by agents).
- Use the `question` pop-up panel when offering choices/preferences; keep the plan/todo in sync as you work.
- Keep the version-bump commit on its own if possible — release workflow expects bumpversion tags.
