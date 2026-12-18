set -e
rm -rf docs/generated/
# The pipeline mirrors the steps run by CI. Everything is routed through pdm
# (uv-backed resolution), which uses the repo .venv pinned by .python-version.
pdm run format
pdm run ruff
pdm run test
pdm run docs
