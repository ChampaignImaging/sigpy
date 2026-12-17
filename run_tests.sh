set -e
rm -rf docs/generated/
black .
isort .
ruff check .
pytest
sphinx-build -W docs docs/_build/html
