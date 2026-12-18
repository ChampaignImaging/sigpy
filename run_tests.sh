set -e
rm -rf docs/generated/
black .
isort .
ruff check .
pytest --cov=sigpy --cov-report=term-missing --cov-fail-under=60
sphinx-build -W docs docs/_build/html
