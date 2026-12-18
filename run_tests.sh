set -e
rm -rf docs/generated/
black .
isort .
ruff check .
pytest --cov=sigpy --cov-report=term-missing
sphinx-build -W docs docs/_build/html
