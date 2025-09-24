black --line-length=120 src/jepa_training/
flake8 src/jepa_training/ --max-line-length=120 --extend-ignore=E203
mypy --python-version=3.13 --ignore-missing-imports src/jepa_training/
