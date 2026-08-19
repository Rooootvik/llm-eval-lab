.PHONY: install data analysis test notebook all
install:
	pip install -e ".[dev]"
data:
	python scripts/generate_data.py
analysis:
	python scripts/run_analysis.py
notebook:
	python scripts/build_notebook.py
test:
	python -m pytest -q
all: data analysis notebook test
