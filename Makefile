PYTHONPATH := src:scripts:.
PYTEST := PYTHONPATH=$(PYTHONPATH) pytest
PY := PYTHONPATH=$(PYTHONPATH) python

.PHONY: help install test test-data-free v49-data site poster report deck manifest verify

help:
	@echo "make install       install package and research dependencies"
	@echo "make test          full local test suite (requires market data)"
	@echo "make test-data-free data-free artifact tests"
	@echo "make v49-data      rebuild V49 and V21 website data"
	@echo "make site          build website/dist"
	@echo "make poster        rebuild A1 poster and QR"
	@echo "make report        rebuild 16-page report PDF"
	@echo "make deck          rebuild 15-slide deck"
	@echo "make manifest      regenerate provenance manifest"
	@echo "make verify        verify provenance manifest"

install:
	python -m pip install -e '.[dev,research]'
	python -m pip install -r requirements-deliverables.txt

test:
	$(PYTEST) -q

test-data-free:
	$(PYTEST) -q tests/test_v49_website.py tests/test_final.py tests/test_v49.py tests/test_scenario_lp.py tests/test_model.py

v49-data:
	$(PY) scripts/export_v49_website.py
	$(PY) scripts/export_v21_learning.py
	$(PY) scripts/export_v49_downloads.py

site:
	$(PY) scripts/build_presentation.py

poster:
	V49_SITE_URL=https://mohamedsamirx.github.io/rl-final-project-site/ $(PY) scripts/poster_assets.py
	V49_SITE_URL=https://mohamedsamirx.github.io/rl-final-project-site/ $(PY) scripts/build_v49_poster.py

report:
	$(PY) scripts/final_assets.py
	$(PY) scripts/final_report_build.py

deck:
	$(PY) scripts/final_deck.py
	soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx

manifest:
	$(PY) scripts/v27_manifest.py

verify:
	$(PY) scripts/verify_manifest.py
