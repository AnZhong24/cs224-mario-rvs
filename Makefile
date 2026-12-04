PYTHON ?= python
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: audit fit baseline submission report
audit:
	$(PYTHON) -m experiments.audit
fit:
	$(PYTHON) -m experiments.train --method rvs --seed 3601
baseline:
	$(PYTHON) baseline/verify.py baseline/pretrained.pt
submission:
	$(PYTHON) -m experiments.verify_submission
report:
	mkdir -p build/report
	cd reports/source && pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../../build/report report.tex
	cd reports/source && pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../../build/report report.tex
	cd reports/source && pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../../build/report short_report.tex

WORKERS ?= 4
.PHONY: heldout slides
heldout:
	$(PYTHON) -m experiments.heldout --workers $(WORKERS) --output build/heldout.json
	$(PYTHON) -m experiments.heldout_figure --records build/heldout.json --output build/heldout-figure
slides:
	mkdir -p build/slides
	cd presentation && pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../build/slides slides.tex
	cd presentation && pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../build/slides slides.tex
