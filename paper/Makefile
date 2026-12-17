# Build of the manuscript and its Supplementary Information.
#
#   make            both PDFs from the files in generated/ and figures/ (no data needed)
#   make numbers    recompute every number, table, chart and supplementary document (needs the data and the session
#                   record; about 20 minutes for the 1,000 bootstrap resamples)
#   make count      word counts of the parts that journals limit
#
# The two documents cite each other's sections and tables (package xr-hyper), so each is compiled with the other's
# .aux file in place: supplement, main, supplement.
TECTONIC ?= tectonic
# The analysis scripts run from the folder above this one, so these two paths are relative to that folder.
PY       ?= .venv/bin/python -I
PYFIG    ?= python -I

all: main.pdf supplement.pdf

main.pdf supplement.pdf: main.tex supplement.tex preamble.tex refs.bib sections/*.tex generated/*.tex generated/*.txt figures/*.pdf
	$(TECTONIC) --keep-intermediates --keep-logs supplement.tex
	$(TECTONIC) --keep-intermediates --keep-logs main.tex
	$(TECTONIC) --keep-intermediates --keep-logs supplement.tex

numbers:
	cd .. && $(PY) paper/analysis/make_numbers.py --boot 1000 && $(PY) paper/analysis/tex.py && $(PY) paper/analysis/si.py \
	  && $(PYFIG) paper/analysis/figures.py

count:
	cd .. && $(PY) paper/analysis/wordcount.py

clean:
	rm -f *.aux *.log *.out *.bbl *.blg *.toc *.spl *.xdv

.PHONY: all numbers count clean
