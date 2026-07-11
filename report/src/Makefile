# Build the report with plain pdflatex + bibtex (no latexmk required).
# Usage:
#   make           -> build ../report.pdf and ../executive_summary.pdf
#   make clean     -> remove aux files
#   make distclean -> remove aux files and the published PDFs

PAPER = main
EXECUTIVE = executive_summary
LATEX = pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX = bibtex

SRC := $(PAPER).tex $(wildcard sections/*.tex) refs.bib

.PHONY: all clean distclean

all: ../report.pdf ../executive_summary.pdf

../report.pdf: $(SRC)
	$(LATEX) $(PAPER)
	$(BIBTEX) $(PAPER)
	$(LATEX) $(PAPER)
	$(LATEX) $(PAPER)
	mv $(PAPER).pdf $@

../executive_summary.pdf: $(EXECUTIVE).tex
	$(LATEX) $(EXECUTIVE)
	$(LATEX) $(EXECUTIVE)
	mv $(EXECUTIVE).pdf $@

clean:
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out $(PAPER).toc \
	      $(PAPER).blg $(PAPER).fls $(PAPER).fdb_latexmk \
	      $(EXECUTIVE).aux $(EXECUTIVE).log $(EXECUTIVE).out \
	      $(PAPER).pdf $(EXECUTIVE).pdf sections/*.aux

distclean: clean
	rm -f ../report.pdf ../executive_summary.pdf
