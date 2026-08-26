PAPER=CFEM_USENIX27_R28

.PHONY: all draft submission submission-check submission-check-test clean

all: draft

draft: $(PAPER).pdf

submission-check-test:
	python -m unittest -q test_submission_ready.py

submission-check: submission-check-test
	python check_submission_ready.py $(PAPER).tex

submission: submission-check clean $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex $(PAPER).bib usenix-2020-09.sty figures/*.pdf
	pdflatex -halt-on-error $(PAPER).tex
	bibtex8 $(PAPER)
	pdflatex -halt-on-error $(PAPER).tex
	pdflatex -halt-on-error $(PAPER).tex
	pdflatex -halt-on-error $(PAPER).tex

clean:
	rm -f $(PAPER).aux $(PAPER).bbl $(PAPER).blg $(PAPER).log $(PAPER).out $(PAPER).toc $(PAPER).pdf
