PAPER := CFEM_USENIX27_R28
PYTHON ?= python
OUT ?= ../../cfem-paper-build
LATEX = pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$(OUT)" $(PAPER).tex

.PHONY: all draft submission submission-check submission-check-test clean

all: submission

submission-check-test:
	$(PYTHON) -B -m unittest -q test_submission_ready.py

submission-check: submission-check-test
	$(PYTHON) -B check_submission_ready.py $(PAPER).tex

submission: submission-check
	$(MAKE) draft

# Keep generated files outside the tree checked by SHA256SUMS.txt.
draft:
	mkdir -p "$(OUT)"
	$(LATEX)
	cd "$(OUT)" && BIBINPUTS="$(CURDIR):$${BIBINPUTS}:" bibtex8 -8 $(PAPER)
	$(LATEX)
	$(LATEX)
	$(LATEX)

clean:
	test -n "$(OUT)"
	rm -f $(foreach ext,aux bbl blg log out toc pdf,"$(OUT)/$(PAPER).$(ext)")
