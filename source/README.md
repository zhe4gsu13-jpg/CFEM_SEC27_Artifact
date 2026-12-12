# CFEM reference manuscript

The [reference manuscript](CFEM_USENIX27_R28.tex) describes the
[experiments and certificates](../artifact/README.md) in this repository.
The LaTeX source uses the PDFs in `figures/` and includes the table text inline.
The verification scripts compare generated tables with the files in `tables/`.

## Build the PDF

Use GNU Make, Python 3, and a TeX Live installation with pdfLaTeX, BibTeX8
and the packages listed in the manuscript preamble. Run from the repository
root.

```sh
make -C source submission
```

The build runs the link tests, checks that the Open Science appendix uses
the public CFEM repository address, and compiles the reference PDF. This
check is local and does not test website availability or archival status.

The PDF is written to `../cfem-paper-build/CFEM_USENIX27_R28.pdf` relative
to the repository root. Keep output outside the checkout so that repository
checksum verification continues to pass. To change the destination, pass
an absolute directory with `OUT=/path/to/build` to both build and clean.

| Command from repository root | Effect |
| --- | --- |
| `make -C source submission-check` | Run the link tests and check the manuscript without compiling. |
| `make -C source draft` | Compile without the link check. |
| `make -C source clean` | Remove the PDF and its LaTeX build files from the output directory. |
