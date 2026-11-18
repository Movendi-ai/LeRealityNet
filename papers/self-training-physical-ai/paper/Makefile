# Build the paper: `make` (Tectonic, a single binary: brew install tectonic) or `make latexmk` (TeX Live
# or MacTeX). `make figures` redraws the figures from the repository's results.
main.pdf: main.tex refs.bib figures/fig0_loop.pdf figures/fig1_schematic.pdf figures/fig2_e1.pdf figures/fig3_e1b.pdf
	tectonic main.tex

latexmk:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	cd ../../.. && for f in fig0_loop fig1_schematic fig2_e1 fig3_e1b; do \
		.venv/bin/python papers/self-training-physical-ai/paper/figures/$$f.py; done

clean:
	rm -f main.log main.blg main.aux main.bbl main.out

.PHONY: latexmk figures clean
