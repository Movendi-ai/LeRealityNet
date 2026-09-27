# Build the paper: `make` (latexmk, from TeX Live or MacTeX) or `make tectonic` (a single binary).
main.pdf: main.tex refs.bib figures/fig1_schematic.pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

tectonic:
	tectonic main.tex

figures/fig1_schematic.pdf: figures/fig1_schematic.py
	cd ../../.. && .venv/bin/python papers/self-training-physical-ai/paper/figures/fig1_schematic.py

clean:
	latexmk -C main.tex

.PHONY: tectonic clean
