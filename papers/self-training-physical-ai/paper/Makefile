# Build the paper: `make` (Tectonic, a single binary: brew install tectonic) or `make latexmk` (TeX Live
# or MacTeX). `make figures` redraws the figures from the repository's results.
main.pdf: main.tex refs.bib figures/fig0_loop.pdf figures/fig1_schematic.pdf figures/fig2_e1.pdf figures/fig3_e1b.pdf
	tectonic main.tex

latexmk:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	cd ../../.. && for f in fig0_loop fig1_schematic fig2_e1 fig3_e1b; do \
		.venv/bin/python papers/self-training-physical-ai/paper/figures/$$f.py; done

# arXiv's source upload: main.tex, the bibliography already built (main.bbl: arXiv does not run
# BibTeX on a .bib) and the figures, in a tarball outside the repository's tracked files
# (../../../out/arxiv.tar.gz). Before uploading: the draft date line, and approval to publish.
arxiv: main.pdf
	rm -rf ../../../out/arxiv && mkdir -p ../../../out/arxiv/figures
	tectonic --keep-intermediates --outdir ../../../out/arxiv main.tex
	cp main.tex ../../../out/arxiv/
	cp figures/fig0_loop.pdf figures/fig1_schematic.pdf figures/fig2_e1.pdf figures/fig3_e1b.pdf \
		../../../out/arxiv/figures/
	cd ../../../out/arxiv && rm -f main.pdf main.aux main.log main.blg main.out \
		&& tar czf ../arxiv.tar.gz main.tex main.bbl figures
	@echo "-> out/arxiv.tar.gz"

clean:
	rm -f main.log main.blg main.aux main.bbl main.out

.PHONY: latexmk figures arxiv clean
