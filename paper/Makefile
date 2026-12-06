paper.pdf: main.tex references.bib $(wildcard figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	mv main.pdf paper.pdf

clean:
	rm -f *.aux *.bbl *.blg *.log *.out main.pdf

.PHONY: clean

# Double-blind workshop build (strips author, affiliation, and repo URL).
anon: main.tex references.bib $(wildcard figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error -jobname=paper-anon '\def\anonymous{1}\input{main.tex}'
	bibtex paper-anon
	pdflatex -interaction=nonstopmode -halt-on-error -jobname=paper-anon '\def\anonymous{1}\input{main.tex}'
	pdflatex -interaction=nonstopmode -halt-on-error -jobname=paper-anon '\def\anonymous{1}\input{main.tex}'
	rm -f paper-anon.aux paper-anon.bbl paper-anon.blg paper-anon.log paper-anon.out

.PHONY: anon

# arXiv bundle: source, compiled bibliography and figures (arXiv compiles the .tex itself).
arxiv: paper.pdf
	pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
	bibtex main >/dev/null
	tar -czf arxiv-submission.tar.gz main.tex main.bbl references.bib figures
	rm -f *.aux *.blg *.log *.out main.pdf main.bbl

.PHONY: arxiv
