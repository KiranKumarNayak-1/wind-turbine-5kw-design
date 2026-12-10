.PHONY: all design test report clean
all: design report
design:        ## run the full design: results, figures, STEP/STL CAD, LaTeX macros
	python run_design.py
test:          ## verification suite
	python -m pytest -q
report: design ## build report/report.pdf (needs XeLaTeX)
	cd report && xelatex -interaction=nonstopmode report.tex && xelatex -interaction=nonstopmode report.tex
clean:
	rm -f report/*.aux report/*.log report/*.out
