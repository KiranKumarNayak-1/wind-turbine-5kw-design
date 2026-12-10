#!/usr/bin/env python3
"""Run the full 5 kW wind-turbine design and regenerate figures + results.json.

Usage:  python run_design.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from windturbine import pipeline          # noqa: E402
from windturbine.figures import make_all, export_results   # noqa: E402
from windturbine.report_macros import write_macros          # noqa: E402
from windturbine import cad, render                         # noqa: E402

if __name__ == "__main__":
    S = pipeline.run(verbose=True)
    make_all(S, os.path.join(HERE, "results", "figures"))
    export_results(S, os.path.join(HERE, "results", "results.json"))
    write_macros(S, os.path.join(HERE, "report", "results_macros.tex"))
    cad.export_all(S, os.path.join(HERE, "cad"))
    render.render_all(os.path.join(HERE, "cad"), os.path.join(HERE, "results", "figures"), S)
    print("\nWrote results/, cad/ (STEP + STL), figures and report/results_macros.tex")
