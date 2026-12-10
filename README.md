# 5 kW Pitch-Regulated Wind Turbine: Aerodynamic, Structural and Drivetrain Design

A complete preliminary design of a three-bladed, upwind, variable-speed **5 kW horizontal-axis wind turbine**, from blade
aerodynamics to foundation, with a parametric 3D CAD model and a technical report. Everything is generated from one
set of inputs (`src/windturbine/config.py`) by one command.

<p align="center">
  <img src="results/figures/cad_02_front.png" width="42%" alt="Upwind view of the rotor">
  <img src="results/figures/cad_01_isometric.png" width="33%" alt="CAD assembly">
</p>

**Full write-up: [`report/report.pdf`](report/report.pdf)** (10 pages, equations, figures, references).

## Headline results

| | |
|---|---|
| Rotor | 3 blades, R = 2.51 m (5.02 m dia.), SG6043 airfoil, design TSR 5.5 |
| Rated operation | 5 kW at 10 m/s, 209 rpm, C<sub>p</sub> = 0.458 (BEM, with roughness penalty) |
| Control | Variable speed at optimum TSR below rated, pitch-to-feather above rated |
| Energy yield | 13.2 MWh/yr, capacity factor 30 % (6 m/s Rayleigh site, 95 % availability) |
| Blade | UD glass/epoxy spar caps sized for a 50-year parked gust; tip deflection 395 mm vs 622 mm tower clearance |
| Tower | CHS 355.6 x 6.3 mm S355, 12 m, utilisation 0.80 |
| Foundation | 2.6 x 2.6 x 0.8 m gravity block, overturning safety factor 1.52 |
| Drivetrain | Direct-drive PMG, 253 N m; 35 mm shaft, fatigue safety factor 2.37 (DE-Goodman) |
| Bearings | Required dynamic rating C >= 10.9 kN (front) / 3.9 kN (rear), 20 years at 95 % reliability |
| Dynamics | Tower 1P crossing at 4.6 m/s and blade 3P crossing at 4.7 m/s, so a rotor-speed **skip band** is recommended |

Numbers are produced by the code, not typed in: `results/results.json` and `report/results_macros.tex` are regenerated on every run.

## What is in the repo

```
run_design.py            one command: design -> results.json, figures, STEP/STL, report macros
src/windturbine/
  config.py              every assumption in one place (a reviewer can audit them here)
  polars.py              NeuralFoil airfoil polars + Viterna post-stall extension, Reynolds-dependent
  bem.py                 BEM solver (Ning 2014 guaranteed-convergence form, Prandtl tip/hub, Buhl correction)
  rotor.py               Schmitz blade design, rotor sizing, power curve, pitch schedule, Weibull AEP
  structures.py          blade spar + bolts, tower, foundation, Campbell, shaft fatigue, bearing life
  pipeline.py            end-to-end chain used by everything below
  cad.py                 parametric CadQuery model -> STEP/STL
  figures.py, render.py  all plots and CAD renders
tests/test_design.py     18 verification tests
cad/                     STEP + STL of blade, hub, nacelle, shaft, tower, foundation and full assembly
results/                 results.json and all figures
report/                  report.tex, report.pdf
```

## Run it

```bash
pip install -r requirements.txt
python run_design.py          # about 1 minute
python -m pytest -q           # verification (about 1 minute)
make report                   # rebuild the PDF (needs XeLaTeX)
```

Change any input in `config.py` (rated power, tip-speed ratio, tower height, site wind, materials) and re-run:
the rotor is re-sized, the structure is re-selected, the CAD is rebuilt and the report numbers update.

## How it was checked

A model that cannot be checked is only a plausible-looking script, so the test suite targets physics and hand calculations:

- **Betz limit:** an ideal, drag-free rotor approaches but never exceeds C<sub>p</sub> = 16/27, with axial induction near 1/3 and C<sub>t</sub> near 8/9.
- **Closed-form mechanics:** cantilever moment (qL²/2) and deflection (qL⁴/8EI) integrals match the analytical solutions.
- **Independent re-derivation:** the shaft fatigue factor is recomputed from Shigley's equations inside the test, separately from the module.
- **Statistics:** the Weibull density is normalised and has the right mean; AEP of a constant power equals hours times power.
- **Design consistency:** rated power is reached at rated wind and never exceeded; the chosen tower is the lightest section that passes; all CAD solids are valid.

## Honest limitations

This is a **preliminary design study**, not a certified design. In particular:

- BEM is steady, uniform, axial flow (no yaw, shear, turbulence or dynamic inflow). The roughness effect is a single drag factor of 1.3.
- The blade is sized for flap bending only (no edgewise, buckling, shear web, adhesive joint or fatigue), so the 5.4 kg blade mass is a **lower bound**.
- Loads are a simplified subset of IEC 61400-2; no aeroelastic simulation. Gyroscopic and brake-torque values are stated assumptions.
- Tower and weld fatigue, soil bearing and sliding are not assessed. Nacelle and generator masses are estimates.
- Bearing selection stops at the required rating; it is not checked against a catalogue.
- The CAD is outer-mould-line geometry (the root region r < 0.75 m blends into a circular root and carries about 5.6 % of rotor power), not a manufacturing model.

Natural extensions: a Cp-TSR-pitch controller with the skip band, an OpenFAST aeroelastic model, a PMG electromagnetic design, and FEA of the blade-root joint.

## References

Ning (2014) BEM solution method, *Wind Energy* 17(9); Buhl (2005) NREL/TP-500-36834; Viterna & Janetzke (1982) NASA TM-82944;
Giguère & Selig (1997) low-Re airfoils for small HAWTs, *Wind Engineering* 21(6); Sharpe (2025) NeuralFoil, arXiv:2503.16323;
Budynas & Nisbett, *Shigley's Mechanical Engineering Design*; ISO 281:2007; IEC 61400-2:2013; EN 1993-1-1.

## License

MIT, see `LICENSE`.

## Author

**Kiran Kumar Nayak**, Mechanical Engineering  
GitHub: [@KiranKumarNayak-1](https://github.com/KiranKumarNayak-1) | Email: kirankumarnayak848@gmail.com
