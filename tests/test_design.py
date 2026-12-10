"""Verification tests: physics limits, closed-form checks and independent hand calculations.

Run with:  pytest -q
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from windturbine.config import Design, RHO                      # noqa: E402
from windturbine.bem import BladeGeometry, run_bem               # noqa: E402
from windturbine import structures as st                         # noqa: E402
from windturbine.rotor import weibull_pdf, annual_energy         # noqa: E402


class IdealPolar:
    """Drag-free, linear-lift airfoil (cl = 2 pi alpha, capped) for limit tests."""
    def __init__(self, cd=0.0):
        self.cd = cd

    def __call__(self, alpha, Re):
        a = (alpha + np.pi) % (2 * np.pi) - np.pi
        cl = np.clip(2 * np.pi * a, -1.4, 1.4)
        return cl, self.cd + 0.0 * a


def ideal_rotor(R=2.5, B=3, tsr=7.0, n=60, cl=1.0):
    r_hub = 0.05 * R
    edges = np.linspace(r_hub, R, n + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    lam = tsr * r / R
    phi = 2 / 3 * np.arctan(1 / lam)
    chord = 8 * np.pi * r * (1 - np.cos(phi)) / (B * cl)
    twist = phi - cl / (2 * np.pi)
    return BladeGeometry(r=r, dr=np.diff(edges), chord=chord, twist=twist, R=R, r_hub=r_hub, B=B)


# --------------------------------------------------------------- aerodynamics
def test_ideal_rotor_approaches_betz_limit():
    g = ideal_rotor(tsr=7.0)
    res = run_bem(g, IdealPolar(0.0), V=8.0, Om=7.0 * 8.0 / g.R, pitch_rad=0.0)
    assert res["Cp"] <= 16 / 27 + 1e-3, "BEM must never exceed the Betz limit"
    assert res["Cp"] > 0.52, f"ideal, drag-free rotor should be close to Betz (got {res['Cp']:.3f})"


def test_drag_reduces_power():
    g = ideal_rotor(tsr=7.0)
    Om = 7.0 * 8.0 / g.R
    cp0 = run_bem(g, IdealPolar(0.0), 8.0, Om)["Cp"]
    cp1 = run_bem(g, IdealPolar(0.02), 8.0, Om)["Cp"]
    assert cp1 < cp0


def test_axial_induction_near_one_third_for_optimal_rotor():
    g = ideal_rotor(tsr=7.0)
    res = run_bem(g, IdealPolar(0.0), 8.0, 7.0 * 8.0 / g.R)
    mid = slice(len(g.r) // 3, 2 * len(g.r) // 3)
    assert 0.28 < np.mean(res["a"][mid]) < 0.36


def test_thrust_coefficient_consistent_with_momentum():
    g = ideal_rotor(tsr=7.0)
    res = run_bem(g, IdealPolar(0.0), 8.0, 7.0 * 8.0 / g.R)
    # Ct = 8/9 at the Betz optimum; tip loss lowers it slightly
    assert 0.75 < res["Ct"] < 0.92


# ------------------------------------------------------------ structural maths
def test_cantilever_moment_matches_closed_form():
    r = np.linspace(0.5, 2.5, 500)
    q = np.full_like(r, 100.0)
    M = st.root_moment_profile(r, q, 2.5)
    assert M[0] == pytest.approx(100 * 2.0 ** 2 / 2, rel=1e-4)
    assert M[-1] == pytest.approx(0.0, abs=1e-9)


def test_cantilever_deflection_matches_euler_bernoulli():
    # uniform EI, uniform load: tip deflection = q L^4 / (8 EI)
    L, q, EI = 2.0, 100.0, 5.0e3
    r = np.linspace(0, L, 801)
    M = st.root_moment_profile(r, np.full_like(r, q), L)
    w = st.cumtrapz0(st.cumtrapz0(M / EI, r), r)
    assert w[-1] == pytest.approx(q * L ** 4 / (8 * EI), rel=1e-3)


def test_weibull_normalised_and_mean():
    from scipy.special import gamma
    k, vmean = 2.0, 6.0
    c = vmean / gamma(1 + 1 / k)
    V = np.linspace(0, 60, 6001)
    pdf = weibull_pdf(V, k, c)
    assert np.trapezoid(pdf, V) == pytest.approx(1.0, abs=1e-3)
    assert np.trapezoid(V * pdf, V) == pytest.approx(vmean, rel=1e-3)


def test_aep_of_constant_power_is_hours_times_power():
    d = Design()
    V = np.linspace(0.0, 80.0, 4001)
    aep, cf, _ = annual_energy(d, V, np.full_like(V, 1000.0))
    assert aep == pytest.approx(1.0 * 8760 * d.availability, rel=2e-3)


def test_shaft_fatigue_matches_independent_hand_calc():
    """Re-derive DE-Goodman (Shigley eq. 7-5/7-7) independently of the module."""
    d = Design()
    T, Ma = 253.0, 80.0
    res = st.size_shaft(d, T, Ma, 0.0)
    dia = res["d_std"]
    Sut = d.shaft_Sut / 1e6                                        # MPa
    ka = 4.51 * Sut ** -0.265
    kb = 1.24 * (dia * 1000) ** -0.107
    Se = ka * kb * 0.814 * 0.5 * d.shaft_Sut                       # Pa
    A = np.sqrt(4 * (d.shaft_Kf * Ma) ** 2)
    B = np.sqrt(3 * (d.shaft_Kfs * T) ** 2)
    n = 1 / (16 / (np.pi * dia ** 3) * (A / Se + B / d.shaft_Sut))
    assert res["n_fat"] == pytest.approx(n, rel=1e-9)
    assert res["n_fat"] >= d.shaft_n_target - 1e-9
    assert res["d_std"] >= res["d_calc"]


def test_tower_selection_passes_all_checks_and_is_lightest():
    from windturbine import pipeline
    S = pipeline.run()
    best, cands = S["tower"], S["tower_all"]
    assert best["ok"] and best["util"] <= 1.0
    assert best["m"] == min(c["m"] for c in cands if c["ok"])
    # hand check of the bending stress at the base
    d = S["d"]
    sig = best["M_base"] / best["W"] + d.gamma_f * (S["m_top"] + best["m"] / d.hub_height * d.hub_height) * 9.81 / best["A"]
    assert sig / (d.fy_steel / d.gamma_M0) == pytest.approx(best["util"], rel=1e-6)


# -------------------------------------------------------------- full pipeline
@pytest.fixture(scope="module")
def S():
    from windturbine import pipeline
    return pipeline.run()


def test_rated_power_reached_at_rated_wind(S):
    d = S["d"]
    k = int(np.argmin(np.abs(S["V"] - d.V_rated)))
    assert S["P_el"][k] == pytest.approx(d.P_rated_el, rel=0.01)


def test_power_never_exceeds_rated_after_regulation(S):
    d = S["d"]
    assert S["P_el"].max() <= d.P_rated_el * 1.005


def test_rotor_cp_physical(S):
    cps = [s["Cp"] for s in S["sched"] if s["Om"] > 0]
    assert max(cps) < 16 / 27
    assert 0.35 < max(cps) < 0.52


def test_capacity_factor_plausible(S):
    assert 0.15 < S["cf"] < 0.45


def test_blade_stress_and_clearance_pass(S):
    d = S["d"]
    assert np.max(S["spar"]["sig_total"]) <= d.sigma_allow_ud * 1.001
    assert S["tip_defl_op"] < S["clearance"]
    assert S["bolts"]["util_proof"] < 1.0
    assert S["bolts"]["sep_factor"] > 1.0


def test_shaft_and_critical_speed_margins(S):
    d = S["d"]
    assert S["shaft"]["n_fat"] >= d.shaft_n_target
    assert S["shaft_stat"]["n_y"] > 1.5
    assert S["shaft_n_crit"] > 2.0 * S["Om_over"] * 30 / np.pi


def test_foundation_safety_factor(S):
    assert S["foundation"]["sf"] >= S["d"].foundation_sf


def test_cad_parts_are_valid_solids(S, tmp_path):
    cq = pytest.importorskip("cadquery")
    from windturbine import cad
    info = cad.export_all(S, str(tmp_path))
    assert all(v["valid"] for v in info.values())
    assert info["blade"]["volume_m3"] > 0
    assert (tmp_path / "turbine_assembly.step").exists()
