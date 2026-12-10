"""Rotor sizing, blade shape design, performance curves and annual energy."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as gamma_fn
from .bem import BladeGeometry, run_bem
from .config import RHO, NU


def design_blade(d, polar, R=None):
    """Optimum-rotor (Schmitz/Glauert) blade shape with chord cap and root blend.

    Uses an ideal-rotor inflow angle phi = 2/3 atan(1/lam_r) and the polar's best
    glide-ratio alpha, evaluated at the local Reynolds number.
    """
    R = R or d.R
    edges = np.linspace(d.r_hub, R, d.n_elements + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    dr = np.diff(edges)
    lam_r = d.tsr * r / R
    phi = 2.0 / 3.0 * np.arctan(1.0 / lam_r)
    chord = np.zeros_like(r)
    twist = np.zeros_like(r)
    Om = d.tsr * d.V_rated / R
    for i in range(len(r)):
        Wi = np.hypot(d.V_rated * 2 / 3, Om * r[i])          # first guess of W
        for _ in range(6):                                   # settle Re <-> chord
            Re = Wi * max(chord[i], 0.05) / NU
            a_opt, cl, cd = polar.best_glide(Re, d.alpha_margin_deg)
            c = 8 * np.pi * r[i] * (1 - np.cos(phi[i])) / (d.n_blades * cl)  # Schmitz
            chord[i] = min(c, d.chord_max)
        twist[i] = phi[i] - a_opt
    # Smooth the chord (moving average, keep ends) to avoid kinks for CAD/lofting
    k = 5
    pad = np.pad(chord, (k // 2, k // 2), mode="edge")
    chord = np.convolve(pad, np.ones(k) / k, mode="valid")
    geom = BladeGeometry(r=r, dr=dr, chord=chord, twist=twist, R=R,
                         r_hub=d.r_hub, B=d.n_blades)
    return geom


def rotor_power(geom, polar, V, Om, pitch_rad, rho=RHO):
    return run_bem(geom, polar, V, Om, pitch_rad, rho)


def cp_surface(geom, polar, tsrs, pitches_deg, V=8.0):
    Cp = np.zeros((len(pitches_deg), len(tsrs)))
    for i, p in enumerate(pitches_deg):
        for j, l in enumerate(tsrs):
            Om = l * V / geom.R
            Cp[i, j] = run_bem(geom, polar, V, Om, np.radians(p))["Cp"]
    return Cp


def size_rotor(d, polar, tol=5e-4):
    """Find tip radius so the rotor delivers P_rated_el at V_rated at design TSR."""
    P_target = d.P_rated_el / d.eta_drive
    def f(R):
        g = design_blade(d, polar, R)
        Om = d.tsr * d.V_rated / R
        return run_bem(g, polar, d.V_rated, Om, 0.0)["P"] - P_target
    R = brentq(f, 2.0, 4.5, xtol=tol)
    return R


def operating_schedule(d, geom, polar, V_grid):
    """Variable-speed at constant optimum TSR below rated; rated power held by
    speed limit and then pitch-to-feather above rated.

    Returns list of dicts with power, thrust, torque, rotor speed, pitch.
    """
    Om_des = d.tsr * d.V_rated / geom.R
    P_rated_mech = d.P_rated_el / d.eta_drive
    rows = []
    for V in V_grid:
        if V < d.V_cut_in or V > d.V_cut_out:
            rows.append(dict(V=V, P=0.0, P_el=0.0, T=0.0, Q=0.0, Om=0.0,
                             pitch=0.0, Cp=0.0, Ct=0.0))
            continue
        Om = min(d.tsr * V / geom.R, Om_des)
        res = run_bem(geom, polar, V, Om, 0.0)
        pitch = 0.0
        if res["P"] > P_rated_mech:                        # regulate with pitch
            f = lambda p: run_bem(geom, polar, V, Om, np.radians(p))["P"] - P_rated_mech
            if f(d.pitch_max_deg) < 0:
                pitch = brentq(f, 0.0, d.pitch_max_deg, xtol=1e-3)
                res = run_bem(geom, polar, V, Om, np.radians(pitch))
            else:
                pitch = d.pitch_max_deg
                res = run_bem(geom, polar, V, Om, np.radians(pitch))
        rows.append(dict(V=V, P=res["P"], P_el=res["P"] * d.eta_drive, T=res["T"],
                         Q=res["Q"], Om=Om, pitch=pitch, Cp=res["Cp"], Ct=res["Ct"]))
    return rows


def weibull_pdf(V, k, c):
    return k / c * (V / c) ** (k - 1) * np.exp(-((V / c) ** k))


def annual_energy(d, V_grid, P_el):
    c = d.V_mean / gamma_fn(1 + 1 / d.weibull_k)
    pdf = weibull_pdf(V_grid, d.weibull_k, c)
    dV = np.gradient(V_grid)
    hours = 8760.0 * d.availability
    aep = np.sum(P_el * pdf * dV) * hours / 1000.0         # kWh/yr
    cf = aep / (d.P_rated_el / 1000.0 * 8760.0)
    return aep, cf, c
