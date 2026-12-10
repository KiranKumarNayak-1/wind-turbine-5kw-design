"""Blade Element Momentum solver.

Formulation of Ning (2014): a single bracketed root-find in the inflow angle phi
for every element, so convergence is guaranteed (no fixed-point iteration).
Prandtl tip and hub loss, and the Glauert/Buhl (2005) empirical correction for
the heavily-loaded turbulent-windmill state.

Conventions: phi and theta are measured from the *rotor plane*;
alpha = phi - theta; positive pitch turns the blade towards feather.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from .config import RHO, NU


@dataclass
class BladeGeometry:
    r: np.ndarray        # element centres [m]
    dr: np.ndarray       # element widths [m]
    chord: np.ndarray    # [m]
    twist: np.ndarray    # [rad], chord-to-rotor-plane angle (zero pitch)
    R: float
    r_hub: float
    B: int
    t_over_c: float = 0.10


def _element(phi, r, c, theta, B, R, rh, V, Om, polar):
    sphi, cphi = np.sin(phi), np.cos(phi)
    alpha = phi - theta
    Re = np.hypot(V, Om * r) * c / NU
    cl, cd = polar(alpha, Re)
    cn = cl * cphi + cd * sphi
    ct = cl * sphi - cd * cphi

    # Prandtl tip and hub loss
    s_abs = max(abs(sphi), 1e-9)
    ftip = B / 2.0 * (R - r) / (r * s_abs)
    fhub = B / 2.0 * (r - rh) / (rh * s_abs)
    F = (2 / np.pi * np.arccos(np.exp(-ftip))) * (2 / np.pi * np.arccos(np.exp(-fhub)))
    F = max(F, 1e-3)

    sigma_p = B / (2 * np.pi) * c / r
    k = sigma_p * cn / (4 * F * sphi * sphi) if abs(sphi) > 1e-12 else 1e6
    cphi_ = cphi if abs(cphi) > 1e-12 else 1e-12
    kp = sigma_p * ct / (4 * F * sphi * cphi_) if abs(sphi) > 1e-12 else 0.0

    if phi > 0:
        if k <= 2.0 / 3.0:                     # momentum state
            a = k / (1 + k)
        else:                                  # Glauert / Buhl correction
            g1 = 2 * F * k - (10.0 / 9 - F)
            g2 = 2 * F * k - (4.0 / 3 - F) * F
            g3 = 2 * F * k - (25.0 / 9 - 2 * F)
            g2 = max(g2, 0.0)
            a = 1 - 1 / (2 * np.sqrt(g2)) if abs(g3) < 1e-6 else (g1 - np.sqrt(g2)) / g3
    else:                                      # propeller-brake region
        a = k / (k - 1) if k > 1 else 0.0
    ap = kp / (1 - kp) if abs(1 - kp) > 1e-12 else 0.0

    lam_r = Om * r / V
    if phi > 0:
        f = sphi / (1 - a) - cphi_ / lam_r * (1 - kp)
    else:
        f = sphi * (1 - k) - cphi_ / lam_r * (1 - kp)
    return f, a, ap, cl, cd, cn, ct, alpha, F


def _solve_element(r, c, theta, B, R, rh, V, Om, polar):
    fn = lambda p: _element(p, r, c, theta, B, R, rh, V, Om, polar)[0]
    eps = 1e-6
    try:
        if fn(eps) * fn(np.pi / 2) < 0:
            phi = brentq(fn, eps, np.pi / 2, xtol=1e-10)
        elif fn(-np.pi / 4) < 0 < fn(-eps):
            phi = brentq(fn, -np.pi / 4, -eps, xtol=1e-10)
        else:
            phi = brentq(fn, np.pi / 2, np.pi - eps, xtol=1e-10)
    except ValueError:                         # no bracket: fall back to unperturbed flow
        phi = np.arctan2(V, Om * r)
    return phi


def run_bem(geom: BladeGeometry, polar, V, Om, pitch_rad=0.0, rho=RHO):
    """Evaluate the rotor at wind speed V [m/s], rotor speed Om [rad/s]."""
    Om = max(Om, 1e-3)
    n = len(geom.r)
    out = {k: np.zeros(n) for k in
           ("phi", "a", "ap", "alpha", "cl", "cd", "W", "Np", "Tp", "F", "Re")}
    for i in range(n):
        theta = geom.twist[i] + pitch_rad
        phi = _solve_element(geom.r[i], geom.chord[i], theta, geom.B,
                             geom.R, geom.r_hub, V, Om, polar)
        f, a, ap, cl, cd, cn, ct, alpha, F = _element(
            phi, geom.r[i], geom.chord[i], theta, geom.B, geom.R, geom.r_hub, V, Om, polar)
        W2 = (V * (1 - a)) ** 2 + (Om * geom.r[i] * (1 + ap)) ** 2
        q = 0.5 * rho * W2 * geom.chord[i]
        out["phi"][i], out["a"][i], out["ap"][i] = phi, a, ap
        out["alpha"][i], out["cl"][i], out["cd"][i] = alpha, cl, cd
        out["W"][i] = np.sqrt(W2)
        out["Np"][i], out["Tp"][i] = cn * q, ct * q          # N/m per blade
        out["F"][i] = F
        out["Re"][i] = np.sqrt(W2) * geom.chord[i] / NU
    T = geom.B * np.sum(out["Np"] * geom.dr)
    Q = geom.B * np.sum(out["Tp"] * geom.r * geom.dr)
    P = Q * Om
    A = np.pi * geom.R ** 2
    out.update(T=T, Q=Q, P=P, Cp=P / (0.5 * rho * A * V ** 3),
               Ct=T / (0.5 * rho * A * V ** 2), V=V, Om=Om, pitch=pitch_rad,
               tsr=Om * geom.R / V)
    return out
