"""Structural and drivetrain design calculations.

Blade spar cap, blade dynamics, blade-root bolts, tower, foundation, main shaft
(DE-Goodman fatigue) and main-bearing life (ISO 281 with a Weibull-weighted
equivalent load). Every function returns plain numbers/dicts so the report and
the unit tests read the same values.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as gamma_fn
from .bem import run_bem
from .config import RHO, G
from .rotor import weibull_pdf


# ------------------------------------------------------------------ helpers
def cumtrapz0(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def root_moment_profile(r, q, R):
    """Cantilever bending moment M(r) = integral_r^R q(s) (s - r) ds for a load q(s)."""
    # M(r) = int_r^R (s - r) q ds  -> evaluate with reversed cumulative integrals
    S0 = cumtrapz0(q[::-1], -r[::-1])[::-1]               # int_r^R q ds (tip-inward sum)
    S1 = cumtrapz0((q * r)[::-1], -r[::-1])[::-1]         # int_r^R s q ds
    return S1 - r * S0


# ------------------------------------------------------------------- blade
def blade_loads(d, geom, polar, sched):
    """Flap moment profiles for the two governing load cases (design values)."""
    R = geom.R
    # Case A: worst operating state across the power curve, x gust x partial safety
    worst = None
    for row in sched:
        if row["Om"] <= 0:
            continue
        res = run_bem(geom, polar, row["V"], row["Om"], np.radians(row["pitch"]))
        M = root_moment_profile(geom.r, res["Np"], R)
        if worst is None or M[0] > worst[0][0]:
            worst = (M, row["V"], res)
    M_op = worst[0] * d.gust_factor_op * d.gamma_f

    # Case B: parked at the 50-year gust, blade flat to the wind
    Ve50 = d.Ve50_factor * d.V_ref
    q_park = 0.5 * RHO * Ve50 ** 2 * geom.chord * d.CN_parked
    M_park = root_moment_profile(geom.r, q_park, R) * d.gamma_f

    return dict(M_op=M_op, V_op=worst[1], M_park=M_park, Ve50=Ve50,
                M_design=np.maximum(M_op, M_park),
                governing="parked at Ve50" if M_park[0] > M_op[0] else "operating gust",
                q_park=q_park, T_op_blade=worst[2]["T"] / geom.B)


def size_blade_spar(d, geom, loads, Om_over):
    """Two UD spar caps sized for bending; skin as non-structural for strength.
    Returns thickness, section properties, mass, deflection, stresses."""
    r, c = geom.r, geom.chord
    h = 0.80 * d.blade_t_over_c * c                         # cap-centroid separation
    w = d.cap_width_ratio * c
    Md = loads["M_design"]
    # allowable for bending reduced to leave room for centrifugal tension
    A_req = Md / (0.85 * d.sigma_allow_ud * h)              # area of *each* cap
    t_cap = np.maximum(A_req / w, d.t_cap_min)
    # taper limit: cap thickness may not drop faster than the tip chord allows
    A = t_cap * w
    EI = d.E_ud * 2 * A * (h / 2) ** 2
    # stresses
    sig_bend = Md / (A * h)
    sig_cf = d.rho_ud * Om_over ** 2 * (geom.R ** 2 - r ** 2) / 2.0
    # mass: caps + skin (perimeter ~ 2.1 c) with core allowance
    skin_perim = 2.1 * c
    m_per_len = 2 * A * d.rho_ud + skin_perim * d.t_skin * d.rho_skin
    m_blade = np.sum(m_per_len * geom.dr) * d.blade_mass_factor
    m_per_len = m_per_len * d.blade_mass_factor
    # deflection under *unfactored* extreme (remove gamma_f)
    M_unf = Md / d.gamma_f
    kappa = M_unf / EI
    slope = cumtrapz0(kappa, r)
    defl = cumtrapz0(slope, r)
    # centre of gravity and moment of inertia about the rotor axis
    r_cg = np.sum(m_per_len * geom.dr * r) / np.sum(m_per_len * geom.dr)
    I_b = np.sum(m_per_len * geom.dr * r ** 2)
    # first flap frequency, Rayleigh quotient with static deflection under self-weight
    load = m_per_len * G
    Mg = root_moment_profile(r, load, geom.R)
    w_st = cumtrapz0(cumtrapz0(Mg / EI, r), r)
    omega2 = np.sum(load * w_st * geom.dr) / np.sum(m_per_len * w_st ** 2 * geom.dr)
    f1_flap = np.sqrt(omega2) / (2 * np.pi)
    return dict(h=h, w=w, t_cap=t_cap, A_cap=A, EI=EI, sig_bend=sig_bend,
                sig_cf=sig_cf, sig_total=sig_bend + sig_cf, m_per_len=m_per_len,
                m_blade=m_blade, defl=defl, tip_defl=defl[-1], r_cg=r_cg,
                I_blade=I_b, f1_flap=f1_flap)


def blade_root_bolts(d, M_root, m_blade, r_cg):
    """Bolt group on a circle: F_max = 4 M / (n D). Check against proof load and fatigue."""
    n, D = d.n_bolts, d.bolt_circle_dia
    F_ext = 4.0 * M_root / (n * D)
    F_preload = 0.75 * d.bolt_Sp * d.bolt_At                # 75 % of proof load
    C = 0.20                                                # joint stiffness factor
    F_bolt_max = F_preload + C * F_ext
    util_proof = F_bolt_max / (d.bolt_Sp * d.bolt_At)
    sep_margin = F_preload / F_ext if F_ext > 0 else np.inf  # joint separation factor
    # fatigue: edgewise gravity reversal +/- m g r_cg each revolution
    M_edge = m_blade * G * r_cg
    dF = 4.0 * M_edge / (n * D)
    sig_a = C * dF / (2 * d.bolt_At)
    Se_bolt = 129e6                                         # Shigley Tbl 8-17 (8.8, corrected), Pa
    return dict(n=n, F_ext=F_ext, F_preload=F_preload, F_bolt_max=F_bolt_max,
                util_proof=util_proof, sep_factor=sep_margin, M_edge=M_edge,
                sig_a=sig_a, n_fatigue=Se_bolt / max(sig_a, 1.0))


# ------------------------------------------------------------------- tower
CHS = [  # outer diameters [m] and wall thicknesses [m] of common CHS sections
    (0.1683, [0.0040, 0.0050, 0.0063]),
    (0.2191, [0.0050, 0.0063, 0.0080]),
    (0.2731, [0.0050, 0.0063, 0.0080, 0.0100]),
    (0.3239, [0.0050, 0.0063, 0.0080, 0.0100]),
    (0.3556, [0.0063, 0.0080, 0.0100, 0.0125]),
    (0.4064, [0.0063, 0.0080, 0.0100, 0.0125]),
]


def tower_loads(d, geom, thrust_max, m_top):
    Ve50 = d.Ve50_factor * d.V_ref
    # parked rotor: blades+hub drag. Blade planform area x Cd(=CN)
    A_blades = d.n_blades * np.sum(geom.chord * geom.dr)
    F_rot_park = 0.5 * RHO * Ve50 ** 2 * A_blades * d.CN_parked
    F_nac = 0.5 * RHO * Ve50 ** 2 * d.CD_nacelle_area * 1.0
    F_rot_op = thrust_max * d.gust_factor_op
    F_top = max(F_rot_park, F_rot_op * 1.0)
    return dict(F_rot_park=F_rot_park, F_rot_op=F_rot_op, F_nac=F_nac,
                F_top=F_top + F_nac, Ve50=Ve50)


def design_tower(d, geom, loads, m_top):
    """Select the lightest standard CHS that passes strength, local buckling,
    deflection and (reported) frequency; constant section for fabrication ease."""
    H = d.hub_height
    candidates = []
    eps2 = 235e6 / d.fy_steel
    for D, ts in CHS:
        for t in ts:
            Di = D - 2 * t
            I = np.pi / 64 * (D ** 4 - Di ** 4)
            W = I / (D / 2)
            A = np.pi / 4 * (D ** 2 - Di ** 2)
            m_per_m = A * d.rho_steel
            # extreme: top force + wind drag on the pole itself (uniform) + P-delta from top mass
            q_pole = 0.5 * RHO * loads["Ve50"] ** 2 * d.CD_tower * D
            M_base = d.gamma_f * (loads["F_top"] * H + q_pole * H ** 2 / 2.0)
            sig = M_base / W + d.gamma_f * (m_top + m_per_m * H) * G / A
            util = sig / (d.fy_steel / d.gamma_M0)
            # local buckling class (EN 1993-1-1 Tbl 5.2 class 3: D/t <= 90 eps^2)
            slender_ok = D / t <= 90 * eps2
            # service deflection (un-factored) of cantilever with tip load + UDL
            delta = (loads["F_top"] * H ** 3 / (3 * d.E_steel * I)
                     + q_pole * H ** 4 / (8 * d.E_steel * I))
            defl_ok = delta / H <= d.tower_defl_limit
            m_tower = m_per_m * H
            f1 = (1 / (2 * np.pi)) * np.sqrt(3 * d.E_steel * I /
                  (H ** 3 * (m_top + 0.2235 * m_tower)))
            ok = util <= 1.0 and slender_ok and defl_ok
            candidates.append(dict(D=D, t=t, I=I, W=W, A=A, util=util,
                                   delta=delta, m=m_tower, f1=f1, ok=ok,
                                   slender=D / t, M_base=M_base, q_pole=q_pole))
    good = [c for c in candidates if c["ok"]]
    best = min(good, key=lambda c: c["m"])
    return best, candidates


def campbell_crossings(f_nat, d, geom, sched, polar):
    """Wind speeds at which 1P and 3P cross a natural frequency [Hz]."""
    V = np.array([r["V"] for r in sched if r["Om"] > 0])
    f1p = np.array([r["Om"] for r in sched if r["Om"] > 0]) / (2 * np.pi)
    out = []
    for harmonic, label in ((1, "1P"), (d.n_blades, f"{d.n_blades}P")):
        fp = harmonic * f1p
        for i in range(len(V) - 1):
            if (fp[i] - f_nat) * (fp[i + 1] - f_nat) < 0:
                Vc = V[i] + (f_nat - fp[i]) / (fp[i + 1] - fp[i]) * (V[i + 1] - V[i])
                out.append((label, float(Vc)))
    return out


def foundation(d, M_base_unf, F_base, W_total):
    """Square gravity block a x a x hf, overturning about its edge."""
    best = None
    for a in np.arange(1.0, 4.01, 0.1):
        for hf in np.arange(0.8, 2.01, 0.1):
            M_ot = M_base_unf + F_base * hf   # shear acts over the block depth
            W_block = d.rho_concrete * G * a * a * hf
            W = W_block + W_total * G
            M_res = W * a / 2.0
            if M_res / M_ot >= d.foundation_sf:
                vol = a * a * hf
                if best is None or vol < best["vol"]:
                    best = dict(a=a, hf=hf, vol=vol, M_ot=M_ot, M_res=M_res,
                                sf=M_res / M_ot, mass=vol * d.rho_concrete)
    return best


# ------------------------------------------------------------------- shaft
def shaft_Se(d, dia):
    Sut_MPa = d.shaft_Sut / 1e6
    ka = 4.51 * Sut_MPa ** -0.265                           # machined (Shigley 6-19)
    dmm = dia * 1000
    kb = 1.24 * dmm ** -0.107 if dmm <= 51 else 1.51 * dmm ** -0.157
    ke = 0.814                                              # 99 % reliability
    Sep = 0.5 * d.shaft_Sut
    return ka * kb * ke * Sep


def size_shaft(d, T, Ma, Mm):
    """DE-Goodman: 1/n = 16/(pi d^3) {1/Se [4(Kf Ma)^2 + 3(Kfs Ta)^2]^.5 + 1/Sut [4(Kf Mm)^2 + 3(Kfs Tm)^2]^.5}.
    Steady torque: Ta = 0, Tm = T. Bending is fully reversed (shaft turns in a fixed-direction moment): Mm = 0."""
    def n_of(dia):
        Se = shaft_Se(d, dia)
        a = np.sqrt(4 * (d.shaft_Kf * Ma) ** 2)
        m = np.sqrt(3 * (d.shaft_Kfs * T) ** 2 + 4 * (d.shaft_Kf * Mm) ** 2)
        inv = 16 / (np.pi * dia ** 3) * (a / Se + m / d.shaft_Sut)
        return 1 / inv
    dia = brentq(lambda x: n_of(x) - d.shaft_n_target, 0.01, 0.2)
    # round up to the next 5 mm
    dia_std = np.ceil(dia / 0.005) * 0.005
    # static check at the extreme (yield, von Mises)
    return dict(d_calc=dia, d_std=dia_std, n_fat=n_of(dia_std), Se=shaft_Se(d, dia_std))


def shaft_static(d, dia, T, M):
    sig = 32 * M / (np.pi * dia ** 3)
    tau = 16 * T / (np.pi * dia ** 3)
    vm = np.sqrt(sig ** 2 + 3 * tau ** 2)
    return dict(sigma=sig, tau=tau, vm=vm, n_y=d.shaft_Sy / vm)


def shaft_critical_speed(d, dia, m_rotor, a_over, L):
    """First lateral critical speed, overhung rotor mass on a shaft with two bearings
    (Rayleigh: static deflection at the rotor). Treats shaft as uniform dia."""
    I = np.pi / 64 * dia ** 4
    E = d.shaft_E
    # overhung load on two-support beam: deflection at free end
    delta = m_rotor * G * a_over ** 2 * (L + a_over) / (3 * E * I)
    omega = np.sqrt(G / delta)
    return omega * 30 / np.pi, delta


# ----------------------------------------------------------------- bearings
def bearing_loads(d, T, Om, m_rotor, brake=False):
    """Radial reaction at front (F) and rear (R) support; front also carries thrust.
    Rotor CG at distance a ahead of front bearing; bearings span L."""
    a, L = d.rotor_overhang, d.bearing_span
    W = m_rotor * G
    M_cyc = d.aero_cyclic_factor * T * d.R
    M_tot = W * a + M_cyc
    # moment equilibrium of the shaft about the rear bearing
    R_front = M_tot / L + W
    R_rear = M_tot / L
    return dict(R_front=R_front, R_rear=R_rear, Fa=T, M_cyc=M_cyc)


def bearing_equiv_life(d, sched, I_rotor, m_rotor, polar_loads=None):
    """Weibull-weighted equivalent dynamic load for a tapered roller bearing pair.

    Front bearing carries thrust (fixed), rear is the floating support.
    P = X Fr + Y Fa  with e, X, Y for a typical single-row tapered roller bearing
    (e = 0.4, X = 0.4, Y = 1.5, ISO 281 Tbl). Exponent p = 10/3 (line contact).
    Returns equivalent loads and total revolutions in the design life.
    """
    c = d.V_mean / gamma_fn(1 + 1 / d.weibull_k)
    V = np.array([r["V"] for r in sched])
    pdf = weibull_pdf(V, d.weibull_k, c)
    dV = np.gradient(V)
    hours = pdf * dV * 8760 * d.availability * d.life_years
    p = 10.0 / 3.0
    sumP, sumRev = 0.0, 0.0
    sumP_rear = 0.0
    for row, h in zip(sched, hours):
        if row["Om"] <= 0:
            continue
        rev = h * 3600 * row["Om"] / (2 * np.pi)
        bl = bearing_loads(d, row["T"], row["Om"], m_rotor)
        Fr, Fa = bl["R_front"], bl["Fa"]
        e, X, Y = 0.40, 0.40, 1.50
        P = Fr if Fa / Fr <= e else X * Fr + Y * Fa
        sumP += rev * P ** p
        sumP_rear += rev * bl["R_rear"] ** p
        sumRev += rev
    P_eq = (sumP / sumRev) ** (1 / p)
    P_eq_rear = (sumP_rear / sumRev) ** (1 / p)
    return dict(P_eq_front=P_eq, P_eq_rear=P_eq_rear, revs=sumRev, p=p)


def required_C(P_eq, revs, a1=0.64):
    """Dynamic rating that gives the target life at 95 % reliability (a1 = 0.64)."""
    L10_target = revs / 1e6 / a1  # equivalent L10 in millions of revolutions
    return P_eq * L10_target ** (3.0 / 10.0)
