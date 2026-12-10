"""End-to-end design pipeline: aerodynamics -> loads -> structures -> drivetrain.

Returns one dict `S` holding every number used by figures, report and tests.
"""
import numpy as np
from .config import Design, RHO, G
from .polars import PolarTable
from . import rotor as ro
from . import structures as st
from .bem import run_bem


def run(d: Design = None, verbose=False):
    d = d or Design()
    polar = PolarTable(d.airfoil, cd_roughness=d.cd_roughness)
    d.R = float(ro.size_rotor(d, polar))
    geom = ro.design_blade(d, polar, d.R)
    V = np.arange(2.0, 26.01, 0.5)
    sched = ro.operating_schedule(d, geom, polar, V)
    P_el = np.array([r["P_el"] for r in sched])
    aep, cf, c_w = ro.annual_energy(d, V, P_el)

    Om_rated = d.tsr * d.V_rated / d.R
    Om_over = d.overspeed_factor * Om_rated

    # ---- blade
    loads = st.blade_loads(d, geom, polar, sched)
    spar = st.size_blade_spar(d, geom, loads, Om_over)
    # tip deflection in the operating gust case (blade can sweep past the tower)
    kappa_op = (loads["M_op"] / d.gamma_f) / spar["EI"]
    defl_op = st.cumtrapz0(st.cumtrapz0(kappa_op, geom.r), geom.r)[-1]
    bolts = st.blade_root_bolts(d, loads["M_design"][0], spar["m_blade"], spar["r_cg"])

    # ---- masses and rotor inertia
    m_rotor = d.n_blades * spar["m_blade"] + d.hub_mass
    I_rotor = d.n_blades * spar["I_blade"] + 0.5 * d.hub_mass * 0.15 ** 2
    Q_rated = d.P_rated_el / d.eta_drive / Om_rated
    m_gen = Q_rated / d.gen_specific_torque
    m_top = m_rotor + m_gen + d.other_nacelle_mass
    thrust_max = max(r["T"] for r in sched)

    # ---- tower + foundation
    tl = st.tower_loads(d, geom, thrust_max, m_top)
    tower, tower_all = st.design_tower(d, geom, tl, m_top)
    f_tower = tower["f1"]
    crossings = {
        "tower": st.campbell_crossings(f_tower, d, geom, sched, polar),
        "blade_flap": st.campbell_crossings(spar["f1_flap"], d, geom, sched, polar),
    }
    W_total = m_top + tower["m"]
    fnd = st.foundation(d, tower["M_base"] / d.gamma_f, tl["F_top"], W_total)

    # ---- drivetrain
    W_r = m_rotor * G
    M_w = W_r * d.rotor_overhang
    M_cyc = d.aero_cyclic_factor * thrust_max * d.R
    Ma_fat = M_w + M_cyc                                    # reversed bending at front bearing
    shaft = st.size_shaft(d, Q_rated, Ma_fat, 0.0)
    gyro = I_rotor * Om_over * d.yaw_rate_max               # N m, extreme yaw event
    M_ext = (M_w + d.aero_cyclic_factor * tl["F_rot_op"] * d.R + gyro) * d.gamma_f
    T_ext = Q_rated * d.brake_torque_factor * d.gamma_f
    shaft_stat = st.shaft_static(d, shaft["d_std"], T_ext, M_ext)
    n_crit, delta_ov = st.shaft_critical_speed(d, shaft["d_std"], m_rotor,
                                               d.rotor_overhang, d.bearing_span)
    brg = st.bearing_equiv_life(d, sched, I_rotor, m_rotor)
    C_front = st.required_C(brg["P_eq_front"], brg["revs"])
    C_rear = st.required_C(brg["P_eq_rear"], brg["revs"])

    clearance = d.tower_clearance + d.blade_tilt_cone_clear - tower["D"] / 2.0
    S = dict(d=d, polar=polar, tip_defl_op=defl_op, clearance=clearance, geom=geom, V=V, sched=sched, P_el=P_el,
             aep=aep, cf=cf, c_weibull=c_w, Om_rated=Om_rated, Om_over=Om_over,
             loads=loads, spar=spar, bolts=bolts, m_rotor=m_rotor, I_rotor=I_rotor,
             Q_rated=Q_rated, m_gen=m_gen, m_top=m_top, thrust_max=thrust_max,
             tower_loads=tl, tower=tower, tower_all=tower_all, crossings=crossings,
             foundation=fnd, shaft=shaft, shaft_stat=shaft_stat, shaft_n_crit=n_crit,
             bearing=brg, C_front=C_front, C_rear=C_rear, gyro=gyro,
             M_w=M_w, M_cyc=M_cyc, M_ext=M_ext, T_ext=T_ext, W_total=W_total)
    if verbose:
        print_summary(S)
    return S


def print_summary(S):
    d = S["d"]
    print(f"Rotor R={d.R:.3f} m  D={2*d.R:.2f} m  rated rpm={S['Om_rated']*30/np.pi:.1f}")
    print(f"AEP={S['aep']:.0f} kWh  CF={S['cf']*100:.1f}%  c={S['c_weibull']:.2f}")
    print(f"Blade mass={S['spar']['m_blade']:.1f} kg  tip defl={S['spar']['tip_defl']*1000:.0f} mm "
          f"f1_flap={S['spar']['f1_flap']:.2f} Hz  governing={S['loads']['governing']}")
    print(f"Tip defl operating gust={S['tip_defl_op']*1000:.0f} mm  tower clearance={S['clearance']*1000:.0f} mm")
    print(f"Root M design={S['loads']['M_design'][0]:.0f} N m  "
          f"sig_tot max={np.max(S['spar']['sig_total'])/1e6:.0f} MPa")
    print("bolts", {k: round(float(v), 3) for k, v in S["bolts"].items()})
    t = S["tower"]
    print(f"Tower D={t['D']*1000:.1f} t={t['t']*1000:.1f} util={t['util']:.2f} "
          f"defl={t['delta']*1000:.0f} mm f1={t['f1']:.2f} Hz m={t['m']:.0f} kg")
    print("crossings", S["crossings"])
    print("foundation", S["foundation"])
    print(f"m_rotor={S['m_rotor']:.1f} m_gen={S['m_gen']:.1f} m_top={S['m_top']:.1f} Q={S['Q_rated']:.0f} I_rot={S['I_rotor']:.1f}")
    print("shaft", S["shaft"], S["shaft_stat"], "ncrit rpm", S["shaft_n_crit"])
    print("bearing", S["bearing"], "C_front", S["C_front"], "C_rear", S["C_rear"])
