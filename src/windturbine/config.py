"""Design basis and assumptions: the single source of truth for every input.

Every number that is an *assumption* (rather than a computed result) lives here,
so a reviewer can audit or change them in one place.
"""
from dataclasses import dataclass, asdict

RHO = 1.225      # kg/m^3, ISA sea-level air density
NU = 1.46e-5     # m^2/s, kinematic viscosity of air at 15 C
G = 9.81         # m/s^2


@dataclass
class Design:
    # ------------------------------------------------------------ requirements
    P_rated_el: float = 5000.0     # W, electrical output at rated wind speed
    V_rated: float = 10.0          # m/s
    V_cut_in: float = 3.0          # m/s
    V_cut_out: float = 25.0        # m/s
    V_ref: float = 42.5            # m/s, IEC 61400-2 class II reference wind speed
    V_mean: float = 6.0            # m/s, annual mean at hub height (site assumption)
    weibull_k: float = 2.0         # Rayleigh-type wind distribution
    hub_height: float = 12.0       # m
    life_years: float = 20.0
    availability: float = 0.95

    # ------------------------------------------------------------------ rotor
    n_blades: int = 3
    tsr: float = 5.5               # design tip-speed ratio
    R: float = 2.8                 # m, tip radius (re-sized by size_rotor)
    r_hub: float = 0.30            # m, start of aerodynamic blade
    airfoil: str = "sg6043"        # Selig/Giguere low-Reynolds wind-turbine airfoil
    chord_max: float = 0.18        # m, root chord cap (manufacturability)
    alpha_margin_deg: float = 3.0  # design alpha kept this far below stall
    eta_drive: float = 0.90        # generator * rectifier * cable efficiency (PMG)
    n_elements: int = 40           # BEM stations
    cd_roughness: float = 1.30     # drag multiplier: leading-edge roughness, soiling, manufacturing
    pitch_max_deg: float = 45.0    # pitch-to-feather range

    # --------------------------------------------------------- load cases
    gust_factor_op: float = 1.3    # dynamic/gust amplification on operating loads
    gamma_f: float = 1.35          # partial load safety factor (ultimate)
    Ve50_factor: float = 1.4       # Ve50 = 1.4 * Vref (IEC 61400-2 simplified model)
    CN_parked: float = 1.5         # bounding normal-force coeff, parked blade
    overspeed_factor: float = 1.3  # max rotor speed / rated rotor speed
    CD_tower: float = 1.0          # drag coeff of circular tower (conservative)
    CD_nacelle_area: float = 0.5   # m^2 projected nacelle area (Cd = 1)

    # -------------------------------------------------------- blade materials
    E_ud: float = 40e9             # Pa, E-glass/epoxy UD laminate (Vf ~ 55 %)
    rho_ud: float = 1900.0         # kg/m^3
    sigma_allow_ud: float = 150e6  # Pa, design allowable after material factors
    t_skin: float = 1.2e-3         # m, +/-45 biax skin
    rho_skin: float = 1800.0
    cap_width_ratio: float = 0.25  # spar-cap width / chord
    t_cap_min: float = 1.5e-3      # m, minimum cap thickness
    blade_mass_factor: float = 1.25  # resin, adhesive, paint, root insert
    blade_t_over_c: float = 0.10   # SG6043 thickness ratio
    tower_clearance: float = 0.60  # m, rotor plane to tower axis (upwind rotor)
    blade_tilt_cone_clear: float = 0.20  # m, extra clearance from 5 deg tilt/cone geometry
    n_bolts: int = 12              # blade-root bolts (checked by structures.py)
    foundation_sf: float = 1.5     # overturning safety factor, gravity block
    rho_concrete: float = 2400.0

    # ----------------------------------------------------------------- tower
    E_steel: float = 210e9
    rho_steel: float = 7850.0
    fy_steel: float = 355e6        # S355
    gamma_M0: float = 1.1
    tower_defl_limit: float = 1 / 50  # tip deflection / height under extreme load

    # -------------------------------------------------------------- drivetrain
    shaft_Sut: float = 1000e6      # Pa, 42CrMo4 + QT
    shaft_Sy: float = 800e6
    shaft_E: float = 205e9
    shaft_n_target: float = 2.0    # fatigue safety factor (DE-Goodman)
    shaft_Kf: float = 1.7          # fatigue stress-concentration, bending (shoulder fillet)
    shaft_Kfs: float = 1.4         # ... torsion
    rotor_overhang: float = 0.30   # m, rotor CG to front bearing
    bearing_span: float = 0.40     # m, front-to-rear bearing distance
    yaw_rate_max: float = 0.5      # rad/s, gyroscopic design case
    brake_torque_factor: float = 2.5  # PMG short-circuit braking torque / rated
    aero_cyclic_factor: float = 0.05  # cyclic rotor moment = f * thrust * R
    gen_specific_torque: float = 3.2  # N m / kg, PMG active+structure mass estimate
    hub_mass: float = 18.0         # kg (estimate)
    other_nacelle_mass: float = 125.0  # kg: bearings, housing, yaw, frame, tail (estimate)
    bolt_circle_dia: float = 0.16  # m, blade-root bolt circle
    bolt_At: float = 58.0e-6       # m^2, M10 tensile stress area
    bolt_Sp: float = 600e6         # Pa, proof strength of class 8.8 (Shigley Table 8-11)

    def asdict(self):
        return asdict(self)
