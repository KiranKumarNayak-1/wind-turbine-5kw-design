"""Generate every figure and the results.json used by the report.

Style: validated categorical slots 1-3 (blue, orange, aqua), thin 1.6 px lines,
recessive grid, direct labels, one y-axis per panel (no dual axes).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import gamma as gamma_fn
from .bem import run_bem
from .rotor import weibull_pdf

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
})


def _save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), facecolor="white")
    plt.close(fig)


def make_all(S, outdir):
    os.makedirs(outdir, exist_ok=True)
    d, g, polar = S["d"], S["geom"], S["polar"]
    sched, V = S["sched"], S["V"]
    r = g.r

    # 1 ---------------------------------------------------- airfoil polar
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for Re, col in ((1.5e5, ORANGE), (3e5, BLUE), (6e5, AQUA)):
        al = np.radians(np.linspace(-8, 20, 120))
        cl, cd = zip(*[polar(a, Re) for a in al])
        cl, cd = np.array(cl), np.array(cd)
        ax[0].plot(np.degrees(al), cl, color=col, label=f"Re {Re/1e3:.0f}k")
        ax[1].plot(cd, cl, color=col)
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set(xlabel=r"$\alpha$ [deg]", ylabel=r"$C_l$", xlim=(-8, 21),
              title=f"{d.airfoil.upper()} lift curve")
    ax[1].set(xlabel=r"$C_d$ (incl. roughness x%.2f)" % d.cd_roughness, ylabel=r"$C_l$",
              title="Drag polar")
    _save(fig, outdir, "01_airfoil_polar.png")

    # 2 ------------------------------------------------------ blade shape
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    ax[0].plot(r, g.chord * 1000, color=BLUE)
    ax[0].set(xlabel="radius r [m]", ylabel="chord [mm]", title="Chord")
    ax[1].plot(r, np.degrees(g.twist), color=ORANGE)
    ax[1].set(xlabel="radius r [m]", ylabel="twist [deg]", title="Twist")
    ax[2].plot(r, S["spar"]["t_cap"] * 1000, color=AQUA)
    ax[2].set(xlabel="radius r [m]", ylabel="cap thickness [mm]", title="Spar cap (each)")
    _save(fig, outdir, "02_blade_shape.png")

    # 3 ----------------------------------------------- Cp-TSR curve
    tsrs = np.linspace(2.5, 9.0, 27)
    Cp = np.array([run_bem(g, polar, 8.0, t * 8.0 / g.R, 0.0)["Cp"] for t in tsrs])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(tsrs, Cp, color=BLUE)
    ax.axhline(16 / 27, color=MUTED, lw=0.8, ls="--")
    ax.text(2.6, 16 / 27 + 0.008, "Betz limit 0.593", color=MUTED, fontsize=8)
    k = int(np.argmax(Cp))
    ax.plot(tsrs[k], Cp[k], "o", color=BLUE, ms=6, mec="white", mew=1.5)
    ax.text(tsrs[k] + 0.2, Cp[k] - 0.05, f"peak Cp {Cp[k]:.3f}\nat TSR {tsrs[k]:.1f}",
            fontsize=8)
    ax.axvline(d.tsr, color=ORANGE, lw=1.0)
    ax.text(d.tsr - 0.1, 0.05, f"design\nTSR {d.tsr}", color=INK, ha="right", fontsize=8)
    ax.set(xlabel="tip-speed ratio", ylabel=r"power coefficient $C_p$", ylim=(0, 0.65),
           title="Cp-TSR at zero pitch (BEM)")
    _save(fig, outdir, "03_cp_tsr.png")

    # 4 ----------------------------------- operating schedule (3 panels)
    Vv = np.array([s["V"] for s in sched])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True)
    ax[0].plot(Vv, [s["P_el"] / 1000 for s in sched], color=BLUE)
    ax[0].set(ylabel="electrical power [kW]", title="Power curve")
    ax[1].plot(Vv, [s["Om"] * 30 / np.pi for s in sched], color=ORANGE)
    ax[1].set(ylabel="rotor speed [rpm]", title="Rotor speed")
    ax[2].plot(Vv, [s["T"] for s in sched], color=AQUA)
    ax[2].set(ylabel="rotor thrust [N]", title="Thrust")
    for a in ax:
        a.set_xlabel("wind speed [m/s]")
    _save(fig, outdir, "04_operating_schedule.png")

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(Vv, [s["pitch"] for s in sched], color=ORANGE)
    ax.set(xlabel="wind speed [m/s]", ylabel="blade pitch [deg]",
           title="Pitch-to-feather schedule above rated")
    _save(fig, outdir, "05_pitch.png")

    # 5 ------------------------------------- Weibull + energy by bin
    c = S["c_weibull"]
    Vf = np.linspace(0.1, 25, 250)
    pdf = weibull_pdf(Vf, d.weibull_k, c)
    Pgrid = np.interp(Vf, Vv, [s["P_el"] for s in sched])
    energy = Pgrid * pdf * 8760 * d.availability / 1000.0   # kWh per m/s bin
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(Vf, pdf, color=BLUE)
    ax[0].set(xlabel="wind speed [m/s]", ylabel="probability density [1/(m/s)]",
              title=f"Weibull k={d.weibull_k:g}, mean {d.V_mean:g} m/s")
    ax[1].fill_between(Vf, energy, color=AQUA, alpha=0.35, lw=0)
    ax[1].plot(Vf, energy, color=AQUA)
    ax[1].set(xlabel="wind speed [m/s]", ylabel="energy [kWh per m/s per year]",
              title=f"Annual energy {S['aep']/1000:.1f} MWh, CF {S['cf']*100:.0f} %")
    _save(fig, outdir, "06_weibull_energy.png")

    # 6 ----------------------------------------------- blade loads/stress
    ld, sp = S["loads"], S["spar"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
    ax[0].plot(r, ld["M_op"], color=BLUE)
    ax[0].plot(r, ld["M_park"], color=ORANGE)
    ax[0].text(0.35, ld["M_op"][0] * 0.55, "operating\ngust", color=INK, fontsize=8)
    ax[0].text(1.05, ld["M_park"][0] * 0.78, "parked at\nVe50", color=INK, fontsize=8)
    ax[0].set(xlabel="radius r [m]", ylabel="flap moment [N m]", title="Design moment")
    ax[1].plot(r, sp["sig_total"] / 1e6, color=BLUE)
    ax[1].axhline(d.sigma_allow_ud / 1e6, color=MUTED, lw=0.8, ls="--")
    ax[1].text(0.35, d.sigma_allow_ud / 1e6 - 12, "allowable", color=MUTED, fontsize=8)
    ax[1].set(xlabel="radius r [m]", ylabel="cap stress [MPa]", title="Bending + centrifugal")
    ax[2].plot(r, sp["defl"] * 1000, color=AQUA)
    ax[2].set(xlabel="radius r [m]", ylabel="deflection [mm]", title="Parked-case deflection")
    _save(fig, outdir, "07_blade_loads.png")

    # 7 ------------------------------------------------ Campbell diagram
    Vc = np.array([s["V"] for s in sched if s["Om"] > 0])
    f1p = np.array([s["Om"] for s in sched if s["Om"] > 0]) / (2 * np.pi)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(Vc, f1p, color=MUTED, lw=1.2)
    ax.plot(Vc, d.n_blades * f1p, color=MUTED, lw=1.2, ls="--")
    ax.text(Vc[-1] + 0.2, f1p[-1], "1P", va="center", fontsize=8)
    ax.text(Vc[-1] + 0.2, d.n_blades * f1p[-1], "3P", va="center", fontsize=8)
    ax.axhline(S["tower"]["f1"], color=BLUE)
    ax.text(14, S["tower"]["f1"] + 0.15, f"tower fore-aft {S['tower']['f1']:.2f} Hz", color=INK, fontsize=8)
    ax.axhline(sp["f1_flap"], color=ORANGE)
    ax.text(14, sp["f1_flap"] + 0.15, f"blade flap {sp['f1_flap']:.2f} Hz", color=INK, fontsize=8)
    for kind, col in (("tower", BLUE), ("blade_flap", ORANGE)):
        f = S["tower"]["f1"] if kind == "tower" else sp["f1_flap"]
        for label, Vx in S["crossings"][kind]:
            ax.plot(Vx, f, "o", color=col, ms=6, mec="white", mew=1.5)
    ax.set(xlabel="wind speed [m/s]", ylabel="frequency [Hz]", xlim=(2, 27),
           title="Campbell diagram")
    _save(fig, outdir, "08_campbell.png")

    # 8 -------------------------------------------- drivetrain diagnostics
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    dd = np.linspace(0.025, 0.05, 60)
    from .structures import size_shaft, shaft_Se
    nfat = []
    for dia in dd:
        Se = shaft_Se(d, dia)
        a = d.shaft_Kf * (S["M_w"] + S["M_cyc"]) * 2
        m = np.sqrt(3 * (d.shaft_Kfs * S["Q_rated"]) ** 2)
        nfat.append(1 / (16 / (np.pi * dia ** 3) * (a / Se + m / d.shaft_Sut)))
    ax[0].plot(dd * 1000, nfat, color=BLUE)
    ax[0].axhline(d.shaft_n_target, color=MUTED, ls="--", lw=0.8)
    ax[0].text(25.5, d.shaft_n_target + 0.08, f"target n = {d.shaft_n_target:g}", color=MUTED, fontsize=8)
    ax[0].plot(S["shaft"]["d_std"] * 1000, S["shaft"]["n_fat"], "o", color=BLUE, ms=6, mec="white", mew=1.5)
    ax[0].set(xlabel="shaft diameter [mm]", ylabel="DE-Goodman safety factor",
              title="Main-shaft fatigue")
    # recompute with the same formula used in size_shaft (kept consistent)
    ax[1].bar(["front", "rear"], [S["C_front"] / 1000, S["C_rear"] / 1000],
              color=[BLUE, ORANGE], width=0.45)
    for i, v in enumerate((S["C_front"], S["C_rear"])):
        ax[1].text(i, v / 1000 + 0.2, f"{v/1000:.1f} kN", ha="center", fontsize=8)
    ax[1].set(ylabel="required dynamic rating C [kN]", title="Main bearings (20 yr, 95 %)")
    ax[1].set_ylim(0, 1.18 * max(S["C_front"], S["C_rear"]) / 1000)
    ax[1].grid(axis="x", visible=False)
    _save(fig, outdir, "09_drivetrain.png")


def export_results(S, path):
    d, sp, t = S["d"], S["spar"], S["tower"]
    out = {
        "rotor": {"R_m": d.R, "diameter_m": 2 * d.R, "design_tsr": d.tsr,
                  "rated_rpm": S["Om_rated"] * 30 / np.pi, "rated_Cp": None,
                  "swept_area_m2": float(np.pi * d.R ** 2)},
        "energy": {"AEP_kWh": S["aep"], "capacity_factor": S["cf"],
                   "weibull_c": S["c_weibull"]},
        "blade": {"mass_kg": sp["m_blade"], "tip_defl_parked_mm": sp["tip_defl"] * 1000,
                  "tip_defl_operating_mm": S["tip_defl_op"] * 1000,
                  "tower_clearance_mm": S["clearance"] * 1000,
                  "f1_flap_Hz": sp["f1_flap"],
                  "root_moment_design_Nm": float(S["loads"]["M_design"][0]),
                  "governing_case": S["loads"]["governing"],
                  "max_cap_stress_MPa": float(np.max(sp["sig_total"]) / 1e6)},
        "bolts": {k: float(v) for k, v in S["bolts"].items()},
        "tower": {"D_mm": t["D"] * 1000, "t_mm": t["t"] * 1000, "utilisation": t["util"],
                  "mass_kg": t["m"], "f1_Hz": t["f1"], "crossings": S["crossings"]["tower"]},
        "foundation": {k: float(v) for k, v in S["foundation"].items()},
        "drivetrain": {"Q_rated_Nm": S["Q_rated"], "shaft_d_mm": S["shaft"]["d_std"] * 1000,
                       "shaft_n_fatigue": S["shaft"]["n_fat"],
                       "shaft_n_yield_extreme": S["shaft_stat"]["n_y"],
                       "shaft_critical_rpm": S["shaft_n_crit"],
                       "C_front_kN": S["C_front"] / 1000, "C_rear_kN": S["C_rear"] / 1000,
                       "gen_mass_kg": S["m_gen"], "rotor_mass_kg": S["m_rotor"],
                       "top_mass_kg": S["m_top"]},
    }
    rated = max(S["sched"], key=lambda s: s["Cp"])
    out["rotor"]["rated_Cp"] = float(next(s["Cp"] for s in S["sched"] if abs(s["V"] - d.V_rated) < 1e-6))
    out["rotor"]["peak_operating_Cp"] = float(rated["Cp"])
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out
