"""Airfoil polar tables: NeuralFoil (XFOIL-class, low-Re viscous) in the attached
region, Viterna-Corrigan flat-plate extrapolation post-stall out to +/-180 deg.

The table is two-dimensional in (Re, alpha) so the BEM solver sees the true
Reynolds number of every blade station at every operating point.
"""
import numpy as np


def viterna(alpha_deg, alpha_s_deg, cl_s, cd_s, cd_max=1.3):
    """Viterna-Corrigan post-stall model for alpha in (alpha_s, 90] deg.
    Returns (cl, cd)."""
    a = np.radians(alpha_deg)
    s = np.radians(alpha_s_deg)
    B1 = cd_max
    A1 = B1 / 2.0
    A2 = (cl_s - cd_max * np.sin(s) * np.cos(s)) * np.sin(s) / np.cos(s) ** 2
    B2 = (cd_s - cd_max * np.sin(s) ** 2) / np.cos(s)
    cl = A1 * np.sin(2 * a) + A2 * np.cos(a) ** 2 / np.sin(a)
    cd = B1 * np.sin(a) ** 2 + B2 * np.cos(a)
    return cl, cd


def _extend_full_range(alpha_nf, cl_nf, cd_nf):
    """Merge the NeuralFoil table with Viterna extrapolation to [-180, 180] deg."""
    i_hi = int(np.argmax(cl_nf))
    i_hi = min(i_hi, len(alpha_nf) - 1)
    a_s, cl_s, cd_s = alpha_nf[i_hi], cl_nf[i_hi], cd_nf[i_hi]
    i_lo = int(np.argmin(cl_nf))
    a_n, cl_n, cd_n = alpha_nf[i_lo], cl_nf[i_lo], cd_nf[i_lo]

    grid = np.unique(np.concatenate([
        np.arange(-180, -24, 2.0), alpha_nf, np.arange(26, 180.1, 2.0)]))
    cl = np.zeros_like(grid)
    cd = np.zeros_like(grid)

    def pos_side(a):  # post-stall on the positive side, a in (a_s, 180)
        if a <= 90:
            return viterna(a, a_s, cl_s, cd_s)
        a2 = 180 - a  # flat-plate symmetry about 90 deg
        if a2 > a_s:
            c1, d1 = viterna(a2, a_s, cl_s, cd_s)
            return -c1, d1
        # near 180 deg: blend linearly to zero lift, base drag
        w = a2 / a_s
        return -cl_s * w, cd_s * w + cd_nf[np.argmin(np.abs(alpha_nf))] * (1 - w)

    for k, a in enumerate(grid):
        if a_n <= a <= a_s:
            cl[k] = np.interp(a, alpha_nf, cl_nf)
            cd[k] = np.interp(a, alpha_nf, cd_nf)
        elif a > a_s:
            cl[k], cd[k] = pos_side(a)
        else:  # negative post-stall: mirror the positive formula
            a_m = -a
            if a_m <= 90:
                c1, d1 = viterna(a_m, -a_n, -cl_n, cd_n)
            else:
                a2 = 180 - a_m
                if a2 > -a_n:
                    c1, d1 = viterna(a2, -a_n, -cl_n, cd_n)
                    c1 = -c1
                else:
                    w = a2 / (-a_n)
                    c1 = -(-cl_n) * w
                    d1 = cd_n * w + cd_nf[np.argmin(np.abs(alpha_nf))] * (1 - w)
            cl[k], cd[k] = -c1, d1
    return grid, cl, cd, (a_s, cl_s)


class PolarTable:
    """Callable (alpha_rad, Re) -> (cl, cd) with log-Re interpolation."""

    def __init__(self, airfoil="sg6043", Re_list=(8e4, 1.5e5, 3e5, 6e5, 1.2e6),
                 cd_roughness=1.0):
        import aerosandbox as asb
        self.name = airfoil
        self.airfoil = asb.Airfoil(airfoil)
        self.Re_list = np.array(Re_list, dtype=float)
        self.cd_roughness = cd_roughness
        alpha_nf = np.arange(-12.0, 24.01, 1.0)
        tabs_cl, tabs_cd, stalls = [], [], []
        for Re in self.Re_list:
            res = self.airfoil.get_aero_from_neuralfoil(
                alpha=alpha_nf, Re=Re, mach=0.0, model_size="xlarge")
            grid, cl, cd, st = _extend_full_range(
                alpha_nf, np.asarray(res["CL"]), np.asarray(res["CD"]))
            tabs_cl.append(cl)
            tabs_cd.append(cd * cd_roughness)
            stalls.append(st)
        self.alpha_deg = grid
        self.CL = np.array(tabs_cl)
        self.CD = np.array(tabs_cd)
        self.stall = np.array(stalls)  # (alpha_stall_deg, cl_max) per Re
        self._lRe = np.log(self.Re_list)

    # ------------------------------------------------------------------
    def __call__(self, alpha_rad, Re):
        a = np.degrees(alpha_rad)
        a = (a + 180.0) % 360.0 - 180.0
        x = np.log(min(max(Re, self.Re_list[0]), self.Re_list[-1]))
        j = int(np.searchsorted(self._lRe, x) - 1)
        j = min(max(j, 0), len(self._lRe) - 2)
        w = (x - self._lRe[j]) / (self._lRe[j + 1] - self._lRe[j])
        cl = (1 - w) * np.interp(a, self.alpha_deg, self.CL[j]) + \
            w * np.interp(a, self.alpha_deg, self.CL[j + 1])
        cd = (1 - w) * np.interp(a, self.alpha_deg, self.CD[j]) + \
            w * np.interp(a, self.alpha_deg, self.CD[j + 1])
        return cl, cd

    def stall_alpha_deg(self, Re):
        return float(np.interp(np.log(Re), self._lRe, self.stall[:, 0]))

    def best_glide(self, Re, margin_deg=3.0):
        """alpha (rad), cl, cd at max cl/cd, kept `margin_deg` below stall."""
        a_lim = self.stall_alpha_deg(Re) - margin_deg
        grid = np.linspace(1.0, a_lim, 200)
        cl, cd = zip(*[self(np.radians(g), Re) for g in grid])
        cl, cd = np.array(cl), np.array(cd)
        k = int(np.argmax(cl / cd))
        return np.radians(grid[k]), cl[k], cd[k]
