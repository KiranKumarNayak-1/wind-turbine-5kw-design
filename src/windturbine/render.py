"""Software renders of the exported STL files (matplotlib, painter's algorithm)."""
import os
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COLORS = {"blade": "#e9edf2", "hub": "#3a3d4a", "nacelle": "#f2f2f4", "main_shaft": "#7a7d88",
          "tower": "#c9ced6", "foundation": "#a8a8a8"}


def _faces(mesh, color, light, view_dir):
    tri = mesh.triangles
    n = mesh.face_normals
    shade = np.clip(n @ light, 0, 1) * 0.45 + 0.55
    base = np.array(matplotlib.colors.to_rgb(color))
    cols = np.clip(base[None, :] * shade[:, None], 0, 1)
    depth = (tri.mean(axis=1) @ view_dir)
    return tri, cols, depth


def render_scene(parts, path, elev=18, azim=-55, title=None, zoom=None, figsize=(7.2, 6.0),
                 blades_only=False):
    """parts: dict name -> (trimesh, color)."""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    az, el = np.radians(azim), np.radians(elev)
    view_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    light = np.array([0.4, -0.5, 0.8]); light /= np.linalg.norm(light)
    allt, allc, alld = [], [], []
    for name, (m, c) in parts.items():
        t, cc, dd = _faces(m, c, light, view_dir)
        allt.append(t); allc.append(cc); alld.append(dd)
    tri = np.concatenate(allt); col = np.concatenate(allc); dep = np.concatenate(alld)
    order = np.argsort(dep)
    pc = Poly3DCollection(tri[order], facecolors=col[order], edgecolors="none", linewidths=0)
    ax.add_collection3d(pc)
    pts = np.concatenate([m.vertices for m, _ in parts.values()])
    if zoom is not None:
        lo, hi = zoom
    else:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
    ctr = (lo + hi) / 2
    span = (hi - lo).max() / 2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3)), zoom=1.25)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        fig.text(0.02, 0.97, title, ha="left", va="top", fontsize=10, fontweight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def render_all(cad_dir, fig_dir, S):
    os.makedirs(fig_dir, exist_ok=True)
    H = S["d"].hub_height
    R = S["d"].R
    full = trimesh.load(os.path.join(cad_dir, "turbine_assembly.stl"))
    render_scene({"all": (full, "#d8dde5")}, os.path.join(fig_dir, "cad_01_isometric.png"),
                 elev=14, azim=-48, title="5 kW HAWT - CAD assembly (isometric)",
                 zoom=(np.array([-1.2, -3.4, -1.0]), np.array([4.8, 3.4, 15.6])), figsize=(4.6, 7.2))
    render_scene({"all": (full, "#d8dde5")}, os.path.join(fig_dir, "cad_02_front.png"),
                 elev=0, azim=-90 - 90, title="Upwind view (rotor plane)", figsize=(5.6, 5.4),
                 zoom=(np.array([-0.5, -3.4, H - 3.4]), np.array([1.0, 3.4, H + 3.4])))
    render_sections(S, os.path.join(fig_dir, "cad_05_sections.png"))
    nac = [("hub", "#3a3d4a"), ("nacelle", "#d6d9df"), ("main_shaft", "#9a9da8")]
    parts = {}
    for n, c in nac:
        m = trimesh.load(os.path.join(cad_dir, f"{n}.stl"))
        parts[n] = (m, c)
    render_scene(parts, os.path.join(fig_dir, "cad_04_nacelle.png"), elev=18, azim=-40,
                 title="Hub, generator and main shaft", figsize=(6.0, 4.5))


def render_sections(S, path):
    """Airfoil sections stacked along the span in the rotor plane view (looking along the blade),
    showing chord, twist and the circular root blend."""
    from .cad import _airfoil_xy, _section, R_BLEND
    g, polar, d = S["geom"], S["polar"], S["d"]
    xy = _airfoil_xy(polar)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    stations = [R_BLEND, 1.0, 1.4, 1.8, 2.2, g.R]
    shades = plt.cm.Blues(np.linspace(0.95, 0.45, len(stations)))
    gap = 55.0
    for i, rs in enumerate(stations):
        c = float(np.interp(rs, g.r, g.chord)); th = float(np.interp(rs, g.r, g.twist))
        pts = _section(xy, c, th, rs)
        x = np.array([p.x for p in pts]) * 1000; y = np.array([p.y for p in pts]) * 1000
        off = -i * gap
        ax.fill(y, x + off, color=shades[i], alpha=0.35, lw=0)
        ax.plot(y, x + off, color=shades[i], lw=1.3)
        ax.plot(0, off, "o", color="#191919", ms=3)
        ax.text(110, off, f"r = {rs:.2f} m   chord {c*1000:.0f} mm   twist {np.degrees(th):.1f} deg",
                fontsize=7.5, va="center")
    ax.set_aspect("equal")
    ax.set_xlabel("tangential Y [mm] (rotation direction -> right)")
    ax.set_ylabel("axial X [mm], downwind up")
    ax.set_title("Blade sections along the span (offset vertically for clarity; dot = pitch axis)")
    ax.set_xlim(-170, 420)
    ax.set_ylim(-5 * 55 - 40, 60)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
