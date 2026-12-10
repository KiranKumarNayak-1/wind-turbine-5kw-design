"""Parametric CAD model (CadQuery / OpenCascade) driven by the design results.

Coordinate system (all mm are converted to metres in the exported files):
  +X  downwind, rotor axis along X, rotor plane at X = 0
  +Z  up, ground at Z = 0, hub centre at Z = hub_height
  blade 1 points to +Z, blades 2 and 3 are rotated 120 deg about the rotor axis.
Blade section placement (see report, sec. 4.5): chord direction (LE -> TE) is
(sin(theta), -cos(theta)) in (X, Y), where theta is the local twist; the suction
side faces (cos(theta), sin(theta)). The rotor therefore turns towards +Y at the
top, with the wind blowing along +X.
"""
import numpy as np
import cadquery as cq

N_SECT = 14          # lofted stations on the blade
R_ROOT_OD = 0.200    # m, blade root circle (matches bolt circle + edge distance)
R_BLEND = 0.75       # m, radius at which the circular root has blended into the airfoil
PITCH_AXIS = 0.30    # fraction of chord


def _airfoil_xy(polar, n=72):
    """Closed polygon (x, y) with LE at 0 and TE at 1, ordered TE -> upper -> LE -> lower."""
    xy = np.asarray(polar.airfoil.repanel(n_points_per_side=n // 2).coordinates)
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    return xy


def _section(xy, chord, theta, r, pitch_axis=PITCH_AXIS):
    xa, ya = xy[:, 0] - pitch_axis, xy[:, 1]
    X = np.cos(theta) * ya * chord + np.sin(theta) * xa * chord
    Y = np.sin(theta) * ya * chord - np.cos(theta) * xa * chord
    return [cq.Vector(float(x), float(y), float(r)) for x, y in zip(X, Y)]


def _circle_poly(n, radius, r, like):
    """Polygon circle with n vertices, phased to start at the airfoil's trailing edge so the
    loft does not twist: vertex k goes around in the same sense as the airfoil list."""
    x0, y0 = like[0].x, like[0].y
    ang0 = np.arctan2(y0, x0)
    px = np.array([v.x for v in like]); py = np.array([v.y for v in like])
    area = 0.5 * np.sum(px * np.roll(py, -1) - np.roll(px, -1) * py)   # shoelace: >0 = CCW
    sgn = 1.0 if area >= 0 else -1.0
    th = ang0 + sgn * np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [cq.Vector(float(radius * np.cos(t)), float(radius * np.sin(t)), float(r)) for t in th]


def build_blade(geom, polar):
    """Lofted blade: circular root -> airfoil (blend) -> tip."""
    xy = _airfoil_xy(polar)
    n = len(xy)
    r, chord, twist = geom.r, geom.chord, geom.twist
    stations = np.linspace(R_BLEND, geom.R, N_SECT)
    wires = []
    # root circle (polygon with the same vertex count as the airfoil)
    first = _section(xy, np.interp(stations[0], r, chord), np.interp(stations[0], r, twist), stations[0])
    root = _circle_poly(n, R_ROOT_OD / 2, geom.r_hub, first)
    wires.append(cq.Wire.makePolygon(root + [root[0]]))
    for s in stations:
        c = float(np.interp(s, r, chord))
        th = float(np.interp(s, r, twist))
        pts = _section(xy, c, th, s)
        wires.append(cq.Wire.makePolygon(pts + [pts[0]]))
    solid = cq.Solid.makeLoft(wires, ruled=False)
    blade = cq.Workplane("XY").newObject([solid])
    # root cylinder from the hub flange (r = 0.12 m) out to the start of the blend (r = r_hub)
    root_len = geom.r_hub - 0.12
    root = cq.Workplane("XY").workplane(offset=0.12).circle(R_ROOT_OD / 2).extrude(root_len)
    return blade.union(root)


def build_hub(d):
    R_h = 0.15
    hub = cq.Workplane("YZ").workplane(offset=-0.17).circle(R_h).extrude(0.29)       # X -0.17 .. 0.12
    cone = cq.Solid.makeCone(R_h, 0.0, 0.26, cq.Vector(-0.17, 0, 0), cq.Vector(-1, 0, 0))
    hub = hub.union(cq.Workplane("XY").newObject([cone]))
    # three blade-root sockets (flange rings with bolt circle)
    for k in range(d.n_blades):
        ang = 360.0 / d.n_blades * k
        ring = (cq.Workplane("XY").workplane(offset=0.10).circle(R_ROOT_OD / 2 + 0.015)
                .circle(R_ROOT_OD / 2 - 0.025).extrude(0.02))
        ring = ring.rotate((0, 0, 0), (1, 0, 0), ang)
        hub = hub.union(ring)
    return hub


def build_blade_bolts(d):
    """Return a flat list of bolt solids for one blade root (M10 on bolt circle)."""
    bolts = []
    Rb = d.bolt_circle_dia / 2
    for i in range(d.n_bolts):
        a = 2 * np.pi * i / d.n_bolts
        b = (cq.Workplane("XY").workplane(offset=0.095)
             .center(Rb * np.cos(a), Rb * np.sin(a)).circle(0.005).extrude(0.05))
        bolts.append(b)
    return bolts


def build_nacelle(d, shaft_d):
    gen = cq.Workplane("YZ").workplane(offset=0.12).circle(0.20).extrude(0.30)
    housing = cq.Workplane("YZ").workplane(offset=0.42).circle(0.075).extrude(0.40)
    shaft = cq.Workplane("YZ").workplane(offset=0.0).circle(shaft_d / 2).extrude(0.60)
    yaw_x = d.tower_clearance
    yaw = cq.Workplane("XY").workplane(offset=-0.28).center(yaw_x, 0).circle(0.10).extrude(0.30)
    boom = cq.Workplane("YZ").workplane(offset=0.80).circle(0.025).extrude(1.25)
    fin = cq.Workplane("XY").box(0.45, 0.012, 0.50).translate((2.05 + 0.0, 0, 0.18))
    nacelle = gen.union(housing).union(yaw).union(boom).union(fin)
    return nacelle, shaft


def build_tower(d, tower):
    D, t = tower["D"], tower["t"]
    H = d.hub_height - 0.28
    pole = (cq.Workplane("XY").center(d.tower_clearance, 0).circle(D / 2).circle(D / 2 - t)
            .extrude(H))
    plate = cq.Workplane("XY").center(d.tower_clearance, 0).rect(0.60, 0.60).extrude(0.02)
    return pole.union(plate)


def build_foundation(d, fnd):
    a, hf = float(fnd["a"]), float(fnd["hf"])
    return (cq.Workplane("XY").center(d.tower_clearance, 0).rect(a, a).extrude(-hf))


def assemble(S):
    """Return (assembly, parts dict of cq shapes at assembly positions)."""
    d, geom, polar = S["d"], S["geom"], S["polar"]
    blade = build_blade(geom, polar)
    hub = build_hub(d)
    nacelle, shaft = build_nacelle(d, S["shaft"]["d_std"])
    tower = build_tower(d, S["tower"])
    fnd = build_foundation(d, S["foundation"])
    H = d.hub_height

    parts = {}
    place = lambda wp: wp.translate((0, 0, H))
    parts["blade"] = blade
    parts["hub"] = hub
    parts["nacelle"] = nacelle
    parts["main_shaft"] = shaft
    parts["tower"] = tower
    parts["foundation"] = fnd
    asm = cq.Assembly(name="wind_turbine_5kw")
    asm.add(fnd, name="foundation", color=cq.Color(0.65, 0.65, 0.65))
    asm.add(tower, name="tower", color=cq.Color(0.85, 0.87, 0.9))
    loc_hub = cq.Location(cq.Vector(0, 0, H))
    asm.add(hub, name="hub", loc=loc_hub, color=cq.Color(0.2, 0.2, 0.25))
    asm.add(nacelle, name="nacelle", loc=loc_hub, color=cq.Color(0.9, 0.9, 0.92))
    asm.add(shaft, name="main_shaft", loc=loc_hub, color=cq.Color(0.45, 0.45, 0.5))
    for k in range(d.n_blades):
        ang = 360.0 / d.n_blades * k
        loc = cq.Location(cq.Vector(0, 0, H)) * cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), ang)
        asm.add(blade, name=f"blade_{k+1}", loc=loc, color=cq.Color(0.95, 0.96, 0.98))
    return asm, parts


def export_all(S, outdir):
    import os
    from cadquery import exporters
    os.makedirs(outdir, exist_ok=True)
    asm, parts = assemble(S)
    info = {}
    for name, wp in parts.items():
        shp = wp.val()
        info[name] = dict(volume_m3=float(shp.Volume()), valid=bool(shp.isValid()))
        exporters.export(wp, os.path.join(outdir, f"{name}.step"))
        exporters.export(wp, os.path.join(outdir, f"{name}.stl"), tolerance=5e-4, angularTolerance=0.1)
    asm.save(os.path.join(outdir, "turbine_assembly.step"))
    comp = asm.toCompound()
    exporters.export(cq.Workplane("XY").newObject([comp]), os.path.join(outdir, "turbine_assembly.stl"),
                     tolerance=1e-3, angularTolerance=0.15)
    return info
