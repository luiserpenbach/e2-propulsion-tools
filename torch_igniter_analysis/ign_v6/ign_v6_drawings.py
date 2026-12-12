"""IGN-V6 reference drawings (not to be used as manufacturing drawings; the NX model is the master).

    python ign_v6_drawings.py [output folder]

Writes PNG and SVG files: general arrangement, injector head detail, injector face view,
swirl element, throat disc, spray layout and pressure ladder. All lengths in mm.
Change the values in P and run again.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle, Arc, FancyArrowPatch

P = dict(
    # chamber
    D_ch=20.0, L_ch=60.0, wall=3.0, d_exit=12.0, flange_t=6.0, flange_od=52.0,
    # head
    head_od=30.0, head_len=13.0,
    # ethanol swirl element
    d_noz=1.2, l_noz=0.75, D_sw=7.8, L_sw=4.5, arm=3.3, d_in=1.2, cone_half=43.9,
    # N2O holes
    n_holes=4, d_hole=1.0, r_hole=5.5, hole_ang=30.0, hole_len=4.0, hole_az=(45, 135, 225, 315),
    # rings (centre radius, depth behind the face, section size)
    r_n2o_ring=7.9, z_n2o_ring=4.2, s_ring=2.4, r_eth_ring=7.2, z_eth_ring=8.6,
    # plugs and pressure tap
    plug_z=3.0, plug_hole=5.8, plug_recess=1.0, plug_bore=4.0, plug_az=(0, 180), plug_boss=11.0, plug_thread=8.0,
    pc_z=35.0, pc_az=60,
    # throat disc
    disc_od=52.0, disc_t=6.0, d_entry=12.5, d_t=5.4, spigot_d=6.8, spigot_l=2.0,
    # interface
    pcd=40.0, n_screw=6, screw="M5", screw_az0=30.0, d_port=7.0, port_len=50.0,
    gasket_a=(14.0, 18.0, 1.5), gasket_b=(8.0, 12.0, 1.0),
)

STEEL, CU, E2C, ETH, N2O, GAS = "#c9ced6", "#e8a25c", "#e3e3e3", "#2f7fd1", "#2e9e6b", "#fff3e0"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("drawings")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def poly(ax, pts, fc, hatch=None, ec="k", lw=0.9, z=2, mirror=False):
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))
    if mirror:
        ax.add_patch(Polygon([(x, -y) for x, y in pts], closed=True, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))


def hdim(ax, x1, x2, y, text, off=0.0, fs=7.5, ext=None):
    """Horizontal dimension between x1 and x2 at height y; ext = y where the extension lines start."""
    ax.annotate("", (x1, y), (x2, y), arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color="k", shrinkA=0, shrinkB=0), zorder=9)
    if ext is not None:
        for x in (x1, x2):
            ax.plot([x, x], [ext, y], lw=0.4, color="k", zorder=8)
    ax.text((x1 + x2) / 2 + off, y, text, ha="center", va="bottom", fontsize=fs, zorder=10,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))


def vdim(ax, x, y1, y2, text, fs=7.5, ext=None, ha="left", rot=90):
    ax.annotate("", (x, y1), (x, y2), arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color="k", shrinkA=0, shrinkB=0), zorder=9)
    if ext is not None:
        for y in (y1, y2):
            ax.plot([ext, x], [y, y], lw=0.4, color="k", zorder=8)
    ax.text(x, (y1 + y2) / 2, text, ha="center", va="center", fontsize=fs, rotation=rot, zorder=10,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def note(ax, xy, xytext, text, fs=7.5, ha="left", color="k"):
    ax.annotate(text, xy, xytext, fontsize=fs, ha=ha, va="center", color=color, zorder=11,
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=color, shrinkA=1, shrinkB=0),
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))


def finish(ax, title, xlim, ylim):
    ax.set_aspect("equal"); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")


# --------------------------------------------------------------------------- shared geometry
def stations(p=P):
    R = p["D_ch"] / 2
    z_conv = p["L_ch"] + (R - p["d_exit"] / 2)          # end of the 45 deg convergent
    z_fl = z_conv + p["flange_t"]                       # torch flange face = disc front
    z_disc = z_fl + p["disc_t"]                         # disc back = E2 head face
    a, th = math.radians(p["cone_half"]), math.radians(p["hole_ang"])
    rn = p["d_noz"] / 2
    z_meet = (p["r_hole"] - rn) / (math.tan(th) + math.tan(a))
    return dict(R=R, z_conv=z_conv, z_fl=z_fl, z_disc=z_disc, z_meet=z_meet, r_meet=rn + z_meet * math.tan(a),
                z_focus=p["r_hole"] / math.tan(th), z_wall=(R - rn) / math.tan(a))


def swirl_cavity(p=P):
    """Half profile of the swirl element cavity (z negative = behind the face)."""
    rn, Rs = p["d_noz"] / 2, p["D_sw"] / 2
    z1 = -p["l_noz"]; z2 = z1 - (Rs - rn); z3 = z2 - p["L_sw"]
    return [(0, 0), (0, rn), (z1, rn), (z2, Rs), (z3, Rs), (z3, 0)], (z1, z2, z3)


def diamond(ax, zc, rc, s, fc, z=4):
    h = s / 2
    for sg in (1, -1) if False else (1,):
        ax.add_patch(Polygon([(zc - h, rc * sg), (zc, (rc + h) * sg), (zc + h, rc * sg), (zc, (rc - h) * sg)],
                             closed=True, fc=fc, ec="k", lw=0.7, zorder=z))


def hole_poly(p=P):
    """N2O hole as a parallelogram in the (z, r) half plane."""
    th = math.radians(p["hole_ang"]); L = p["hole_len"]; d = p["d_hole"]
    r0 = p["r_hole"]; z1, r1 = -L * math.cos(th), r0 + L * math.sin(th)
    w = d / 2 / math.cos(th)
    return [(0, r0 - w), (0, r0 + w), (z1, r1 + w), (z1, r1 - w)], (z1, r1)


def draw_head(ax, p=P, sign=1, plane="plug", detail=False):
    """Internal features of the head in one half (sign +1 upper, -1 lower)."""
    f = lambda pts: [(x, y * sign) for x, y in pts]
    if plane == "hole":
        hp, (z1, r1) = hole_poly(p)
        ax.add_patch(Polygon(f(hp), closed=True, fc=N2O, ec="k", lw=0.6, zorder=4))
    h = p["s_ring"] / 2
    for zc, rc, col in ((-p["z_n2o_ring"], p["r_n2o_ring"], N2O), (-p["z_eth_ring"], p["r_eth_ring"], ETH)):
        ax.add_patch(Polygon(f([(zc - h, rc), (zc, rc + h), (zc + h, rc), (zc, rc - h)]), closed=True, fc=col, ec="k", lw=0.7, zorder=4))


def body_half(p=P):
    s = stations(p); R = s["R"]; Ro = R + p["wall"]; Rh = p["head_od"] / 2
    zt = -p["head_len"]
    outer = [(zt, 0), (zt, Rh), (-1.5, Rh), (-1.5 + (Rh - Ro), Ro), (s["z_conv"], Ro), (s["z_conv"], p["flange_od"] / 2),
             (s["z_fl"], p["flange_od"] / 2), (s["z_fl"], p["d_exit"] / 2), (s["z_conv"], p["d_exit"] / 2),
             (p["L_ch"], R), (0, R), (0, 0)]
    return outer


# --------------------------------------------------------------------------- 1 general arrangement
def general_arrangement(p=P):
    s = stations(p); R = s["R"]; Ro = R + p["wall"]
    fig, ax = plt.subplots(figsize=(15, 8.2))
    # body
    bh = body_half(p)
    poly(ax, bh, STEEL, hatch="////", mirror=True)
    cav, (z1, z2, z3) = swirl_cavity(p)
    poly(ax, cav, ETH, mirror=True, z=3, lw=0.7)
    draw_head(ax, p, +1, "plug"); draw_head(ax, p, -1, "hole")
    # tangential inlet (lower half, cut across) and its ring
    zin = z3 + p["d_in"] / 2 + 0.3
    ax.add_patch(Circle((zin, -p["arm"]), p["d_in"] / 2, fc="white", ec=ETH, lw=1.0, zorder=5))
    # spark plug boss and hole (upper half), plug shown simplified
    zp, hb, hh = p["plug_z"], p["plug_boss"] / 2, p["plug_hole"] / 2
    r_b = Ro + p["plug_thread"] - p["wall"] + p["plug_recess"] + 1.0
    poly(ax, [(zp - hb, Ro - 0.3), (zp - hb, r_b), (zp + hb, r_b), (zp + hb, Ro - 0.3)], STEEL, hatch="////", z=2)
    hr = p["plug_bore"] / 2; Rr = R + p["plug_recess"]
    poly(ax, [(zp - hr, R), (zp - hr, Rr), (zp - hh, Rr), (zp - hh, r_b), (zp + hh, r_b), (zp + hh, Rr), (zp + hr, Rr), (zp + hr, R)], "white", z=3, lw=0.7)
    poly(ax, [(zp - hh + 0.25, R + p["plug_recess"]), (zp - hh + 0.25, r_b + 7), (zp + hh - 0.25, r_b + 7),
              (zp + hh - 0.25, R + p["plug_recess"])], "#8a8f98", z=4, lw=0.6)
    poly(ax, [(zp - 4.5, r_b), (zp - 4.5, r_b + 4), (zp + 4.5, r_b + 4), (zp + 4.5, r_b)], "#8a8f98", z=4, lw=0.6)
    ax.plot([zp, zp], [R + 0.2, R + p["plug_recess"]], color="gold", lw=2.2, zorder=6)
    # pc tap (upper half)
    zc = p["pc_z"]
    poly(ax, [(zc - 4.5, Ro - 0.3), (zc - 4.5, Ro + 7), (zc + 4.5, Ro + 7), (zc + 4.5, Ro - 0.3)], STEEL, hatch="////", z=2)
    poly(ax, [(zc - 2.1, R + 2), (zc - 2.1, Ro + 7), (zc + 2.1, Ro + 7), (zc + 2.1, R + 2)], "white", z=3, lw=0.7)
    poly(ax, [(zc - 0.4, R), (zc - 0.4, R + 2), (zc + 0.4, R + 2), (zc + 0.4, R)], "white", z=3, lw=0.5)
    # throat disc
    rt, re = p["d_t"] / 2, p["d_entry"] / 2
    zt0 = s["z_fl"] + (re - rt); zs = s["z_disc"] + p["spigot_l"]
    disc = [(s["z_fl"], re), (s["z_fl"], p["disc_od"] / 2), (s["z_disc"], p["disc_od"] / 2), (s["z_disc"], p["spigot_d"] / 2),
            (zs, p["spigot_d"] / 2), (zs, rt), (zt0, rt)]
    poly(ax, disc, CU, hatch="\\\\\\\\", mirror=True)
    # E2 head
    ze = s["z_disc"] + 26
    e2 = [(s["z_disc"], p["d_port"] / 2), (s["z_disc"], p["disc_od"] / 2 + 4), (ze, p["disc_od"] / 2 + 4), (ze, p["d_port"] / 2)]
    poly(ax, e2, E2C, hatch="....", mirror=True, lw=0.7)
    # gaskets
    for (di, do, t), zf, side in ((p["gasket_a"], s["z_fl"], -1), (p["gasket_b"], s["z_disc"], -1)):
        poly(ax, [(zf - t * 0.7, di / 2), (zf - t * 0.7, do / 2), (zf + t * 0.3, do / 2), (zf + t * 0.3, di / 2)], "#7a4a1e", mirror=True, z=6, lw=0.5)
    # screw (lower half, rotated into the plane)
    rs = p["pcd"] / 2
    poly(ax, [(s["z_conv"] - 5, -rs - 4.25), (s["z_conv"] - 5, -rs + 4.25), (s["z_conv"], -rs + 4.25), (s["z_conv"], -rs - 4.25)], "#555", z=6, lw=0.5)
    poly(ax, [(s["z_conv"], -rs - 2.5), (s["z_conv"], -rs + 2.5), (s["z_disc"] + 9, -rs + 2.5), (s["z_disc"] + 9, -rs - 2.5)], "#777", z=6, lw=0.5)
    # hot gas tint
    ax.add_patch(Polygon([(0, -R), (0, R), (p["L_ch"], R), (s["z_conv"], p["d_exit"] / 2), (s["z_fl"], p["d_exit"] / 2), (s["z_fl"], -p["d_exit"] / 2),
                          (s["z_conv"], -p["d_exit"] / 2), (p["L_ch"], -R)], closed=True, fc=GAS, ec="none", zorder=1))
    # spray: cone and N2O stream (lower half)
    a = math.radians(p["cone_half"])
    for sg in (1, -1):
        ax.plot([0, s["z_wall"]], [sg * p["d_noz"] / 2, sg * R], color=ETH, lw=1.2, zorder=5)
    ax.plot([0, s["z_focus"]], [-p["r_hole"], 0], color=N2O, lw=1.2, ls="--", zorder=5)
    ax.plot(s["z_meet"], -s["r_meet"], "o", color="k", ms=3.5, zorder=7)
    ax.axhline(0, color="k", lw=0.5, ls=(0, (12, 3, 2, 3)), zorder=8)
    # dimensions: lengths along the top
    yt = 31
    hdim(ax, -p["head_len"], 0, yt, f"head {p['head_len']:.0f}", ext=p["head_od"] / 2)
    hdim(ax, 0, p["L_ch"], yt, f"chamber cylinder {p['L_ch']:.0f}", ext=R)
    hdim(ax, p["L_ch"], s["z_conv"], yt, f"{s['z_conv'] - p['L_ch']:.0f}", ext=R)
    hdim(ax, s["z_conv"], s["z_fl"], yt, f"flange {p['flange_t']:.0f}", ext=p["flange_od"] / 2)
    hdim(ax, s["z_fl"], s["z_disc"], yt + 3.2, f"disc {p['disc_t']:.0f}", ext=p["disc_od"] / 2)
    hdim(ax, 0, p["plug_z"], 28.0, f"plug {p['plug_z']:.0f}", ext=R, off=7, fs=7)
    hdim(ax, 0, p["pc_z"], 22.3, f"pressure tap {p['pc_z']:.0f} (at {p['pc_az']}°, turned into the plane)", ext=None, off=12, fs=7)
    # diameters
    vdim(ax, 22, -R, R, f"Ø{p['D_ch']:.0f}")
    vdim(ax, 52, -Ro, Ro, f"Ø{2 * Ro:.0f}")
    vdim(ax, -p["head_len"] - 3, -p["head_od"] / 2, p["head_od"] / 2, f"Ø{p['head_od']:.0f}", ext=-p["head_len"])
    vdim(ax, s["z_conv"] + 3, -p["d_exit"] / 2, p["d_exit"] / 2, f"Ø{p['d_exit']:.0f}", fs=7)
    vdim(ax, ze + 4, -p["d_port"] / 2, p["d_port"] / 2, f"Ø{p['d_port']:.0f} port", ext=ze, rot=0, fs=7)
    vdim(ax, s["z_disc"] + 32 + 6, -p["flange_od"] / 2, p["flange_od"] / 2, f"Ø{p['flange_od']:.0f} flange and disc", ext=s["z_disc"])
    vdim(ax, s["z_disc"] + 21, -rs, rs, f"PCD {p['pcd']:.0f}, {p['n_screw']} x {p['screw']}", fs=7)
    # notes
    note(ax, (zp, R + 0.6), (zp + 11, 16.5), "electrode 1 mm behind\nthe wall, Ø4 opening", fs=7)
    note(ax, (z2 - 2, 1.5), (-34, 9), "ethanol swirl element\n(see head detail)", ha="center")
    note(ax, (-p["z_n2o_ring"], -p["r_n2o_ring"]), (-34, -10), "N2O ring", ha="center", color=N2O)
    note(ax, (-p["z_eth_ring"], p["r_eth_ring"]), (-34, 17), "ethanol ring", ha="center", color=ETH)
    note(ax, (s["z_meet"], -s["r_meet"]), (13, -17.5), f"N2O stream meets the ethanol\nsheet {s['z_meet']:.1f} from the face", fs=7)
    note(ax, (s["z_wall"], R), (15, 5.5), f"ethanol sheet reaches\nthe wall at {s['z_wall']:.0f}", fs=7, color=ETH)
    note(ax, (s["z_fl"] + 3, 16), (s["z_fl"] - 19, 21.5), f"CuCrZr throat disc, throat Ø{p['d_t']}", ha="center", fs=7)
    note(ax, (s["z_fl"] - 0.5, p["gasket_a"][1] / 2 - 1), (s["z_fl"] - 19, 17.5), "Cu gasket A 14 x 18 x 1.5", ha="center", fs=7)
    note(ax, (s["z_disc"], p["gasket_b"][1] / 2 - 1), (s["z_disc"] + 4, 11.5), "Cu gasket B 8 x 12 x 1", fs=7)
    ax.text(s["z_disc"] + 13, -26.5, "E2 injector head", fontsize=8, ha="center", bbox=dict(fc="white", ec="none", pad=1))
    ax.text(30, 0.8, "hot gas", fontsize=8, color="#b35c00", ha="center")
    ax.text(-p["head_len"] - 22, 33, "Upper half: section through a spark plug (0°)", fontsize=8)
    ax.text(-p["head_len"] - 22, -34.5, "Lower half: section through an N2O hole (45°); screw rotated into the plane", fontsize=8)
    finish(ax, "IGN-V6 general arrangement (reference, dimensions in mm)", (-48, s["z_disc"] + 48), (-37, 38))
    save(fig, "01_general_arrangement")


# --------------------------------------------------------------------------- 2 head detail
def head_detail(p=P):
    s = stations(p); R = s["R"]
    fig, ax = plt.subplots(figsize=(13, 10.5))
    zt = -p["head_len"]; Rh = p["head_od"] / 2; Ro = R + p["wall"]
    for sg in (1, -1):
        pts = [(zt, 0), (zt, Rh), (-1.5, Rh), (-1.5 + (Rh - Ro), Ro), (9, Ro), (9, R), (0, R), (0, 0)]
        poly(ax, [(x, y * sg) for x, y in pts], STEEL, hatch="///")
    cav, (z1, z2, z3) = swirl_cavity(p)
    poly(ax, cav, ETH, mirror=True, z=3, lw=0.8)
    draw_head(ax, p, +1, "plug"); draw_head(ax, p, -1, "hole")
    zin = z3 + p["d_in"] / 2 + 0.3
    ax.add_patch(Circle((zin, -p["arm"]), p["d_in"] / 2, fc="white", ec=ETH, lw=1.2, zorder=5))
    ax.add_patch(Circle((zin, p["arm"]), p["d_in"] / 2, fc="white", ec=ETH, lw=1.2, zorder=5))
    ax.plot([zin, -p["z_eth_ring"]], [p["arm"] + 0.6, p["r_eth_ring"] - 1.2], color=ETH, lw=0.8, ls=":", zorder=5)
    ax.add_patch(Polygon([(0, -R), (0, R), (9, R), (9, -R)], closed=True, fc=GAS, ec="none", zorder=1))
    a = math.radians(p["cone_half"]); th = math.radians(p["hole_ang"])
    for sg in (1, -1):
        ax.plot([0, 9], [sg * p["d_noz"] / 2, sg * (p["d_noz"] / 2 + 9 * math.tan(a))], color=ETH, lw=1.3, zorder=5)
    ax.plot([0, 9], [-p["r_hole"], -(p["r_hole"] - 9 * math.tan(th))], color=N2O, lw=1.3, ls="--", zorder=5)
    ax.plot(s["z_meet"], -s["r_meet"], "o", color="k", ms=4, zorder=7)
    ax.axhline(0, color="k", lw=0.5, ls=(0, (12, 3, 2, 3)), zorder=8)
    # plug hole upper half
    zp, hh = p["plug_z"], p["plug_hole"] / 2
    hb = p["plug_boss"] / 2
    poly(ax, [(zp - hb, Ro - 0.2), (zp - hb, Ro + 3), (zp + hb, Ro + 3), (zp + hb, Ro - 0.2)], STEEL, hatch="///", z=2)
    hr = p["plug_bore"] / 2; Rr = R + p["plug_recess"]
    poly(ax, [(zp - hr, R), (zp - hr, Rr), (zp - hh, Rr), (zp - hh, Ro + 3), (zp + hh, Ro + 3), (zp + hh, Rr), (zp + hr, Rr), (zp + hr, R)], "white", z=3, lw=0.7)
    ax.plot([zp, zp], [R + 0.2, R + p["plug_recess"]], color="gold", lw=3, zorder=6)
    # dims: swirl element
    hdim(ax, z1, 0, -1.6, f"{p['l_noz']}", fs=7)
    hdim(ax, z3, z2, 1.3, f"swirl chamber {p['L_sw']}", fs=7.5)
    hdim(ax, z2, z1, 1.3, f"{z1 - z2:.1f}", fs=7)
    vdim(ax, z3 - 0.9, -p["D_sw"] / 2, p["D_sw"] / 2, f"Ø{p['D_sw']}", fs=8, ext=z3)
    note(ax, (-0.4, p["d_noz"] / 2), (-3.0, 5.6), f"nozzle Ø{p['d_noz']}", fs=8, color=ETH, ha="center")
    note(ax, ((z1 + z2) / 2, -(p["d_noz"] / 2 + (z1 - (z1 + z2) / 2))), (-2.4, -3.3), "90° cone", fs=8, ha="center")
    note(ax, (zin, -p["arm"] - 0.6), (-11.5, -5.5), f"2 tangential inlets Ø{p['d_in']}\non arm radius {p['arm']}\n(teardrop, apex to the face)", fs=7.5, ha="center", color=ETH)
    # dims: N2O hole
    hp, (zh, rh) = hole_poly(p)
    note(ax, (zh / 2, -(p["r_hole"] + (rh - p["r_hole"]) / 2)), (3.5, -8.6), f"{p['n_holes']} N2O holes Ø{p['d_hole']} x {p['hole_len']} long\n{p['hole_ang']:.0f}° inward, aimed at the axis", fs=8, color=N2O)
    vdim(ax, 1.4, -p["r_hole"], 0, f"r {p['r_hole']}", fs=8, ext=0)
    ax.add_patch(Arc((0, -p["r_hole"]), 9, 9, theta1=0, theta2=p["hole_ang"], lw=0.6, color="k", zorder=9))
    ax.plot([0, 5.5], [-p["r_hole"], -p["r_hole"]], lw=0.4, color="k", zorder=8)
    ax.text(5.0, -p["r_hole"] + 0.75, f"{p['hole_ang']:.0f}°", fontsize=8)
    ax.add_patch(Arc((0, p["d_noz"] / 2), 8, 8, theta1=0, theta2=p["cone_half"], lw=0.6, color="k", zorder=9))
    ax.plot([0, 5], [p["d_noz"] / 2] * 2, lw=0.4, color="k", zorder=8)
    ax.text(4.3, 1.6, f"{p['cone_half']:.0f}°", fontsize=8, color=ETH)
    note(ax, (s["z_meet"], -s["r_meet"]), (5.2, -2.2), f"meeting point\nz {s['z_meet']:.1f}, r {s['r_meet']:.1f}", fs=7.5)
    # rings
    note(ax, (-p["z_n2o_ring"], -p["r_n2o_ring"] - 1.2), (-9.5, -12.8), f"N2O ring: centre r {p['r_n2o_ring']}, {p['z_n2o_ring']} behind the face,\n{p['s_ring']} x {p['s_ring']} diamond section", fs=7.5, ha="center", color=N2O)
    note(ax, (-p["z_eth_ring"], p["r_eth_ring"] + 1.2), (-9.0, 13.0), f"ethanol ring: centre r {p['r_eth_ring']}, {p['z_eth_ring']} behind the face,\n{p['s_ring']} x {p['s_ring']} diamond section", fs=7.5, ha="center", color=ETH)
    # walls
    w1 = p["z_eth_ring"] - p["z_n2o_ring"] - p["s_ring"] / 2 * 1.0
    note(ax, (-(p["z_n2o_ring"] + p["z_eth_ring"]) / 2, (p["r_n2o_ring"] + p["r_eth_ring"]) / 2), (-17.5, 6.5), "wall between ethanol\nand N2O ≥ 1.8", fs=7.5, ha="center")
    hdim(ax, -p["z_n2o_ring"] + p["s_ring"] / 2, 0, -p["r_n2o_ring"] - 2.2 + 0.0, f"{p['z_n2o_ring'] - p['s_ring'] / 2:.1f}", fs=7, ext=-p["r_n2o_ring"])
    hdim(ax, 0, zp, 12.2, f"plug axis {p['plug_z']:.0f}", fs=7.5, ext=R)
    vdim(ax, zp + hh + 1.0, R, R + p["plug_recess"], "1", fs=7, rot=0)
    note(ax, (zp, R + 2.4), (-4.5, 16.9), f"1/4-32 UNEF plug thread (Ø{p['plug_hole']} tap drill),\nØ{p['plug_bore']:.0f} x 1 opening to the chamber", fs=7.5, ha="center")
    vdim(ax, 7.6, -R, R, f"chamber Ø{p['D_ch']:.0f}", fs=8)
    hdim(ax, zt, 0, -Rh - 1.4, f"head {p['head_len']:.0f} (minimum)", fs=7.5, ext=-Rh)
    ax.text(zt - 6.5, 18.3, "Upper half: plane of a spark plug (0°)", fontsize=8)
    ax.text(zt - 6.5, -18.0, "Lower half: plane of an N2O hole (45°). Feed ports and metering orifice inserts follow the NX layout.", fontsize=8)
    finish(ax, "IGN-V6 injector head detail (reference, dimensions in mm)", (zt - 8, 11), (-19, 19.5))
    save(fig, "02_injector_head_detail")


# --------------------------------------------------------------------------- 3 face view
def face_view(p=P):
    s = stations(p); R = s["R"]; Ro = R + p["wall"]
    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    ax.add_patch(Circle((0, 0), p["flange_od"] / 2, fc="#f2f3f5", ec="k", lw=0.9))
    ax.add_patch(Circle((0, 0), Ro, fc=STEEL, ec="k", lw=0.9, hatch="////"))
    ax.add_patch(Circle((0, 0), R, fc=GAS, ec="k", lw=1.0))
    ax.add_patch(Circle((0, 0), p["D_sw"] / 2, fc="none", ec=ETH, lw=0.8, ls="--"))
    ax.add_patch(Circle((0, 0), p["d_noz"] / 2, fc=ETH, ec="k", lw=0.6))
    ax.add_patch(Circle((0, 0), p["r_hole"], fc="none", ec="k", lw=0.4, ls=(0, (8, 3, 2, 3))))
    ax.add_patch(Circle((0, 0), s["r_meet"], fc="none", ec="k", lw=0.5, ls=":"))
    ax.add_patch(Circle((0, 0), p["pcd"] / 2, fc="none", ec="k", lw=0.4, ls=(0, (8, 3, 2, 3))))
    for az in p["hole_az"]:
        a = math.radians(az); x, y = p["r_hole"] * math.cos(a), p["r_hole"] * math.sin(a)
        ax.add_patch(Circle((x, y), p["d_hole"] / 2, fc=N2O, ec="k", lw=0.6, zorder=5))
        ax.add_patch(FancyArrowPatch((x, y), (0.12 * x, 0.12 * y), arrowstyle="-|>", mutation_scale=8, color=N2O, lw=1.0, zorder=4))
        ax.text(1.42 * x, 1.42 * y, f"{az}°", fontsize=8, ha="center", va="center", color=N2O)
    for az in p["plug_az"]:
        a = math.radians(az); c, sn = math.cos(a), math.sin(a)
        hb, hh = p["plug_boss"] / 2, p["plug_hole"] / 2; r_b = Ro + 7
        pts = [(Ro - 0.3, -hb), (r_b, -hb), (r_b, hb), (Ro - 0.3, hb)]
        ax.add_patch(Polygon([(x * c - y * sn, x * sn + y * c) for x, y in pts], closed=True, fc=STEEL, ec="k", lw=0.8, hatch="////", zorder=3))
        hr = p["plug_bore"] / 2
        pts = [(R - 0.1, -hr), (R + 1, -hr), (R + 1, -hh), (r_b, -hh), (r_b, hh), (R + 1, hh), (R + 1, hr), (R - 0.1, hr)]
        ax.add_patch(Polygon([(x * c - y * sn, x * sn + y * c) for x, y in pts], closed=True, fc="white", ec="k", lw=0.6, zorder=4))
        ax.plot([(R + 0.2) * c, (R + 1.0) * c], [(R + 0.2) * sn, (R + 1.0) * sn], color="gold", lw=3, zorder=6)
        ax.text((r_b + 3.2) * c, (r_b + 3.2) * sn + 0, f"plug\n{az}°", fontsize=8, ha="center", va="center")
    for k in range(p["n_screw"]):
        az = p["screw_az0"] + k * 360 / p["n_screw"]; a = math.radians(az)
        x, y = p["pcd"] / 2 * math.cos(a), p["pcd"] / 2 * math.sin(a)
        ax.add_patch(Circle((x, y), 2.75, fc="white", ec="k", lw=0.8, zorder=5))
        ax.add_patch(Circle((x, y), 4.25, fc="none", ec="k", lw=0.4, ls=":", zorder=5))
        ax.text(x * 1.0 + 1.6, y * 1.0 + (5.6 if y > 0 else -5.6), f"{az:.0f}°", fontsize=7, ha="center", va="center")
    # swirl inlets (in the head, hidden lines)
    for sg in (1, -1):
        ax.plot([sg * 0.0, sg * 6.4], [sg * p["arm"], sg * p["arm"]], color=ETH, lw=3.2, alpha=0.45, solid_capstyle="butt", zorder=3)
        ax.add_patch(FancyArrowPatch((sg * 6.2, sg * p["arm"]), (sg * 1.0, sg * p["arm"]), arrowstyle="-|>", mutation_scale=7, color=ETH, lw=0.8, zorder=6))
    ax.axhline(0, color="k", lw=0.4, ls=(0, (12, 3, 2, 3))); ax.axvline(0, color="k", lw=0.4, ls=(0, (12, 3, 2, 3)))
    note(ax, (p["r_hole"] * math.cos(math.radians(45)), p["r_hole"] * math.sin(math.radians(45))), (17, 22),
         f"{p['n_holes']} N2O holes Ø{p['d_hole']} on r {p['r_hole']}\naimed at the axis", fs=8, color=N2O)
    note(ax, (-s["r_meet"] * 0.5, -s["r_meet"] * 0.87), (-25.5, -21), f"dotted: N2O meets the ethanol\nsheet, r {s['r_meet']:.1f}", fs=8, ha="center")
    note(ax, (-p["D_sw"] / 2 * 0.71, p["D_sw"] / 2 * 0.71), (-23, 22), f"dashed: swirl chamber Ø{p['D_sw']}\n(inside the head), with the\ntwo tangential ethanol inlets", fs=8, ha="center", color=ETH)
    note(ax, (0, -R), (5, -24.5), f"chamber Ø{p['D_ch']:.0f}, wall {p['wall']:.0f}", fs=8)
    note(ax, (p["pcd"] / 2 * math.cos(math.radians(-30)), p["pcd"] / 2 * math.sin(math.radians(-30)) ), (22, -26.5),
         f"{p['n_screw']} x {p['screw']} on PCD {p['pcd']:.0f}\n(dotted: screw head)", fs=8, ha="center")
    ax.text(0, -32.5, f"View from the throat towards the injector face. 0° = plug A. Pressure tap at {p['pc_az']}°, {p['pc_z']:.0f} mm from the face.",
            fontsize=8, ha="center")
    finish(ax, "IGN-V6 injector face and flange (reference, dimensions in mm)", (-34, 34), (-34, 31))
    save(fig, "03_injector_face")


# --------------------------------------------------------------------------- 4 swirl element
def swirl_element(p=P):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1, 1.05]))
    Rs, rn, rin, arm = p["D_sw"] / 2, p["d_noz"] / 2, p["d_in"] / 2, p["arm"]
    # cross-section at the inlet plane
    a1.add_patch(Circle((0, 0), 7.0, fc=STEEL, ec="k", lw=0.9, hatch="////"))
    a1.add_patch(Circle((0, 0), Rs, fc="#d8e9fa", ec="k", lw=1.0, zorder=3))
    for sg in (1, -1):
        a1.add_patch(Polygon([(0, sg * (arm - rin)), (sg * 7.2, sg * (arm - rin)), (sg * 7.2, sg * (arm + rin)), (0, sg * (arm + rin))], closed=True,
                             fc="#d8e9fa", ec="k", lw=0.8, zorder=2))
        a1.add_patch(FancyArrowPatch((sg * 6.8, sg * arm), (sg * 1.5, sg * arm), arrowstyle="-|>", mutation_scale=10, color=ETH, lw=1.4, zorder=6))
    a1.add_patch(Circle((0, 0), rn, fc="white", ec="k", lw=0.8, zorder=5))
    a1.add_patch(Circle((0, 0), rn * 0.72, fc="none", ec="k", lw=0.5, ls=":", zorder=6))
    a1.add_patch(Arc((0, 0), 4.2, 4.2, theta1=200, theta2=110, lw=1.0, color=ETH, zorder=6))
    a1.add_patch(FancyArrowPatch((-0.75, 1.95), (-1.0, 1.85), arrowstyle="-|>", mutation_scale=9, color=ETH, lw=1.0, zorder=7))
    a1.axhline(0, color="k", lw=0.4, ls=(0, (12, 3, 2, 3))); a1.axvline(0, color="k", lw=0.4, ls=(0, (12, 3, 2, 3)))
    vdim(a1, 5.6, 0, arm, f"arm {arm}", fs=8, ext=0)
    vdim(a1, -6.3, -arm - rin, -arm + rin, f"Ø{p['d_in']}", fs=8, rot=0)
    hdim(a1, -Rs, Rs, -5.6, f"swirl chamber Ø{p['D_sw']}", fs=8, ext=0)
    note(a1, (rn * 0.7, -rn * 0.7), (3.4, -2.3), f"nozzle Ø{p['d_noz']}\n(air core Ø0.87)", fs=8)
    finish(a1, "Section A-A: inlet plane, seen from the face", (-8.3, 8.3), (-8.3, 8.3))
    # axial section
    cav, (z1, z2, z3) = swirl_cavity(p)
    poly(a2, [(z3 - 2, 0), (z3 - 2, 6.5), (0, 6.5), (0, 0)], STEEL, hatch="////", mirror=True)
    poly(a2, cav, "#d8e9fa", mirror=True, z=3)
    zin = z3 + rin + 0.3
    # teardrop inlet seen along its axis (apex towards the face)
    for sg in (1, -1):
        t = [(zin + rin * math.cos(math.radians(k)), sg * arm + rin * math.sin(math.radians(k))) for k in range(45, 316, 5)]
        t.append((zin + rin * math.sqrt(2), sg * arm))
        a2.add_patch(Polygon(t, closed=True, fc="white", ec=ETH, lw=1.2, zorder=5))
    a2.axhline(0, color="k", lw=0.4, ls=(0, (12, 3, 2, 3)))
    a2.plot([0, 2.6], [rn, rn + 2.6 * math.tan(math.radians(p["cone_half"]))], color=ETH, lw=1.3)
    a2.plot([0, 2.6], [-rn, -rn - 2.6 * math.tan(math.radians(p["cone_half"]))], color=ETH, lw=1.3)
    hdim(a2, z3, z2, 4.6, f"{p['L_sw']}", fs=8, ext=Rs)
    hdim(a2, z2, z1, 4.6, f"{z1 - z2:.1f}", fs=8)
    hdim(a2, z1, 0, 4.6, f"{p['l_noz']}", fs=8, ext=rn)
    hdim(a2, z3, zin, -5.6, f"{zin - z3:.1f}", fs=8, ext=-arm)
    vdim(a2, z3 - 1.1, -Rs, Rs, f"Ø{p['D_sw']}", fs=8, ext=z3)
    vdim(a2, 1.0, -rn, rn, f"Ø{p['d_noz']}", fs=8, rot=0)
    note(a2, ((z1 + z2) / 2, (rn + Rs) / 2), (-1.4, 5.9), "90° included", fs=8, ha="center")
    note(a2, (zin + rin * 1.3, -arm), (-3.6, -6.1), "teardrop inlet:\n45° roof, apex towards the face", fs=8, ha="center", color=ETH)
    a2.text(1.6, 3.3, f"spray cone\n{2 * p['cone_half']:.0f}°", fontsize=8, color=ETH, ha="center")
    a2.text(z3 - 1.0, -7.4, "build direction", fontsize=8); a2.add_patch(FancyArrowPatch((z3 + 3.2, -7.2), (z3 + 6.2, -7.2), arrowstyle="-|>", mutation_scale=10, lw=0.8))
    finish(a2, "Axial section", (z3 - 3.2, 3.6), (-8.3, 7.4))
    fig.suptitle("IGN-V6 ethanol swirl element (reference, dimensions in mm)", fontsize=11, fontweight="bold", x=0.02, ha="left")
    save(fig, "04_swirl_element")


# --------------------------------------------------------------------------- 5 throat disc
def throat_disc(p=P):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    rt, re, Rd = p["d_t"] / 2, p["d_entry"] / 2, p["disc_od"] / 2
    t, sl = p["disc_t"], p["spigot_l"]; zt0 = re - rt
    disc = [(0, re), (0, Rd), (t, Rd), (t, p["spigot_d"] / 2), (t + sl, p["spigot_d"] / 2), (t + sl, rt + 0.3), (t + sl - 0.3, rt), (zt0, rt)]
    poly(ax, disc, CU, hatch="\\\\\\", mirror=True)
    rs = p["pcd"] / 2
    for sg in (1, -1):
        poly(ax, [(0, sg * (rs - 2.75)), (0, sg * (rs + 2.75)), (t, sg * (rs + 2.75)), (t, sg * (rs - 2.75))], "white", z=4, lw=0.7)
    gb = p["gasket_b"]
    for sg in (1, -1):
        poly(ax, [(t - 0.75, sg * gb[0] / 2), (t - 0.75, sg * (gb[1] / 2 + 0.1)), (t, sg * (gb[1] / 2 + 0.1)), (t, sg * gb[0] / 2)], "white", z=4, lw=0.7)
    ax.axhline(0, color="k", lw=0.5, ls=(0, (12, 3, 2, 3)))
    hdim(ax, 0, t, Rd + 2.2, f"{t:.0f}", ext=Rd)
    hdim(ax, t, t + sl, Rd + 2.2, f"{sl:.0f}", ext=p["spigot_d"] / 2)
    hdim(ax, 0, zt0, -12.0, f"{zt0:.2f}", ext=-rt, fs=7.5, off=-4)
    hdim(ax, zt0, t + sl, -9.3, f"{t + sl - zt0:.2f}", ext=-rt, fs=7.5)
    ax.text(t + sl + 1.2, -9.6, "straight throat bore", fontsize=7.5)
    vdim(ax, -2.2, -re, re, f"Ø{p['d_entry']}", ext=0)
    vdim(ax, t + sl + 1.6, -rt, rt, f"Ø{p['d_t']} H8", ext=t + sl, fs=8)
    vdim(ax, t + sl + 4.4, -p["spigot_d"] / 2, p["spigot_d"] / 2, f"Ø{p['spigot_d']} spigot", ext=t + sl, fs=8)
    vdim(ax, -5.5, -Rd, Rd, f"Ø{p['disc_od']:.0f}", ext=0)
    vdim(ax, t + sl + 7.6, -rs, rs, f"PCD {p['pcd']:.0f}", ext=t, fs=8)
    note(ax, (t / 2, rs), (15.5, rs + 3), f"{p['n_screw']} holes Ø5.5 for {p['screw']}", fs=8)
    note(ax, (zt0 / 2, (re + rt) / 2 + 0.2), (-13, 12), "45° convergent,\nR2 blend into the throat", ha="center")
    note(ax, (t - 0.4, gb[1] / 2 - 1), (15.5, 11), f"counterbore Ø{gb[1] + 0.2:.1f} x 0.75 deep\nfor Cu gasket B {gb[0]:.0f} x {gb[1]:.0f} x {gb[2]:.0f}", fs=8)
    note(ax, (t + sl - 0.15, rt + 0.15), (15.5, 4.5), "0.3 x 45° exit chamfer", fs=8)
    note(ax, (0, 8), (-13, 18.5), "front face seals on Cu gasket A\n(14 x 18 x 1.5, groove in the torch flange)", fs=8, ha="center")
    ax.text(-19, -Rd - 4.5, "Material CuCrZr (C18150 / CW106C, aged). Faces flat and parallel within 0.02, Ra 1.6. Throat reamed, no burr.\n"
            "The spigot centres the throat in the Ø7 E2 port. Flow from left to right.", fontsize=8)
    finish(ax, "IGN-V6 CuCrZr throat disc (reference, dimensions in mm)", (-21, 31), (-Rd - 6.5, Rd + 6))
    save(fig, "05_throat_disc")


# --------------------------------------------------------------------------- 6 spray layout
def spray_layout(p=P):
    s = stations(p); R = s["R"]
    fig, ax = plt.subplots(figsize=(12, 7.6))
    ax.add_patch(Polygon([(0, -R), (0, R), (26, R), (26, -R)], closed=True, fc=GAS, ec="none"))
    ax.plot([0, 0], [-R, R], "k", lw=2); ax.plot([0, 26], [R, R], "k", lw=2); ax.plot([0, 26], [-R, -R], "k", lw=2)
    a, th = math.radians(p["cone_half"]), math.radians(p["hole_ang"]); rn = p["d_noz"] / 2
    for da, al in ((0, 1.0), (-6, 0.35), (6, 0.35)):
        aa = a + math.radians(da)
        for sg in (1, -1):
            zw = (R - rn) / math.tan(aa)
            ax.plot([0, zw], [sg * rn, sg * R], color=ETH, lw=1.6 if da == 0 else 0.9, alpha=al)
    for sg in (1, -1):
        ax.fill([0, s["z_focus"] + 3, s["z_focus"] + 3, 0],
                [sg * (p["r_hole"] - 0.5), sg * -1.4 * 0 - sg * 0.0 + sg * (-0.9), sg * 1.3 - sg * 0.0, sg * (p["r_hole"] + 0.5)], color=N2O, alpha=0.18, lw=0)
        ax.plot([0, s["z_focus"]], [sg * p["r_hole"], 0], color=N2O, lw=1.6, ls="--")
        ax.plot(s["z_meet"], sg * s["r_meet"], "o", color="k", ms=5, zorder=6)
        ax.plot(s["z_wall"], sg * R, "s", color=ETH, ms=6, zorder=6)
    ax.plot(s["z_focus"], 0, "D", color=N2O, ms=7, zorder=6)
    zp = p["plug_z"]
    for sg in (1, -1):
        ax.add_patch(Rectangle((zp - p["plug_bore"] / 2, sg * R if sg > 0 else -R - 3), p["plug_bore"], 3, fc="white", ec="k", lw=1.0, zorder=5))
        ax.plot([zp, zp], [sg * (R + 0.2), sg * (R + 1.0)], color="gold", lw=4, zorder=6)
    # recirculation
    for sg in (1, -1):
        ax.add_patch(Arc((3.6, sg * 7.4), 4.4, 3.6, theta1=20, theta2=330, lw=1.0, color="#b35c00"))
        ax.add_patch(FancyArrowPatch((5.35, sg * 6.6), (5.6, sg * 7.3), arrowstyle="-|>", mutation_scale=9, color="#b35c00", lw=0.9))
    ax.axhline(0, color="k", lw=0.5, ls=(0, (12, 3, 2, 3)))
    hdim(ax, 0, s["z_meet"], -12.6, f"{s['z_meet']:.1f}", ext=-s["r_meet"])
    hdim(ax, 0, zp, 13.8, f"{zp:.0f}", ext=R)
    hdim(ax, 0, s["z_focus"], -14.6, f"N2O focus {s['z_focus']:.1f}", ext=0)
    hdim(ax, 0, s["z_wall"], 15.9, f"sheet at the wall {s['z_wall']:.1f}", ext=R)
    note(ax, (s["z_meet"], s["r_meet"]), (12.5, 6.3), "1  N2O stream crosses the ethanol sheet.\n   It carries about 3.7 times the sheet's momentum,\n   so it tears the sheet and carries ethanol inward.", fs=8)
    note(ax, (s["z_focus"], 0), (13.5, 1.6), "2  The four streams meet on the axis\n   and mix into one core flow.", fs=8)
    note(ax, (s["z_wall"], -R), (13.5, -6.2), "3  Ethanol between the streams reaches\n   the wall and cools it as a film.", fs=8, color=ETH)
    note(ax, (3.6, -7.4), (13.5, -3.0), "4  The corner eddy brings N2O vapour and ethanol\n   mist to the plugs, upstream of the wet wall.", fs=8, color="#b35c00")
    ax.text(zp + 4.2, R + 1.5, "plug", fontsize=8, ha="center"); ax.text(-0.5, 0, "injector face", rotation=90, fontsize=8, ha="right", va="center")
    ax.text(0.3, -R - 8.6, "The plugs (0°/180°) and the N2O streams (45° off) lie in different planes; both are turned into the drawing plane.\nThin blue lines: ethanol cone if the spray angle is 12° narrower or wider than predicted. The streams still cross the sheet.\n"
            "Green band: spread of the N2O streams (two-phase, about 84 % vapour by volume). Dimensions in mm from the face.", fontsize=8)
    finish(ax, "IGN-V6 spray layout near the injector face", (-2, 30), (-R - 9.5, R + 7.5))
    save(fig, "06_spray_layout")


# --------------------------------------------------------------------------- 7 pressure ladder
def pressure_ladder(vals=None):
    v = vals or dict(feed=95.0, ring_ox=24.3, ring_fu=27.0, pc=19.9, mo=26.8, me=10.4, x=0.19)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    xs = [0, 1, 2, 3, 4]
    labels = ["feed line\n(valve open)", "after the\nmetering orifice", "injector ring", "chamber", "E2 port exit"]
    ox = [v["feed"], v["ring_ox"], v["ring_ox"], v["pc"], 1.0]
    fu = [v["feed"], v["ring_fu"], v["ring_fu"], v["pc"], 1.0]
    ax.step(xs, ox, where="post", color=N2O, lw=2.4, label=f"N2O, {v['mo']:.1f} g/s")
    ax.step(xs, fu, where="post", color=ETH, lw=2.4, ls="--", label=f"ethanol, {v['me']:.1f} g/s")
    ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.4]); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 4.9); ax.set_ylim(0, 105); ax.set_ylabel("pressure [bar]")
    ax.annotate(f"metering orifice takes about {v['feed'] - v['ring_ox']:.0f} bar:\nit sets the flow", (1, 60), (1.25, 72), fontsize=8.5,
                arrowprops=dict(arrowstyle="-|>", lw=0.7))
    ax.annotate(f"injector takes about 4 to 7 bar:\nit only atomises\n(N2O is {v['x'] * 100:.0f} % vapour by mass here)", (3, 22.5), (2.2, 45), fontsize=8.5,
                arrowprops=dict(arrowstyle="-|>", lw=0.7))
    ax.annotate("throat Ø5.4", (4, 10), (4.1, 30), fontsize=8.5, arrowprops=dict(arrowstyle="-|>", lw=0.7))
    ax.text(0.08, v["feed"] + 2, f"{v['feed']:.0f} bar", fontsize=8.5); ax.text(1.08, v["ring_fu"] + 2, f"{v['ring_ox']:.1f} / {v['ring_fu']:.1f} bar", fontsize=8.5)
    ax.text(3.08, v["pc"] + 2, f"{v['pc']:.1f} bar", fontsize=8.5)
    ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("IGN-V6 pressure along both propellant paths (95 bar, 15 °C feed)", fontsize=10, loc="left", fontweight="bold")
    save(fig, "07_pressure_ladder")


def main():
    general_arrangement(); head_detail(); face_view(); swirl_element(); throat_disc(); spray_layout(); pressure_ladder()
    print("written to", OUT.resolve())


if __name__ == "__main__":
    main()
