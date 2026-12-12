"""IGN-V6 ethanol pressure-swirl element.

Ideal swirl theory (Abramovich's maximum-flow principle) with Bazarov's
correction for wall friction.

Run it:

    python swirl_element.py                 # IGN-V6 element at nominal flow
    python swirl_element.py --nozzle 1.3    # try another nozzle diameter [mm]
    python swirl_element.py --plot          # also save swirl_element.png

It prints the calculation step by step, then two tables: the effect of the
printed nozzle diameter and the effect of the ethanol flow.

The idea in one paragraph: the tangential inlets give the ethanol angular
momentum. On the way in to the small nozzle it spins faster, and an air core
forms on the axis. The size of that air core decides how much of the nozzle
carries liquid. That fixes the flow coefficient, the pressure drop, the film
thickness and the spray cone angle. Everything follows from one geometry
number, A.

Symbols (all SI inside the code, mm and bar in the printout):

    R_n    nozzle radius
    R_in   inlet arm: distance from the axis to the inlet centreline
    r_in   inlet radius
    n      number of tangential inlets
    A      geometric characteristic, R_in R_n / (n r_in^2)
    A_eq   A reduced by wall friction (Bazarov)
    phi    share of the nozzle area filled with liquid (the rest is air core)
    mu     flow coefficient of the nozzle, based on the full nozzle area

Not modelled: the teardrop shape of the printed inlets adds about 7 % inlet
area, which lowers the pressure drop by about 7 %.
"""
import argparse

import numpy as np
from scipy.optimize import brentq

RHO = 789.0      # ethanol density [kg/m3]
MU_V = 1.1e-3    # ethanol viscosity [Pa s]

# IGN-V6 element (see the design report): [m]
NOZZLE_D = 1.2e-3      # nozzle diameter
INLET_ARM = 3.3e-3     # inlet arm radius
INLET_D = 1.2e-3       # inlet diameter
N_INLETS = 2
FLOW = 10.4e-3         # nominal ethanol flow [kg/s]


def swirl(m, Rn, Rin, rin, n=2):
    """Swirl element at ethanol flow m [kg/s].

    Rn nozzle radius, Rin inlet arm radius, rin inlet radius [m], n inlets.
    Returns a dict with the results; the keys carry the units.
    """
    # Step 1: inlet flow. Velocity and Reynolds number in one inlet, then the
    # Blasius friction factor for a smooth turbulent pipe.
    v_in = m / (RHO * n * np.pi * rin**2)
    Re = RHO * v_in * 2 * rin / MU_V
    lam = 0.3164 / Re**0.25

    # Step 2: geometric characteristic. Large A = strong swirl: big air core,
    # wide cone, low flow coefficient.
    A = Rin * Rn / (n * rin**2)

    # Step 3: friction (Bazarov). Wall friction removes angular momentum, so
    # the element behaves like one with a smaller A.
    Aeq = Rin * Rn / (n * rin**2 + lam / 2 * Rin * (Rin - Rn))

    # Step 4: filled fraction phi. The maximum-flow principle gives one
    # relation between A_eq and phi; solve it numerically.
    phi = brentq(lambda p: (1 - p) * np.sqrt(2) / (p * np.sqrt(p)) - Aeq, 1e-3, 0.999)

    # Step 5: flow coefficient and pressure drop.
    mu = phi * np.sqrt(phi / (2 - phi))
    dp = (m / (mu * np.pi * Rn**2))**2 / (2 * RHO)

    # Step 6: air core radius and liquid film thickness at the nozzle exit.
    s = np.sqrt(1 - phi)
    rc = Rn * s

    # Step 7: spray cone half angle.
    tan_a = 2 * mu * Aeq / np.sqrt((1 + s)**2 - 4 * mu**2 * Aeq**2)

    # Step 8: velocities. Axial velocity in the film, and the ideal total
    # velocity from the pressure drop (the difference is swirl).
    u_axial = m / (RHO * np.pi * (Rn**2 - rc**2))
    u_total = np.sqrt(2 * dp / RHO)

    return {
        'inlet v [m/s]': v_in, 'Re': Re, 'lambda': lam, 'A': A, 'A_eq': Aeq, 'phi': phi, 'mu': mu,
        'dp [bar]': dp / 1e5, 'cone [deg]': 2 * np.degrees(np.arctan(tan_a)),
        'film [mm]': (Rn - rc) * 1e3, 'air core r [mm]': rc * 1e3,
        'sheet axial [m/s]': u_axial, 'ideal total [m/s]': u_total,
    }


def report(m=FLOW, d_noz=NOZZLE_D, arm=INLET_ARM, d_in=INLET_D, n=N_INLETS):
    """Print the calculation step by step with the numbers."""
    r = swirl(m, d_noz / 2, arm, d_in / 2, n)
    Rn, rin = d_noz / 2 * 1e3, d_in / 2 * 1e3   # mm, for the printout
    arm_mm = arm * 1e3
    line = '-' * 72
    print(line)
    print('IGN-V6 ethanol swirl element')
    print(line)
    print(f'  nozzle Ø{d_noz * 1e3:.2f} mm   inlets {n} x Ø{d_in * 1e3:.2f} mm on arm radius {arm_mm:.2f} mm')
    print(f'  ethanol {m * 1e3:.2f} g/s, {RHO:.0f} kg/m3, {MU_V * 1e3:.1f} mPa s')
    print()
    print(f'  1  Inlet flow           v = {r["inlet v [m/s]"]:.1f} m/s, Re = {r["Re"]:.0f}, friction factor = {r["lambda"]:.3f}')
    print(f'  2  Geometry number      A = {arm_mm:.1f} x {Rn:.1f} / ({n} x {rin:.1f}^2) = {r["A"]:.2f}')
    print(f'  3  With friction        A_eq = {r["A_eq"]:.2f}   (friction lowers A by {100 * (1 - r["A_eq"] / r["A"]):.0f} %)')
    print(f'  4  Filled fraction      phi = {r["phi"]:.2f}   (air core takes {100 * (1 - r["phi"]):.0f} % of the nozzle area)')
    print(f'  5  Flow coefficient     mu = {r["mu"]:.2f}')
    print(f'     Pressure drop        dp = {r["dp [bar]"]:.1f} bar   (about {r["dp [bar]"] * 0.93:.1f} bar with teardrop inlets)')
    print(f'  6  Air core / film      r_core = {r["air core r [mm]"]:.2f} mm, film = {r["film [mm]"]:.2f} mm')
    print(f'  7  Spray cone           {r["cone [deg]"]:.0f} deg full angle ({r["cone [deg]"] / 2:.0f} deg half angle)')
    print(f'  8  Sheet velocity       {r["sheet axial [m/s]"]:.0f} m/s axial, {r["ideal total [m/s]"]:.0f} m/s total')
    print()
    checks = [
        ('pressure drop 3-8 bar', 3 <= r['dp [bar]'] <= 8),
        ('spray cone 80-100 deg', 80 <= r['cone [deg]'] <= 100),
        ('inlet Re above 3000 (turbulent, friction model valid)', r['Re'] > 3000),
        ('inlets and nozzle at least 0.8 mm (print limit)', min(d_in, d_noz) >= 0.8e-3),
    ]
    for text, ok in checks:
        print(f'  [{"ok" if ok else "!!"}] {text}')
    print()
    return r


def table(title, first_col, rows):
    """Print rows of (label, result dict) as an aligned table."""
    cols = [('dp [bar]', 'dp [bar]', '.1f'), ('cone [deg]', 'cone [deg]', '.0f'), ('mu', 'mu', '.2f'),
            ('film [mm]', 'film [mm]', '.2f'), ('sheet [m/s]', 'ideal total [m/s]', '.0f')]
    print(title)
    print(f'  {first_col:<16}' + ''.join(f'{h:>13}' for h, _, _ in cols))
    for label, r in rows:
        print(f'  {label:<16}' + ''.join(f'{r[k]:>13{f}}' for _, k, f in cols))
    print()


def nozzle_sweep(m=FLOW, d_noz=NOZZLE_D, arm=INLET_ARM, d_in=INLET_D, n=N_INLETS,
                 offsets=(-0.10, -0.05, 0.0, 0.05, 0.10, 0.30)):
    """Printed nozzle diameter error: the flow is fixed by the metering orifice, so dp and cone move."""
    return [(f'Ø{(d_noz + o * 1e-3) * 1e3:.2f}' + (' (nominal)' if o == 0 else ''),
             swirl(m, (d_noz + o * 1e-3) / 2, arm, d_in / 2, n)) for o in offsets]


def flow_sweep(m=FLOW, d_noz=NOZZLE_D, arm=INLET_ARM, d_in=INLET_D, n=N_INLETS, factors=(0.5, 0.75, 1.0, 1.1, 1.25)):
    """Ethanol flow: dp rises with flow squared, the cone barely moves."""
    return [(f'{m * f * 1e3:.1f} g/s' + (' (nom.)' if f == 1 else ''), swirl(m * f, d_noz / 2, arm, d_in / 2, n))
            for f in factors]


def plot(path='swirl_element.png', m=FLOW, d_noz=NOZZLE_D, arm=INLET_ARM, d_in=INLET_D, n=N_INLETS):
    """Pressure drop and cone angle against the printed nozzle diameter."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.linspace(0.9e-3, 1.6e-3, 40)
    res = [swirl(m, x / 2, arm, d_in / 2, n) for x in d]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(d * 1e3, [r['dp [bar]'] for r in res], color='#2f7fd1', lw=2)
    ax.axhspan(3, 8, color='#2f7fd1', alpha=0.08)
    ax.axvline(d_noz * 1e3, color='k', lw=0.8, ls='--')
    ax.set_xlabel('printed nozzle diameter [mm]'); ax.set_ylabel('pressure drop [bar]', color='#2f7fd1')
    ax2 = ax.twinx()
    ax2.plot(d * 1e3, [r['cone [deg]'] for r in res], color='#b35c00', lw=2)
    ax2.set_ylabel('spray cone [deg]', color='#b35c00')
    ax.set_title(f'Swirl element at {m * 1e3:.1f} g/s ethanol (band: usable 3-8 bar)', fontsize=10, loc='left')
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=160)
    print(f'saved {path}')


def main():
    ap = argparse.ArgumentParser(description='IGN-V6 ethanol swirl element sizing')
    ap.add_argument('--flow', type=float, default=FLOW * 1e3, help='ethanol flow [g/s]')
    ap.add_argument('--nozzle', type=float, default=NOZZLE_D * 1e3, help='nozzle diameter [mm]')
    ap.add_argument('--arm', type=float, default=INLET_ARM * 1e3, help='inlet arm radius [mm]')
    ap.add_argument('--inlet', type=float, default=INLET_D * 1e3, help='inlet diameter [mm]')
    ap.add_argument('--n', type=int, default=N_INLETS, help='number of inlets')
    ap.add_argument('--plot', action='store_true', help='save swirl_element.png')
    a = ap.parse_args()
    g = dict(m=a.flow * 1e-3, d_noz=a.nozzle * 1e-3, arm=a.arm * 1e-3, d_in=a.inlet * 1e-3, n=a.n)
    report(**g)
    table('Printed nozzle diameter (flow fixed by the metering orifice):', 'nozzle', nozzle_sweep(**g))
    table('Ethanol flow:', 'flow', flow_sweep(**g))
    if a.plot:
        plot(**g)


if __name__ == '__main__':
    main()
