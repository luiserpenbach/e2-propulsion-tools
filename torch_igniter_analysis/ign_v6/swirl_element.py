"""IGN-V6 ethanol pressure-swirl element: ideal swirl theory (Abramovich) with
Bazarov's inlet friction correction.

    python swirl_element.py

Prints the low-flow element (Ø0.8 nozzle) and the main element (Ø1.2 nozzle,
scaled 1.5x) and a nozzle tolerance sweep for the main element.
Teardrop inlets add about 7 % inlet area, which lowers dp by about 7 % (not modelled).
"""
import numpy as np
from scipy.optimize import brentq

RHO = 789.0      # ethanol density [kg/m3]
MU_V = 1.1e-3    # ethanol viscosity [Pa s]


def swirl(m, Rn, Rin, rin, n=2):
    """m [kg/s], nozzle radius Rn, inlet arm radius Rin, inlet radius rin [m], n inlets."""
    v_in = m / (RHO * n * np.pi * rin**2)
    Re = RHO * v_in * 2 * rin / MU_V
    lam = 0.3164 / Re**0.25                       # Blasius
    A = Rin * Rn / (n * rin**2)
    Aeq = Rin * Rn / (n * rin**2 + lam / 2 * Rin * (Rin - Rn))
    phi = brentq(lambda p: (1 - p) * np.sqrt(2) / (p * np.sqrt(p)) - Aeq, 1e-3, 0.999)
    mu = phi * np.sqrt(phi / (2 - phi))
    dp = (m / (mu * np.pi * Rn**2))**2 / (2 * RHO)
    s = np.sqrt(1 - phi)
    tan_a = 2 * mu * Aeq / np.sqrt((1 + s)**2 - 4 * mu**2 * Aeq**2)
    rc = Rn * s
    return {
        'inlet v [m/s]': v_in, 'Re': Re, 'A': A, 'A_eq': Aeq, 'mu': mu,
        'dp [bar]': dp / 1e5, 'cone [deg]': 2 * np.degrees(np.arctan(tan_a)),
        'film [mm]': (Rn - rc) * 1e3, 'air core r [mm]': rc * 1e3,
        'sheet axial [m/s]': m / (RHO * np.pi * (Rn**2 - rc**2)),
        'ideal total [m/s]': np.sqrt(2 * dp / RHO),
    }


def show(label, r):
    print(f'{label:<22}' + '  '.join(f'{k} {v:.3g}' for k, v in r.items()))


if __name__ == '__main__':
    show('low-flow, 4.8 g/s', swirl(4.8e-3, 0.4e-3, 2.2e-3, 0.4e-3))
    show('main, 8.6 g/s', swirl(8.6e-3, 0.6e-3, 3.3e-3, 0.6e-3))
    print('\nMain element, printed nozzle tolerance (inlets unchanged):')
    for d in (1.10, 1.15, 1.20, 1.25, 1.30, 1.50):
        show(f'nozzle Ø{d:.2f}', swirl(8.6e-3, d / 2 * 1e-3, 3.3e-3, 0.6e-3))
