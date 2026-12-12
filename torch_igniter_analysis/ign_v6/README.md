# IGN-V6 sizing

Sizing of the IGN-V6 swirl torch igniter for E2 (N₂O / ethanol, metering orifices at the torch inlets, ethanol pressure-swirl element, CuCrZr throat disc). Design documentation: IGN-V6 Torch Igniter Design Report and IGN-V6 Injector Sizing (Claude Docs).

| File | Role |
|------|------|
| `ign_v6_sizing.ipynb` | The whole sizing in one notebook: E2 ignition power, coupled operating point, feed envelope, trim sets, sensitivities, geometry checks, and a chamber side cut and injector-face spray layout (swirl cone, N₂O streams, meeting point, plugs, wall hit) with optional sliders. |
| `swirl_element.py` | Ethanol swirl element (Abramovich / Bazarov): dp, cone, film, nozzle tolerance. |

```bash
pip install numpy scipy pandas matplotlib cantera CoolProp jupyter ipywidgets
jupyter notebook ign_v6_sizing.ipynb   # change the Inputs cell, run all
python swirl_element.py
```

The notebook writes `../results/ign_v6_results.csv` (not in git).

## Design point (Ø7-port E2 heads, 2026-12-12)

| | |
|---|---|
| Metering orifices N₂O / ethanol | Ø0.70 / Ø0.40 (0.1 mm steps, both Cd 0.8) |
| N₂O holes | 4 × Ø1.0 |
| Swirl nozzle | Ø1.2 |
| Throat | Ø5.4 |
| Chamber | Ø20 × 60 |
| At 95 bar, 15 °C feed | 19.9 bar, 37.2 g/s, O/F 2.57 (accepted 2026-12-12) |

## Model

- N₂O metering orifice: Dyer (SPI / HEM blend), Cd 0.8 (range 0.7–0.97 is the largest uncertainty).
- N₂O holes: HEM, Cd 0.7.
- Ethanol: incompressible metering orifice (Cd 0.8, same orifice type as N₂O) in series with the swirl nozzle (dp ∝ flow² / nozzle area², 5 bar at 4 g/s for Ø0.8).
- Combustion: Cantera equilibrium with NASA species (`nasa_gas.yaml`), liquid N₂O and ethanol enthalpies, c* efficiency 0.85.
- Torch power: sensible = equilibrium products cooled frozen to 298 K; chemical = LHV of leftover H₂ / CO / CH₄.
- E2 ignition estimate: energy to bring E2 propellant (O/F 4) to 1000 K; not a validated threshold.
- Thermal check is a semi-infinite CuCrZr wall for comparing configurations only.

## Reference drawings

`python ign_v6_drawings.py drawings` writes seven dimensioned reference drawings (PNG and SVG) from the parameter block at the top of the script: general arrangement, injector head detail, injector face and flange, swirl element, throat disc, spray layout and pressure ladder. The PNGs are in `drawings/`. They are a reference for building the NX model, which stays the master geometry.
