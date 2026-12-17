# h2cea – thrust chamber reference analyses (Handbook H2-PRP-HBK-001 Rev B)

Thermochemistry, first-order sizing and the regenerative cooling analysis of the
E2 chamber. The engine design point, propellant states and feed pressures come from
the shared baseline (`../baseline/h2_baseline.yaml`) through `h2cea/config.py`; the
E2-REG-1 hardware and the regen settings are set in `config.py` itself.

    pip install rocketcea CoolProp numpy scipy pyyaml matplotlib pandas
    python run_engine_table.py     # a few seconds, engine throttle table -> ../baseline/h2_baseline_engine_table.yaml
    python run_regen.py            # ~15 min, cooling analyses -> out/regen/
    python run_regen.py --viewer   # + 2D sections along the channel and the 3D viewer (~8 min)
    python run_boiling.py          # N2O boiling regime, all coolant-side models -> out/boiling/
    python -m pytest tests         # regression and handbook 10.8 verification checks
    python test_explorer.py        # E2 Test Explorer: hot-fire points against the models (local web page)

Run the commands from this folder (`h2cea/`), so that `import h2cea` finds the package.
For a what-if study, run with a private copy of the baseline instead of editing the shared
file: `E2_BASELINE=../baseline/my_study.yaml python run_regen.py` (see `baseline/README.md`).

The thermochemistry and sizing script of the handbook (`run_all.py`, figures 01–11) and
`notion_figs.py` are not in this repository. The library functions they used are still
here: `cea_si.point()`, `operating_line.size_throat()` / `thrust_to_mox()`, `bartz.py`,
`gasdyn.py`, `contour.py`.

## E2 Test Explorer (test_explorer.py)

For the minutes after a hot fire: once the test is analysed in hopper-test-lab, type its
steady-state means and compare the test with CEA, the engine model and earlier tests.

    python test_explorer.py                 # from h2cea/; opens http://localhost:8600

No further packages are needed. `--port`, `--no-browser` and `--host 0.0.0.0` (to reach
it from other machines) are optional. A local server (`h2cea/explorer.py`, standard
library) keeps the model loaded and one static page (`h2cea/templates/test_explorer.html`)
talks to it: a changed input is analysed in about 50 ms, and the slow parts (jacket
march with the Bartz fit about 1.5 s, throttle line about 1 s) run in worker processes
and are filled in when they arrive. Follows the light or dark setting of the system.

- **Test.** The inputs are the steady-state means, pulled from hopper-test-lab (below)
  or typed; an empty field names the result of
  the hopper-test-lab template *E2 engine hot fire* to copy (`pc_mean`, `mdot_ox_mean`,
  …). That template reports gauge pressures: tick *Pressures are gauge*. A decimal comma
  is accepted. Results: η c\*, η Cf,vac, Isp, pc and thrust against the model at the
  measured flows, O/F and Tc, nozzle exit pressure with the Summerfield and Schmucker
  separation checks, injector dp, stiffness and CdA, and with water data the
  calorimetric jacket heat against `regen.march` and the Bartz factor that matches it
  (with the hot-wall maximum at that factor). Each card compares with the previous test
  on the same hardware; findings are listed with OK / Check / Off, the ones to look at
  first; a text summary is ready to copy into the test channel. **Save** (Ctrl+S) writes
  `hotfire_tests/<test id>.yaml`; the form is kept in the browser until then.
- **Campaign.** All saved tests, recomputed with the current model and efficiencies:
  sortable table, trend with ±2σ band, scatter of any two results, side-by-side
  comparison of ticked tests, CSV export.
- **Model.** Throttle line of the hardware (thrust and pc against oxidiser flow), and
  the CEA map export.

"Demo campaign" adds six synthetic points from the model to try the tool; they are
labelled demo and are not saved.

The analysis is in `h2cea/hotfire.py` (no UI code; tests in `tests/test_hotfire.py`,
the server in `tests/test_explorer.py`).
Conventions: η c\* = pc·At/ṁ / c\*_CEA(pc, O/F); η Cf,vac = (F + pa·Ae)/(pc·At) /
Cf_vac,CEA (the split of the baseline). The CEA card is liquid N2O at the measured
temperature and the supply pressure: the feed throttles isenthalpically, so a card at
the injector pressure (often below saturation) would be wrong. A measured throat
diameter changes At and ε. The jacket model is the E2-REG-1 as built with water.

**hopper-test-lab.** hopper-test-lab stays generic (traces, phases, formulas, campaigns);
everything that needs the E2 model is here. The explorer pulls an analysed test over the
hopper-test-lab API and only reads there. Set the connection up once per machine:

    cp hopper_test_lab.example.yaml hopper_test_lab.yaml     # url and the shared team password; not committed

(or the environment variables `HTL_URL` and `HTL_PASSWORD`). The Test page then lists the
engine tests of all campaigns under *Pull from Hopper Test Lab*; choosing one fills the
form and shows the results. The line under the list says how many values came over and
what the test does not hold; hover it for each value and its source. The mapping is in
`h2cea/htl.py` (tests in `tests/test_htl.py`) and follows the template *E2 engine hot
fire*: `pc_mean`, `mdot_ox_mean`, `mdot_fu_mean`, `thrust_mean`, the injector inlets from
`pc_mean + dp_ox_inj_mean` / `dp_fu_inj_mean`, the steady-state duration, the condition
*N2O temperature*, and from the derived channels the constants `pa` (above zero: the
pressures are gauge) and `d_throat`. Water calorimetry is not in that template; a test
whose template has `mdot_w_mean` [kg/s], `T_w_in_mean`, `T_w_out_mean` [°C] and
optionally `p_w_in_mean`, `p_w_out_mean` [bar] gets it pulled too. Renaming those
formulas in a hopper-test-lab template breaks the pull for the renamed value only; it is
then reported as not in the test. Typing the values by hand works as before.
`hotfire.py` keeps the outcome values (`pass` / `anomaly` / `fail` / `void`) of
hopper-test-lab. The CEA map (`hotfire.cea_map`, ideal values on a pc × O/F grid) remains
for a derived channel there that wants the same η c\* by bilinear interpolation.

### Hosted (Fly.io)

The explorer also runs as a container on Fly.io, so the team opens it in the browser
without installing anything. It is a long-running server with worker processes, RocketCEA
(compiled Fortran that writes its case files to disk) and saved files, so it does not fit
serverless hosts such as Vercel. Files: `Dockerfile`, `fly.toml`,
`requirements-explorer.txt` (here) and `.github/workflows/deploy-test-explorer.yml`.

- **Password.** With the environment variable `APP_PASSWORD` set, every page and API call
  asks for it (HTTP Basic: the browser prompts once, any user name). Unset, the explorer is
  open, as for local use. `/healthz` is always open for the host's health check.
- **Saved tests** go to `H2CEA_TEST_DIR` (on Fly: the volume `e2_tests` at `/data`),
  not to `hotfire_tests/` in the image; they survive deploys.
- **hopper-test-lab pull:** set `HTL_URL` and `HTL_PASSWORD` as secrets.
- The machine sleeps when unused and wakes on the first request (a few seconds, then
  the model warms up in the background).

First deployment, from the repository root (needs [flyctl](https://fly.io/docs/flyctl/install/) and a Fly account):

    fly apps create e2-test-explorer
    fly volumes create e2_tests --app e2-test-explorer --region fra --size 1
    fly secrets set --app e2-test-explorer APP_PASSWORD='…' HTL_URL='https://…' HTL_PASSWORD='…'
    fly deploy --config h2cea/fly.toml --dockerfile h2cea/Dockerfile

Then https://e2-test-explorer.fly.dev. Later deployments run from GitHub on every push to
`main` that touches h2cea or the baseline, once the repository secret `FLY_API_TOKEN` is
set (`fly tokens create deploy -a e2-test-explorer`). Local container check:

    docker build -f h2cea/Dockerfile -t e2-test-explorer .
    docker run -p 8600:8600 -e APP_PASSWORD=pw -v e2tests:/data e2-test-explorer

## thrust_chamber_design.ipynb (design notebook)

Takes a thrust chamber from the requirement to a checked first design in one pass, with
every physical calculation done by the library: propellant cards and mixture ratio
sweep, design point and throat (`operating_line`), throttle line, area ratio trade with
the separation criteria (`gasdyn`), contour with the cylinder length solved for the
target L* (`contour`), Bartz heat load, jacket geometry and the N2O march with the jacket
heat returned to the chamber (`regen`, regime and liquid-only models at 100 % and the
throttle floor), an optional water-cooled case, wall stresses (`structure`) and a summary.

    pip install jupyterlab
    jupyter lab thrust_chamber_design.ipynb     # edit the Spec cell, run all (~3 min)

All inputs are in one `Spec` dataclass. Its defaults are the baseline (through
`config.py`), so an unedited run is the E2 flight engine; override fields in the
`Spec(...)` call for another design without touching the baseline. The mixture ratio is
set either by a fixed fuel flow (E2 architecture) or directly. The Rao angles are chart
inputs and must be re-read when the area ratio changes. Results (`design_summary.yaml`
with the inputs, a hash of the spec and the git commit, `contour_xr.csv` in mm for CAD,
the throttle line, every march station per case) go to
`results/thrust_chamber_design/<name>/`, which is not committed. The notebook is
committed without outputs; the model limits listed below for `run_regen.py` apply.

## run_engine_table.py

Computes the delivered throttle line of the flight engine from the baseline
(`operating_line.size_throat()` and `state()`, liquid N2O card at the nominal tank
state) and writes `baseline/h2_baseline_engine_table.yaml`. The mission, injector and tank tools read
that table. Re-run it after changing the engine, propellant or tank pressure inputs of
the baseline, and commit both files together.

## Library

```python
from h2cea.cea_si import point
from h2cea.operating_line import size_throat, state, thrust_to_mox

p = point(pc=25.0, mr=4.0, eps=4.0)   # bar, O/F, area ratio -> chamber, throat, exit state in SI
mr, At = size_throat()                 # rated point from config.py
s = state(thrust_to_mox(1125.0, At), At)   # 50 % thrust on the fixed-fuel-flow throttle line
```

`propellants.py` builds RocketCEA cards from real-fluid states: the N₂O card uses the
compressed-liquid enthalpy, not RocketCEA's built-in ideal-gas `N2O` card (about 1.5 % in c*).

## run_regen.py (cooling; replaces resa-v3 for E2)
Geometry is the E2-REG-1 as built (`contour.e2_reg1_asbuilt()`, eps 2.99, 43.6 mm bell)
with the jacket in `jacket.e2_reg1()` (50 channels, 0.5 / 0.6 / 0.75 mm, closeout 1.0 mm TBC).
Operating points come from `operating_line.state()` with the as-built throat; the N2O
cases take their oxidiser flow at 100 / 81 / 74 / 50 % thrust from the baseline engine
table (`config.N2O_THROTTLE`).

**N2O design case.** The coolant side uses `config.N2O_TP_MODEL` (`"regime"`: Kim–Mudawar
flow boiling before dryout, Miropolskii film boiling after, see `twophase.py`). The jacket
heat is returned to the chamber: the N2O card carries Q / mox of extra enthalpy and the
operating point (pc, Tc, c*) and the march are iterated until Q converges
(`regen.n2o_design_case`). The liquid-only model is run at the same operating points for
comparison (`n2o_*_liquid_only_profile.csv`, `n2o_liquid_only` in the results); it is
optimistic for boiling N2O.

The run takes about 15 minutes (the N2O cases dominate), plus about 8 minutes with `--viewer`.

| Output | Content |
|---|---|
| `water_*_profile.csv`, `n2o_*_profile.csv` | every march station: gas side, wall, coolant, regime, CHF ratio (N2O: design case) |
| `n2o_*_liquid_only_profile.csv` | N2O with the liquid-only coolant model, same operating points |
| `water_sections.csv` | 2D sections at throat and cylinder, normal and blocked |
| `water_flow_sweep.csv`, `water_sensitivities.csv` | flow 0.4–1.6 kg/s; Bartz ±20 %, roughness, wall thickness |
| `structure_pressure_cases.csv` | hot wall, rib and closeout stresses for the pressure cases |
| `results_regen.json` | all key numbers, handbook checks and the verification result |
| `R01`–`R06 *.png` | axial profiles (water, N2O), cross-sections, blocked channel, flow sweep, N2O p–h path |
| `channel_viewer.html` | interactive 3D sector of 15 channels with a movable cut (`--viewer`) |

**Result for E2-REG-1 as built with N2O (design case): the jacket does not meet the
limits at any throttle point.** The gas-side wall reaches about 1360 K at 100 % and
1170 K at 50 % against the 1050 K IN718 limit, the coolant-side wall exceeds 573 K, and
the Hall–Mudawar CHF ratio exceeds 0.5. The N2O boils to film boiling over most of the
jacket and leaves as vapour. The liquid-only model gives about 1010 K at 100 % and does
not see this. The water-cooled test configuration passes (about 1010 K at 100 %).

Modules
- `coolant.py` – water (CoolProp) and N2O (CoolProp EOS; transport by CO2 corresponding states)
- `jacket.py` – channel geometry; `materials.py` – IN718 k, E, alpha, yield vs temperature
- `regen.py` – 1D march: Bartz with CEA transport and sigma at the wall temperature,
  wall conductivity at the mean wall temperature, Gnielinski with rib fin efficiency,
  Haaland friction plus acceleration, Hall–Mudawar CHF (x <= 0.05), ONB flag;
  `march_to_outlet_pressure()` finds the jacket inlet pressure for a given injector inlet pressure.
  Both iterations print a `RuntimeWarning` if they stop without converging.
- `twophase.py` – coolant-side two-phase models (`MODELS`), used with `march(..., tp_model=...)`
- `section2d.py` – 2D finite-volume conduction of the channel cross-section, optional blocked channel
- `structure.py` – pressure and thermal stresses; `regen_plots.py`, `viewer.py` – figures and the 3D page

Model limits (state them in any design document that uses the numbers)
- Boiling N2O: the regime model combines correlations that are not validated for N2O
  in mini-channels at these conditions; treat the result as "film boiling is likely",
  not as an accurate wall temperature. `tp_model="liquid_only"` (the `march` default,
  used for water) gives no boiling credit but also ignores the loss of heat transfer
  in film boiling, so it underpredicts the N2O wall temperature. Dryout CHF in
  saturated flow boiling is not evaluated; Hall–Mudawar is used only up to x = 0.05,
  as a fluid-to-fluid estimate for N2O.
- Jacket heat returned to the chamber assumes all of it reaches the injector (no loss
  in the manifold or lines).
- N2O viscosity and conductivity from CO2 corresponding states: about 10–15 % away from
  the critical point, worse near it.
- Supercritical states use Gnielinski with bulk properties (no heat transfer deterioration model).
- Manifold, volute and inlet-tube losses are not included in the pressure drop.
- Gas-side coefficient: Bartz with CEA frozen transport and the delivered throat mass
  flux pc / (eta_c* c*). This is about 4 % above the handbook 9500 W/m²K at the
  full-thrust throat, which used the ideal c*. The adiabatic wall temperature uses the
  ideal (CEA) chamber temperature, which is conservative. Calibrate `BARTZ_FACTOR` with
  hot-fire calorimetry.

For design documents: archive `results_regen.json`, the config values and the git commit.
The committed files in `out/` are a snapshot and can be older than the code; re-run
before quoting numbers.

## run_boiling.py (N2O boiling regime)
Marches the N2O design case once per coolant-side model in `twophase.MODELS`
(liquid-only, nucleate, Jackson-type near-critical, Miropolskii and Groeneveld film
boiling, regime switching) and tabulates the regime indicators along the jacket
(reduced pressure, mass flux, boiling/Weber/confinement numbers, homogeneous Mach
number, limiting liquid superheat, Cooper nucleate limit, Hall–Mudawar CHF,
Kim–Mudawar dryout quality). Output in `out/boiling`: `summary.csv/json`,
`regime_*.csv`, one profile CSV per point and model, figures B01–B03.
`python run_boiling.py regime jackson groeneveld` runs a subset of models; the
liquid-only march is always added because the regime table is built from it.

`regen.march(..., tp_model="regime")` is the recommended N2O design case; the
liquid-only default is kept for water and for comparison.
