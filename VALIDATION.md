# Orbital validation and engineering review

## Scope and reproduction

This release checks the local December working tree on Windows with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, PyMSIS 0.13.0, pytest 9.2.0, Streamlit 1.68.0, Plotly 7.2.0, DuckDB 1.5.6, PyArrow 26.0.1, Matplotlib 3.11.2 and scikit-learn 1.10.0. The runtime and test dependencies passed pip check.

From the simulator directory in a fresh Python 3.12 environment, run

~~~sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m experiments.release_validation
~~~

**294 passed in 299.35 seconds** on Windows. All collected cases passed. The [test log](docs/pytest.txt) records test names and durations. Six new cases cover nearly equatorial prograde and retrograde geometry, polar normalization, reference comparisons, dashboard controls and signed deltas.

## Propagation checks

DOP853 used scalar absolute tolerance 10⁻¹³ and relative tolerance 10⁻¹¹ except for the loose convergence run. Output spacing is an upper bound on a uniform endpoint-inclusive grid. Peak means the largest observed sample, so a larger excursion between samples is possible.

| Measured quantity | Result |
|---|---:|
| Peak position error (m), rtol 1e-08 | 0.6399773 |
| Peak position error (m), rtol 1e-11 | 0.001046625 |
| Peak velocity-vector error (m/s) | 1.014865e-06 |
| Peak relative h vector drift | 1.493053e-11 |
| Peak relative energy drift | 2.977185e-11 |
| J2 peak relative drift in specific_energy_km2_s2 | 2.767409e-11 |
| J2 peak relative drift in specific_angular_momentum_z_km2_s | 1.399636e-11 |
| J2 fitted node rate (deg/day) | -4.460536 |
| J2 first-order rate (deg/day) | -4.462618 |
| J2 rate disagreement (%) | 0.0466543 |
| Drag energy change (km²/s²) | -0.0001980296 |
| Relative drag work residual | 3.488732e-08 |

**Kepler and elements.** Start with a = 7,000 km, e = 0.02, i = 51.6°, Ω = 25°, ω = 40° and ν = 15°. The numerical run starts from the production conversion. The independent test reference solves Kepler’s equation and rotates the perifocal position and velocity independently at every output time for five periods with spacing ≤30 s. Errors are Euclidean norms. Relative energy and angular momentum drift use the maximum absolute scalar or vector change divided by the initial magnitude. Tightening relative tolerance reduced peak position error by about 611 times in this case. The reference shares the same Earth parameter and idealized equations.

**Oblateness.** Use the same initial state over 30 initial periods with spacing ≤90 s. Fit an ordinary least squares line to unwrapped osculating node longitude versus time. Divide the absolute slope discrepancy by the magnitude of the first-order secular rate. Short-period oscillations, finite fit duration and higher-order effects contribute to the difference. Energy includes the J₂ potential. Only axial angular momentum is expected to remain constant under this axisymmetric perturbation.

**Drag.** Use circular 400 km altitude at 51.6°, with the other angles zero, mass 100 kg, area 2 m² and drag coefficient 2.2. Propagate point gravity with co-rotating exponential density for 5,400 s at 5 s intervals. The reference density is 4 × 10⁻¹² kg/m³ at 400 km with a 60 km scale height. Compare trapezoidal integration of inertial velocity dotted with drag acceleration against final minus initial specific mechanical energy. The residual is the absolute mismatch divided by the magnitude of the energy change. This checks work consistency using the same drag routine. Separate force tests cover SI conversion, scaling and zero relative velocity. Neither check measures the accuracy of atmospheric density.

## Dashboard and data checks

- Launched Streamlit from the repository root and exercised the page in headless Edge. Play advanced the scene, Pause stopped playback, CSV downloaded (70,975 bytes), and the JSON export parsed with 181 trajectory samples. Mission Analytics and Mission Health loaded the stored demonstrations.
- AppTest exercised sample selection, reset, solver selection, matched J₂ and drag comparisons, explicit NRLMSISE-00 inputs and invalid perigee handling. Browser coverage was selective. It did not exhaust every parameter combination, mobile layout or cloud environment.
- Rebuilt both release DuckDB catalogs to remove stale local path fragments. Bidirectional EXCEPT ALL comparisons matched every table. Analytics returned 16 and 50 run summaries respectively. Saved predictions support the dashboard without distributing trained joblib files.
- The cleaned distribution excludes virtual environments, caches, redundant demo runs, generated interactive HTML and serialized estimators. The original research outputs remain available locally. The archived reports describe their original environments and may reference excluded artifacts.

## Portfolio assessment

The strongest evidence is the distinction between numerical convergence, conservation laws and model adequacy. Demonstrate this by changing only one force in a matched comparison, then showing the much smaller integration error in the Kepler case. Report the specific duration and solver whenever citing a number. The project demonstrates engineering verification, not orbit determination from tracking data.

The main scientific gap is observational validation. There is no independent flight ephemeris or density truth in this release. The Earth model uses a spherical reference, fixed spin axis and simplified rotation. Third-body gravity, radiation pressure, winds and higher harmonics are absent from the dashboard. The atmosphere and constant spacecraft properties limit decay forecasts. Anomaly labels are synthetic. The archived Orekit and machine-learning studies were not rerun for this report. Hosted CI and Community Cloud require separate verification after publication.
