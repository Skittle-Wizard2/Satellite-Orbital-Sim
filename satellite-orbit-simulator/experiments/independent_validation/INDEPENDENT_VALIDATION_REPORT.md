# Independent Orbit Validation and Uncertainty Report

Generated 2026-12-05T18:09:54.092506+00:00 using Python 3.14.6, NumPy 2.5.4, and SciPy 1.18.1. Every new simulator result below is read from the experiment output generated in the same run.

## Abstract

The study compared 4 two-body cases with closed-form Kepler propagation over eight periods, measured first-order J2 secular rates against a 20-day numerical trajectory, compared three SciPy methods against a separately written force-model reference, and ran a seeded 128-sample illustrative drag-uncertainty ensemble. An independent Orekit run and a matched-condition independent atmosphere data comparison were not available; those gaps are stated rather than filled with synthetic results.

## 1. Simulator architecture audited

The production state is inertial Cartesian [x,y,z,vx,vy,vz] in km and km/s, time is seconds, and gravity uses μ=398600.4418 km³/s². Two-body remains the default; J2 adds a fixed-axis zonal acceleration using J2=1.08262668e-3 and reference radius 6371 km. Optional drag is evaluated in SI internally with a co-rotating atmosphere. The empirical density path uses PyMSIS NRLMSISE-00 and WGS84 geodetic inputs. The propagator used SciPy solve_ivp; this milestone adds an optional method selection while retaining RK45 as the default.

## 2. Mathematical methods

For the two-body reference, the Cartesian initial state is converted independently to (a,e,i,Ω,ω,ν), then ν₀ is converted to E₀ and M₀=E₀−e sin E₀. The Kepler equation M=E−e sin E is solved by Newton iteration, with mean motion n=√(μ/a³); the perifocal position and velocity are rotated to the inertial frame. This closed-form reference does not call the production propagator or its element converter. The element conversion, conic equations, Newton solver, and transformations are in `experiments/independent_validation/reference.py` and `tests/reference/kepler.py`.

For J2, first-order mean secular rates are evaluated as Ω̇=−(3/2)J₂ n (R/p)² cos i; ω̇=(3/4)J₂ n (R/p)²(5 cos²i−1); and Ṁ=n+(3/4)J₂ n (R/p)²√(1−e²)(3 cos²i−1), p=a(1−e²). Rates are compared with linear fits to unwrapped osculating angles. Residuals retain short-period terms, higher-order effects, and the distinction between osculating initial elements and mean elements.

## 3. Two-body analytical validation

All cases use identical initial states for numerical and analytical propagation, common output times, and eight orbital periods. Perigees remain above the project radius by the margins recorded in JSON. The listed errors are maximum over all samples.

| Case | a (km) | e | i (deg) | Perigee altitude (km) | Max position error (km) | Max velocity error (km/s) | Max Δa (km) | Max Δe | Max Δi (deg) | Max Δenergy (km²/s²) | Max Δh (km²/s) | Max period error (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| near_circular_leo | 7000.0 | 0.001 | 28.5 | 622.00 | 3.114084e-04 | 3.358925e-07 | 8.692264e-06 | 1.131994e-10 | 6.679165e-14 | 3.535449e-08 | 3.279608e-05 | 1.085636e-05 |
| eccentric_leo | 9000.0 | 0.220 | 63.4 | 649.00 | 3.435225e-04 | 3.298538e-07 | 9.207302e-06 | 1.217181e-10 | 1.272222e-13 | 2.265454e-08 | 3.002668e-05 | 1.303935e-05 |
| high_eccentricity_earth | 22000.0 | 0.650 | 120.0 | 1329.00 | 2.124791e-03 | 1.539419e-06 | 2.717150e-05 | 2.616265e-10 | 7.633331e-14 | 1.118861e-08 | 3.705480e-05 | 6.016268e-05 |
| inclined_phase_variant | 12000.0 | 0.080 | 97.0 | 4669.00 | 4.778343e-04 | 2.500546e-07 | 1.403058e-05 | 3.499527e-10 | 3.816666e-14 | 1.941874e-08 | 3.893964e-05 | 2.294396e-05 |

The trajectory and invariant errors measure numerical integration differences from the two-body solution under the same μ. They do not measure uncertainty in Earth constants or unmodeled forces. Angular element extraction is nonsingular for the selected nonzero eccentricities and non-equatorial inclinations.

## 4. J2 secular comparison

The representative case used a=8000.0 km, e=0.12, i=50.0°, and a 20-day DOP853 propagation. Regressions used unwrapped osculating angles.

| Element rate | First-order theory (deg/day) | Measured (deg/day) | Absolute error (deg/day) | Relative error (%) | Detrended RMS (rad) |
|---|---:|---:|---:|---:|---:|
| RAAN | -2.97674484 | -2.97439786 | 2.34698211e-03 | 0.07884 | 2.921458e-04 |
| Argument of periapsis | 2.46804032 | 2.46664141 | 1.39890836e-03 | 0.05668 | 2.644344e-03 |
| Mean anomaly | 4368.42643292 | 4365.79354221 | 2.63289072e+00 | 0.06027 | 2.558866e-03 |

For the same J2 propagation, maximum relative drift was 2.491e-11 in total specific energy and 7.353e-12 in axial angular momentum. The full angular-momentum vector is not conserved under J2.

Osculating a: peak-to-peak range 1.357554e+01 km; regression slope 1.664057e-09 per second. First-order secular theory predicts no first-order drift in a, e, or i for the conservative axisymmetric J2 model; their observed variation is predominantly periodic plus numerical residual.

Osculating e: peak-to-peak range 1.237026e-03 ; regression slope -1.520414e-11 per second. First-order secular theory predicts no first-order drift in a, e, or i for the conservative axisymmetric J2 model; their observed variation is predominantly periodic plus numerical residual.

Osculating i: peak-to-peak range 5.919734e-04 rad; regression slope 1.649014e-12 per second. First-order secular theory predicts no first-order drift in a, e, or i for the conservative axisymmetric J2 model; their observed variation is predominantly periodic plus numerical residual.

The nonzero angle residuals are expected: first-order averaged theory predicts secular trends, not instantaneous osculating angles. The 20-day angle-fit window suppresses but does not remove periodic effects. Classical RAAN/argument of periapsis are avoided at singular inclinations/eccentricities in this experiment.

## 5. Independent numerical-method comparison

Orekit was evaluated as the preferred external propagator. The current Python 3.14.6 environment has neither Orekit nor a Java runtime, and no Orekit data files are configured. The available JPype wrapper route requires a Java runtime (or a separately installed bundled-JDK package) and Orekit data; no dependency or large data bundle was added in this run. Therefore no Orekit result is claimed.

The executed narrower comparison uses SciPy RK45, DOP853, and Radau with the same Cartesian initial states and a separate reference derivative: point-mass acceleration is written independently, J2 is evaluated by spherical-coordinate potential gradients, and exponential drag is independently evaluated from the stated density and relative-velocity law. The production implementation and the independent numerical reference both use SciPy, so the comparison is independent at the force-code level but not at the software-library level.

| Force case | Method/config | Days | Max position disagreement (km) | Max velocity disagreement (km/s) | Max phase disagreement (rad) | Final position disagreement (km) |
|---|---|---:|---:|---:|---:|---:|
| two_body | RK45_step300 | 2.0 | 3.881766e-02 | 4.501673e-05 | 6.829720e-06 | 3.881766e-02 |
| two_body | DOP853 | 2.0 | 1.007118e-03 | 1.171122e-06 | 9.897659e-07 | 1.007118e-03 |
| two_body | Radau | 2.0 | 2.130244e-04 | 2.470179e-07 | 3.787017e-07 | 2.130244e-04 |
| j2 | RK45_step300 | 2.0 | 4.113618e-02 | 4.775117e-05 | 1.056521e-05 | 4.113618e-02 |
| j2 | DOP853 | 2.0 | 1.064271e-03 | 1.239562e-06 | 1.783196e-06 | 1.064271e-03 |
| j2 | Radau | 2.0 | 2.378845e-04 | 2.761106e-07 | 7.660626e-07 | 2.378845e-04 |
| j2_drag | RK45_step300 | 0.5 | 2.316512e-03 | 2.688343e-06 | 1.672336e-06 | 2.316512e-03 |
| j2_drag | DOP853 | 0.5 | 4.187874e-05 | 4.698641e-08 | 1.257659e-06 | 2.885594e-05 |
| j2_drag | Radau | 0.5 | 1.503413e-05 | 1.744727e-08 | 4.114250e-07 | 1.503413e-05 |

The study also varies RK45 maximum step (120, 300, 900 s) and scalar versus component-specific absolute tolerance; see `integrator_method_summary.csv`. Solver choice changes error at fixed nominal controls; it does not establish one method as universally best. Radau is included as a cross-check, though these smooth orbital ODEs are not stiff problems.

## 6. Atmosphere reference context

The experiment samples PyMSIS across altitude, latitude, approximate local solar time, and controlled solar/geomagnetic inputs. Those are model-response experiments, not independent validation. The 2002 NRLMSISE-00 paper reports residual statistics for historical Jacchia density subsets. Its published summer/high-latitude 600–900 km subset (1085 points) gives β=−0.08 and σ=0.25; winter/high-latitude 600–900 km (1449 points) gives β=−0.14 and σ=0.19. The paper defines β as exp(weighted mean log(data/model))−1, a fractional mean residual, and σ as the standard deviation of log residuals; the report plots them separately. The paper also notes that density data are filtered differently from instantaneous model variability. These aggregate published results establish external context, but cannot be recomputed or directly matched to our single synthetic epoch/location. The supplementary point-level data were not available to this local experiment.

## 7. Uncertainty analysis

One-at-a-time (OAT) runs vary mass 80–120 kg, area 1.6–2.4 m², Cd 1.8–2.6, and an explicit exponential-density scale factor 0.5–2.0 around a 100 kg, 2 m², Cd=2.2 baseline. These are illustrative bounded engineering scenarios, not measured spacecraft distributions. Each runs the same 300 km semimajor-axis, e=0.001, i=51.6° orbit for up to three days with J2+drag. The seeded Monte Carlo uses 128 independent uniform draws over these ranges; independence and uniformity are not evidence-based probability claims.

| Quantity | Mean | Sample SD | 5th percentile | Median | 95th percentile | Range |
|---|---:|---:|---:|---:|---:|---:|
| final_altitude_km | 2.776047e+02 | 8.887175e+00 | 2.621446e+02 | 2.794305e+02 | 2.891022e+02 | [2.513726e+02, 2.906186e+02] |
| semimajor_axis_change_km | -1.224294e+01 | 1.083625e+01 | -3.167740e+01 | -9.449093e+00 | 6.234150e-01 | [-4.632112e+01, 1.994122e+00] |
| total_j2_energy_change_km2_s2 | -7.840857e-02 | 3.891763e-02 | -1.465516e-01 | -6.986898e-02 | -2.925151e-02 | [-1.972544e-01, -2.302482e-02] |
| integrated_drag_work_km2_s2 | -7.841448e-02 | 3.891788e-02 | -1.465578e-01 | -6.987507e-02 | -2.925656e-02 | [-1.972585e-01, -2.302967e-02] |

Pearson correlation with final altitude under this illustrative sample:
- `mass_kg`: 0.31584
- `reference_area_m2`: -0.40250
- `drag_coefficient`: -0.20511
- `density_scale`: -0.86111

The integrated NRLMSISE-00 environmental scenario results below are loaded from the previous, reproducible atmospheric validation run, with the same epoch, 300 km semimajor-axis initial case, spacecraft parameters, and J2+drag configuration. They are scenario comparisons, not random draws:

| Environment case | F10.7/F10.7a (sfu) | Ap | Duration (days) | Final altitude (km) |
|---|---:|---:|---:|---:|
| baseline | 140/140 | 4 | 9.277 | 120.000 |
| lower_solar | 70/70 | 4 | 14.000 | 263.421 |
| higher_solar | 200/200 | 4 | 6.070 | 120.000 |
| elevated_ap | 140/140 | 50 | 7.708 | 120.000 |

These results describe the selected short integrations and chosen input envelopes only. They are not confidence intervals, orbital-lifetime distributions, or validated priors. Density scale and ballistic coefficient enter drag multiplicatively, so their effects are strongly coupled. The new seeded propagation ensemble samples spacecraft properties and an explicit density-scale factor; the PyMSIS F10.7 and Ap values remain controlled scenarios, not random variables.

## 8. Numerical error and physical-model error

Local truncation error is controlled at each solver step by rtol/atol; global state and phase disagreement accumulate over the propagation. `max_step` is an upper bound, not a fixed interval, and output `t_eval` changes reporting density rather than the adaptive internal trajectory. Energy and angular-momentum drift diagnose numerical/force behavior for conservative models; under drag, mechanical energy changes physically. The method comparison isolates numerical sensitivity while the Kepler comparison isolates two-body integration against an analytical solution. Neither measures gravity-field truncation, atmosphere truth, Earth orientation, or parameter uncertainty.

## 9. Limitations and unresolved comparisons

- Orekit numerical propagation was not run because Java, Orekit, and Orekit data are absent. The external library comparison remains unfinished.
- Published NRLMSISE statistics are aggregate and regime-specific; no matched pointwise observations were compared with the simulator. Atmospheric empirical validation remains unfinished.
- The Monte Carlo ranges and independent-uniform assumptions are illustrative, not calibrated from spacecraft engineering data or observed model residuals.
- The J2 secular theory is first order and uses mean-element equations compared with fitted osculating elements; short-period terms create fit residuals.
- Earth reference constants are held fixed; drag uses simplified co-rotation and fixed ballistic properties; no winds, attitude, Earth orientation parameters, higher gravity terms, or third-body forces are included.
- The independent force reference shares SciPy, NumPy, constants, and floating-point arithmetic with production. It is a useful code/formulation cross-check but not a third-party software validation.
- No operational, flight-qualified, or orbit-determination accuracy is established.

## 10. Conclusions and next research steps

The Cartesian two-body implementation tracks the independent Kepler solution over eight periods in the selected circular-to-high-eccentricity set with the errors tabulated above. Measured J2 secular node, periapsis, and mean-anomaly rates are close to the first-order theory for the selected non-singular case; observed a/e/i excursions are periodic at first order. Solver method and physical input envelopes both affect finite-span predictions. The largest uncertainty effect in this experiment must be read from the generated distributions and correlations, not generalized beyond them.

Next, enable a configured Orekit runtime and data bundle for exact matched force comparisons; retrieve and archive the cited supplementary atmosphere tables for reproducible point-level matching; then calibrate uncertainty ranges from spacecraft geometry/Cd and published residual data. Preserve the current analytical Kepler benchmark as the baseline regression oracle.

## Reproduction

From `satellite-orbit-simulator/`, run `python experiments/independent_validation/run_independent_validation.py`. Output settings, software versions, constants, initial states, solver parameters, and actual measurements are saved in `results/independent_validation_results.json`. CSV histories and PNG/HTML plots sit beside the JSON.

## References

- Picone, J. M., Hedin, A. E., Drob, D. P., and Aikin, A. C. (2002), NRLMSISE-00 empirical model and statistical comparisons, *JGR Space Physics*, [doi:10.1029/2002JA009430](https://doi.org/10.1029/2002JA009430). The paper describes drag/accelerometer inputs and publishes density residuals for historical subsets.
- Orekit project documentation: [propagation architecture](https://www.orekit.org/site-orekit-latest/architecture/propagation.html), [Python wrapper](https://www.orekit.org/forge/projects/orekit-python-wrapper), and [downloads/data files](https://www.orekit.org/download.html).
- SciPy `solve_ivp` official reference: [methods and solver controls](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
- First-order secular J2 equations cross-checked against the published [MIT GPS lecture notes](https://ocw.mit.edu/courses/12-540-principles-of-the-global-positioning-system-spring-2012/2e7e22888dd18714ed32cbd3a592c520_MIT12_540S12_lec5.pdf) and standard averaged disturbing-potential results.
