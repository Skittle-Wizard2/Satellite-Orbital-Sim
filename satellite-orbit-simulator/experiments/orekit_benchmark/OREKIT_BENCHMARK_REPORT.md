# Orekit Independent Propagation Benchmark

Executed: 2026-12-05T19:54:17.081702+00:00

## Summary

The production Cartesian propagator was compared against Orekit 13.1.9 for six matched cases: three two-body and three two-body + J2. All comparisons were actually executed with `orekit-jpype` and Java jdk4py 25.0.5.1 / Java 25.0.5.1. Maximum position disagreement across these runs was 0.0143306 km in `j2_near_polar`. See the generated tables for each case and the convergence study. This validates numerical agreement for the selected equations and configurations; it does not establish operational accuracy.

## Configuration and force equivalence

- Initial epoch: J2000 00:00:00 TAI; elapsed time is integrated directly. UTC leap-second and Earth-orientation files are not used.
- Simulator state: ECI-like Cartesian `[x,y,z,vx,vy,vz]`, km, km/s; seconds.
- Orekit state: SI m, m/s internally, converted from the same initial Cartesian values and converted back to km and km/s for output.
- Both use μ = 398600.4418000000 km³/s². For J2 both use J2 = 0.00108262668, reference radius = 6371.0 km.
- Orekit uses central Newtonian attraction and (for J2) `J2OnlyPerturbation` alone. It does not use a full gravity field.
- An identity pseudo-inertial child frame on Orekit GCRF is used. The z axis is held fixed to the simulator's idealized symmetry axis; no Earth rotation or polar motion is introduced. This is a matched mathematical convention, not a precise transformation to ITRF.
- Production settings: SciPy `1.18.1` RK45, default rtol=1e-9, scalar atol=1e-12 (applied to km and km/s components), max_step=∞. Orekit reference: Dormand-Prince 8(5,3), rtol=2e-13, position atol=1e-7 m, velocity atol=1e-10 m/s, max_step=30 s. The different solvers intentionally provide an external high-accuracy reference; convergence sweeps estimate the production solver's contribution.
- Outputs are compared at identical elapsed timestamps. The production solver uses `solve_ivp` requested output times; Orekit is propagated directly to each same timestamp, so sampling grids are identical without comparing different plotting grids.
- Every case has a 25 km perigee surface margin. No singular classical-element cases are included: eccentricities are at least 0.001 and inclinations are non-equatorial. Argument of periapsis is therefore reportable, though the near-circular case is less well-conditioned.

## Case results

| case_id | force_model | position_error_km_max | position_error_km_rms | position_error_km_final | velocity_error_km_s_max | velocity_error_km_s_rms | velocity_error_km_s_final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two_body_near_circular | two_body | 0.000343866 | 0.000137376 | 0.000343866 | 3.69698e-07 | 1.49155e-07 | 3.69698e-07 |
| two_body_eccentric | two_body | 0.000257945 | 0.00010906 | 0.000203177 | 2.32414e-07 | 8.85298e-08 | 1.48897e-07 |
| two_body_inclined_phase | two_body | 0.000421342 | 0.00019156 | 0.000421342 | 1.98255e-07 | 9.43638e-08 | 1.98255e-07 |
| j2_moderate_inclination | j2 | 0.00963387 | 0.00416867 | 0.00963387 | 1.01332e-05 | 4.30944e-06 | 1.01332e-05 |
| j2_near_polar | j2 | 0.0143306 | 0.00626677 | 0.0142918 | 1.58111e-05 | 6.76003e-06 | 1.55422e-05 |
| j2_retrograde | j2 | 0.0136271 | 0.00555941 | 0.0120294 | 1.18896e-05 | 4.24011e-06 | 8.51222e-06 |

Orbital element differences are simulator minus Orekit; angular differences are wrapped to the shortest signed angle. Classical angles are available for these non-equatorial, eccentric cases, though argument of periapsis is less well conditioned for the e=0.001 case.

| case_id | da_km_final | da_km_max | da_km_rms | de_final | de_max | de_rms | di_rad_final | dRAAN_rad_final | dargp_rad_final | dM_rad_final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two_body_near_circular | 3.11775e-05 | 3.11775e-05 | 1.75931e-05 | -1.02474e-12 | 1.26263e-09 | 6.90773e-10 | 0 | -4.44089e-16 | 2.92936e-08 | -7.81103e-08 |
| two_body_eccentric | 2.82272e-05 | 2.83094e-05 | 1.61482e-05 | -5.64299e-10 | 1.15312e-09 | 4.01132e-10 | 8.88178e-16 | -1.33227e-15 | 1.87848e-08 | -5.22735e-08 |
| two_body_inclined_phase | 4.86798e-05 | 4.93273e-05 | 2.59991e-05 | 1.03878e-09 | 1.92363e-09 | 9.22972e-10 | 1.33227e-15 | 8.88178e-16 | 1.67933e-08 | -5.78807e-08 |
| j2_moderate_inclination | 0.000134211 | 0.000144857 | 7.50895e-05 | 1.3661e-09 | 2.77504e-09 | 8.01535e-10 | 2.34302e-10 | 3.66427e-09 | 1.76451e-07 | -1.48401e-06 |
| j2_near_polar | 0.000172376 | 0.00023614 | 0.000113672 | -5.21161e-09 | 5.71737e-09 | 1.72956e-09 | -3.72626e-11 | 2.31954e-10 | 8.11214e-08 | -2.09154e-06 |
| j2_retrograde | 0.000168585 | 0.000188368 | 0.000100495 | 7.70855e-10 | 5.01098e-09 | 1.66133e-09 | 9.64349e-11 | -7.65436e-10 | 9.94174e-08 | -1.50618e-06 |

### Conserved quantity drift (relative endpoint change)

| case_id | force_model | sim_energy_drift | orekit_energy_drift | sim_hz_drift | orekit_hz_drift | sim_h_drift | orekit_h_drift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two_body_near_circular | two_body | 4.45393e-09 | -3.11954e-15 | 2.22697e-09 | -2.19433e-15 | 2.22697e-09 | -1.79067e-15 |
| two_body_eccentric | two_body | 3.13636e-09 | -2.72737e-15 | 1.69864e-09 | 8.34353e-16 | 1.69864e-09 | -9.96237e-16 |
| two_body_inclined_phase | two_body | 4.05666e-09 | 8.34254e-15 | -1.94469e-09 | 5.41266e-15 | 1.94469e-09 | 4.43276e-15 |
| j2_moderate_inclination | j2 | 1.80929e-08 | -3.59612e-15 | 9.01351e-09 | -6.12876e-15 | 5.79616e-06 | 5.78686e-06 |
| j2_near_polar | j2 | 2.78997e-08 | -7.62037e-15 | 1.38952e-08 | 2.6322e-14 | -0.00023383 | -0.000233843 |
| j2_retrograde | j2 | 1.92978e-08 | -8.98043e-15 | -9.41427e-09 | 4.91475e-15 | 1.05179e-05 | 1.05086e-05 |

J2 energy includes the potential `-mu/r + mu*J2*R^2*(3*z^2/r^2 - 1)/(2*r^3)`, and h_z is conserved. The full angular momentum magnitude is listed for context but is not an invariant under J2. In the two-body cases, energy and full angular momentum should be conserved. Per-sample Cartesian, element, energy and h_z disagreements are in `comparison_timeseries.csv`; structured per-case metrics are in `case_summary.json`.

### Direct J2 force check

At each J2 initial state, Orekit's `J2OnlyPerturbation` acceleration was directly compared with the simulator's J2 correction term:

| case_id | difference_km_s2 |
| --- | --- |
| j2_moderate_inclination | 3.88008e-19 |
| j2_near_polar | 1.29304e-18 |
| j2_retrograde | 8.1675e-19 |

### Numerical convergence

Two representative J2 cases were swept over rtol=1e-6, 1e-8, 1e-10, 1e-12 at fixed component atol=(1e-12 km, 1e-14 km/s) and max_step=120 s; component position atol=1e-4, 1e-6, 1e-8, 1e-10 km with velocity atol scaled by 1e-2 at fixed rtol=1e-12 and max_step=120 s; and max_step=600, 300, 120, 60, 30, 15 s at fixed rtol=1e-10 and component atol=(1e-12 km, 1e-14 km/s).

| case | sweep | rtol | position_atol_km | velocity_atol_km_s | max_step_s | RMS_position_km | max_position_km | RMS_velocity_km_s | relative_energy_drift | relative_hz_drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| j2_moderate_inclination | relative_tolerance | 1e-06 | 1e-12 | 1e-14 | 120 | 0.164001 | 0.399967 | 0.000169544 | 8.19519e-07 | 4.06735e-07 |
| j2_moderate_inclination | relative_tolerance | 1e-08 | 1e-12 | 1e-14 | 120 | 0.0355701 | 0.0830994 | 3.67739e-05 | 1.60308e-07 | 7.98945e-08 |
| j2_moderate_inclination | relative_tolerance | 1e-10 | 1e-12 | 1e-14 | 120 | 0.000431376 | 0.000991949 | 4.45934e-07 | 1.83938e-09 | 9.16378e-10 |
| j2_moderate_inclination | relative_tolerance | 1e-12 | 1e-12 | 1e-14 | 120 | 4.34253e-06 | 9.94308e-06 | 4.48896e-09 | 1.82343e-11 | 9.08641e-12 |
| j2_moderate_inclination | absolute_tolerance | 1e-12 | 0.0001 | 1e-06 | 120 | 0.149238 | 0.356306 | 0.000154317 | 7.32785e-07 | 3.66976e-07 |
| j2_moderate_inclination | absolute_tolerance | 1e-12 | 1e-06 | 1e-08 | 120 | 0.0030047 | 0.00691255 | 3.1063e-06 | 1.28475e-08 | 6.42153e-09 |
| j2_moderate_inclination | absolute_tolerance | 1e-12 | 1e-08 | 1e-10 | 120 | 4.0458e-05 | 9.25247e-05 | 4.18251e-08 | 1.68983e-10 | 8.44674e-11 |
| j2_moderate_inclination | absolute_tolerance | 1e-12 | 1e-10 | 1e-12 | 120 | 5.84459e-06 | 1.33634e-05 | 6.04179e-09 | 2.43993e-11 | 1.21821e-11 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 600 | 0.000431376 | 0.000991949 | 4.45934e-07 | 1.83938e-09 | 9.16378e-10 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 300 | 0.000431376 | 0.000991949 | 4.45934e-07 | 1.83938e-09 | 9.16378e-10 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 120 | 0.000431376 | 0.000991949 | 4.45934e-07 | 1.83938e-09 | 9.16378e-10 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 60 | 0.000431376 | 0.000991949 | 4.45934e-07 | 1.83938e-09 | 9.16378e-10 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 30 | 0.000301021 | 0.000690079 | 3.11159e-07 | 1.26528e-09 | 6.27125e-10 |
| j2_moderate_inclination | max_step | 1e-10 | 1e-12 | 1e-14 | 15 | 1.20387e-05 | 2.75058e-05 | 1.24434e-08 | 5.0131e-11 | 2.48092e-11 |
| j2_retrograde | relative_tolerance | 1e-06 | 1e-12 | 1e-14 | 120 | 0.102548 | 0.267885 | 7.88562e-05 | 3.72024e-07 | -1.29366e-07 |
| j2_retrograde | relative_tolerance | 1e-08 | 1e-12 | 1e-14 | 120 | 0.0286462 | 0.0745871 | 2.1998e-05 | 1.0877e-07 | -4.4086e-08 |
| j2_retrograde | relative_tolerance | 1e-10 | 1e-12 | 1e-14 | 120 | 0.000648528 | 0.00156327 | 4.93664e-07 | 2.18133e-09 | -1.05485e-09 |
| j2_retrograde | relative_tolerance | 1e-12 | 1e-12 | 1e-14 | 120 | 7.04756e-06 | 1.67762e-05 | 5.35703e-09 | 2.31214e-11 | -1.11734e-11 |
| j2_retrograde | absolute_tolerance | 1e-12 | 0.0001 | 1e-06 | 120 | 0.102527 | 0.267828 | 7.88403e-05 | 3.72027e-07 | -1.29367e-07 |
| j2_retrograde | absolute_tolerance | 1e-12 | 1e-06 | 1e-08 | 120 | 0.00307355 | 0.00747537 | 2.34228e-06 | 1.04502e-08 | -5.54114e-09 |
| j2_retrograde | absolute_tolerance | 1e-12 | 1e-08 | 1e-10 | 120 | 4.48171e-05 | 0.000107544 | 3.41024e-08 | 1.48307e-10 | -7.91889e-11 |
| j2_retrograde | absolute_tolerance | 1e-12 | 1e-10 | 1e-12 | 120 | 8.03912e-06 | 1.92118e-05 | 6.11344e-09 | 2.64963e-11 | -1.38764e-11 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 600 | 0.000648528 | 0.00156327 | 4.93664e-07 | 2.18133e-09 | -1.05485e-09 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 300 | 0.000648528 | 0.00156327 | 4.93664e-07 | 2.18133e-09 | -1.05485e-09 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 120 | 0.000648528 | 0.00156327 | 4.93664e-07 | 2.18133e-09 | -1.05485e-09 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 60 | 0.000648339 | 0.00156287 | 4.93532e-07 | 2.1804e-09 | -1.05309e-09 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 30 | 0.000173113 | 0.000416183 | 1.3182e-07 | 5.66998e-10 | -1.99097e-10 |
| j2_retrograde | max_step | 1e-10 | 1e-12 | 1e-14 | 15 | 6.02159e-06 | 1.43787e-05 | 4.58046e-09 | 1.95223e-11 | -6.77167e-12 |

For the moderate-inclination case, RMS position disagreement fell from 0.164 km at rtol=1e-6 to 5.53e-6 km at rtol=1e-12, with energy drift dropping from 8.20e-7 to 2.31e-11. At rtol=1e-10, max_step caps of 600 through 60 s gave the same sampled error to reported precision, indicating the RK45 error controller selected smaller internal steps. Reducing the cap to 30 s lowered RMS position difference to 3.02e-4 km and 15 s to 1.20e-5 km. Details for both cases are in `convergence_summary.csv`; the plot is `numerical_convergence.png`.

## Atmosphere-validation preparation

No atmospheric propagation was attempted. A future matched comparison needs identical UTC epoch, geodetic altitude/latitude/longitude, local solar time, daily and averaged F10.7, Ap history, and density units; it must verify total mass density rather than a species number density. NASA's [NRLMSIS-00 model description](https://ccmc.gsfc.nasa.gov/models/NRLMSISE~00/) lists these inputs and total mass density as an output. Historical solar and geomagnetic inputs are available through [NASA SPDF OMNIWeb](https://omniweb.gsfc.nasa.gov/omniweb/html/ow_data.html); dataset version, temporal averaging, fill values, and time convention must be recorded. A candidate observational source is the [TU Delft thermosphere data portal](https://thermosphere.tudelft.nl/); product units, uncertainty, time/geolocation coverage and data provenance must be checked before attempting a match. A model-to-model comparison alone would not establish empirical validity. No atmosphere data or drag cases were used in this milestone.

## Limitations and interpretation

Orekit and the simulator both integrate numerical equations, so the comparison is independent software/model implementation, not comparison against a closed-form solution. The comparison isolates gravity-only force dynamics and does not include atmospheric drag. The chosen frame deliberately matches the fixed z-axis model, so it does not assess inertial-to-terrestrial transforms or Earth-orientation differences. The approximate `6371 km` radius is retained exactly to match this project, even though the value is not asserted to be the physical equatorial radius used by an operational gravity product. Classical mean anomaly and argument of periapsis become ill-conditioned as eccentricity approaches zero; use the Cartesian results as primary evidence. Short, selected test cases do not prove universal accuracy.

## Automated and repository checks

Five deterministic tests were added for benchmark configuration, perigee validity, wrapped angle differences, state/element comparison statistics, correct J2 energy and angular-momentum diagnostics, and result CSV round-tripping. The focused benchmark tests passed (**5 passed**). The complete repository suite passed (**250 passed in 326.48 s**). Focused two-body/reference tests passed (**80 passed**); selected J2, convergence and long-duration tests passed (**102 passed**); atmospheric-drag tests passed (**36 passed**). `python -m compileall -q simulation app.py experiments tests` completed successfully. `git diff --check` completed successfully; Git reported only line-ending normalization notices for README files.

## Reproduction

From the project root, with its existing `.venv` active:

```powershell
python -m venv "$env:TEMP/satellite-project-orekit-benchmark"
& "$env:TEMP/satellite-project-orekit-benchmark/Scripts/python.exe" -m pip install -r experiments/orekit_benchmark/requirements-orekit.txt
python experiments/orekit_benchmark/run_orekit_benchmark.py --orekit-python "$env:TEMP/satellite-project-orekit-benchmark/Scripts/python.exe"
```

The project's `.venv` remains unchanged. Generated data, run configuration, and PNG plots are in `experiments/orekit_benchmark/results/`. The runner refuses to replace nonempty results unless `--overwrite` is supplied.

## References

1. Orekit [`J2OnlyPerturbation` API](https://www.orekit.org/site-orekit-latest/apidocs/org/orekit/forces/gravity/J2OnlyPerturbation.html).
2. Orekit [`NumericalPropagator` API](https://www.orekit.org/site-orekit-latest/apidocs/org/orekit/propagation/numerical/NumericalPropagator.html).
3. [`orekit-jpype` 13.1.9.1 package and installation notes](https://pypi.org/project/orekit-jpype/13.1.9.1/).
4. SciPy [`solve_ivp` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
5. NASA CCMC [NRLMSIS-00 model description](https://ccmc.gsfc.nasa.gov/models/NRLMSISE~00/).
6. NASA SPDF [OMNIWeb data products](https://omniweb.gsfc.nasa.gov/omniweb/html/ow_data.html).
7. TU Delft [thermosphere density data portal](https://thermosphere.tudelft.nl/) (candidate external observation source; not accessed for results here).
