# Local telemetry demonstration results

Four matched 300 km-class LEO simulations were executed using the same initial osculating elements and integrator settings. The atmosphere is the project's configured exponential approximation; this is a pipeline demonstration, not a lifetime prediction.

| Gravity | Drag | Records | Initial altitude (km) | Final altitude (km) | Change (km) | Peak drag (km/s²) | Δ energy (km²/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| two_body | False | 121 | 293.329000 | 303.732924 | 10.403924 | n/a | 1.18024328e-07 |
| j2 | False | 121 | 293.329000 | 294.469567 | 1.140567 | n/a | 1.1884838e-07 |
| two_body | True | 121 | 293.329000 | 303.031274 | 9.702274 | 2.9073587746271887e-08 | -0.00287149906 |
| j2 | True | 121 | 293.329000 | 293.735769 | 0.406769 | 2.923649226570483e-08 | -0.00310624098 |

The endpoint altitude differences include orbital radial/short-period motion, so a four-hour endpoint change is not presented as a secular decay rate. Compare semimajor axis and energy changes with the matched gravity-only cases. The density is fixed by the exponential profile and does not represent space weather.

The SQL summary comes from DuckDB queries over the stored Parquet telemetry. Within-run correlation is descriptive only and can be affected by orbital geometry; it is not evidence of causal density response.

![Altitude and energy comparison](mission_comparison.png)
