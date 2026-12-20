# Optional local Airflow orchestration

The standalone pipeline is the supported path for Windows and does not import
Airflow. The DAG at `orchestration/dags/mission_analytics.py` fans out four
deterministic scenario tasks, then runs a SQL summary task after all four finish.
Each scenario task calls the same idempotent `telemetry.run_pipeline` function;
large telemetry files remain in Parquet on disk and only run IDs and one summary
path use XCom. Scenario retries return the existing completed run safely.

## Windows setup status

Airflow does not support native Windows execution. Its supported local approaches
are WSL2 or Linux containers. On this workstation the Docker CLI exists but the
Docker Desktop Linux engine pipe is absent, and `wsl --status` is denied, so an
Airflow scheduler/DAG run could not be executed here. This is a clear environment
limitation; no Airflow success is claimed. The DAG source compiles, but parsing it
requires Airflow installed in a supported Linux environment.

On a machine with WSL2, use a Linux Python environment and follow the current
[Airflow installation prerequisites](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html)
and [local quick start](https://airflow.apache.org/docs/apache-airflow/stable/start.html).
Install Airflow with the official constraints file matching the chosen Airflow
version and Python version. Keep Airflow in its own environment rather than the
simulator `.venv`. Set `AIRFLOW_HOME`, add the repository to `PYTHONPATH`, and
point `AIRFLOW__CORE__DAGS_FOLDER` at `orchestration/dags`. Start the local
standalone scheduler/web UI using the official quick-start steps, then trigger
`satellite_mission_analytics` manually. Its outputs go under
`experiments/mission_analytics/results`.

No cloud account, paid service, or network connection is needed by the actual
simulation pipeline. Airflow setup and installing Python packages do require a
supported environment and package access.
