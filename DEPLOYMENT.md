# Deployment Guide

## Local Development (verified working)

This is the path this project was actually built and tested against.
See the main [README.md](README.md) Quick Start, Option B, for the
commands. Below are the specific issues that came up during development
and how they were resolved -- keeping these in case they recur.

### Postgres connection issues
If `psql` isn't found: it's likely installed but not on your `PATH`.
Check `/Library/PostgreSQL/<version>/bin/psql` (macOS) and add it to your
shell profile.

If password authentication fails repeatedly and you're not certain of the
password: reset it directly via pgAdmin's Query Tool (`ALTER USER
postgres WITH PASSWORD 'newpassword';`) rather than guessing further, or
stand up a disposable Postgres via Docker on a non-default port to avoid
the conflict entirely:
```bash
docker run --name ecdsp-postgres-dev -e POSTGRES_PASSWORD=devpass123 \
  -e POSTGRES_DB=ecdsp -p 5434:5432 -d postgres:16
```

### MLflow "filestore in maintenance mode" error
MLflow 3.x deprecated the plain filesystem tracking backend for `mlflow
ui`. Either:
```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
```
or point at a SQLite backend instead (what this project's model scripts
actually use): `mlflow.set_tracking_uri("sqlite:///mlflow.db")`.

### XGBoost segfaults (macOS + Anaconda)
If you hit `Symbol not found: ___kmpc_dispatch_deinit` or a bare
segfault importing/fitting XGBoost: this is a known libomp/MKL conflict
between Anaconda's bundled OpenMP runtime and XGBoost's. Three fixes were
attempted on this project's dev machine, in order, and none fully
resolved it:
1. `brew install libomp` / `brew reinstall libomp`
2. `conda install -c conda-forge xgboost` (fixes the *import*, not the
   segfault on `.fit()`)
3. `KMP_DUPLICATE_LIB_OK=TRUE python3 script.py` (standard workaround,
   still segfaulted here)

This project's models use CatBoost + LightGBM only as a result --
documented, not hidden. If XGBoost works fine in your environment, it can
be added back to any model's ensemble dict.

### Streamlit `width='stretch'` crash on `st.dataframe`
Streamlit's `use_container_width` deprecation guidance says to replace it
with `width='stretch'` -- this works for chart elements
(`st.plotly_chart`, `st.bar_chart`) but **not** for `st.dataframe`, which
still expects an integer pixel width or `None` in current versions.
`dashboard/app.py` uses `use_container_width=True` specifically for the
one `st.dataframe` call and `width='stretch'` everywhere else.

---

## Docker Compose (verified end-to-end, clean-state build)

See the main README's Quick Start, Option A. A few things worth knowing
before running it for the first time:

- **Run `docker compose run --rm etl` before `docker compose up`.** The
  `etl` service is profile-gated (`profiles: ["etl"]`) so it doesn't run
  automatically on `up` -- it's meant to be a one-time (or on-demand)
  step, not a long-running container. If you skip it, the `api` service
  will fail its startup check with a clear error (`Missing model
  artifact... Run 'python models/train_all.py' first`).
- **First Postgres startup only** runs the SQL init scripts
  (`sql/01_*.sql` through `sql/03_*.sql`, mounted to
  `/docker-entrypoint-initdb.d`). If you need to re-run the schema after
  the container has already initialized once, you'll need to drop the
  `pgdata` volume first: `docker compose down -v`.
- **The API healthcheck** waits up to 15 seconds before its first check
  (`start_period: 15s`) to allow time for the four models to load from
  disk. The dashboard's `depends_on: api: condition: service_healthy`
  means it won't start until that check passes.

If something doesn't work on first try: check `docker compose logs
<service>` for the specific container, and compare against the
local-Python path (Option B), which is fully verified and can help
isolate whether an issue is Docker-specific or a genuine code bug.

---

## Production Considerations (not implemented, worth stating explicitly)

This project demonstrates the engineering *patterns* a production system
would use, at a scope appropriate to a solo portfolio project -- it is
not literally production infrastructure. Explicitly out of scope:
- No authentication/authorization on the API
- No CI/CD pipeline
- No horizontal scaling / load balancing
- No real monitoring/alerting (MLflow tracks experiments, not production
  model drift)
- No real user load has ever touched this system

Stating this plainly is itself the point -- see `ARCHITECTURE.md`
Section 12 for the original, pre-implementation version of this same
disclosure.