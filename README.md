# polaray

Distributed ETL engine: **Polars** for compute, **Ray** for distributed execution, **Apache Iceberg**
(REST catalog + S3/MinIO) for storage, **KubeRay** for deployment.

> Pre-alpha. See [plan.md](docs/plan.md) for the design and phases, and [TRACKER.md](docs/TRACKER.md) for progress.

## Development setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install uv
uv sync                      # installs runtime + dev + notebook groups into .venv
Copy-Item .env.example .env  # then edit endpoints/credentials
uv run pytest -m "not integration"
uv run python scripts/smoke_connectivity.py
```

All commands run inside the project virtual environment. A log of every command executed is kept in
[COMMANDS.md](docs/COMMANDS.md).

## License

Apache-2.0
