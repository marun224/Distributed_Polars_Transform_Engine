#!/usr/bin/env bash
# Run a command (default: the full test suite) inside a Linux container with the project's
# own venv — for Windows hosts where Ray / pyiceberg-core binaries cannot run.
#
# From the repo root on the host (PowerShell):
#   docker run --rm --shm-size=2g -v "${PWD}:/work" -v polaray-venv:/venv `
#     -v polaray-uv-cache:/root/.cache/uv `
#     -e POLARAY_CATALOG__URI=http://host.docker.internal:8182 `
#     -e POLARAY_S3__ENDPOINT=http://host.docker.internal:9100 `
#     python:3.12-bookworm bash /work/scripts/linux_test.sh [command ...]
#
# The venv lives in the `polaray-venv` docker volume (never in the mounted repo); credentials
# come from the repo's .env, the catalog / MinIO endpoints are overridden to reach the host.
set -euo pipefail
cd /work
export UV_PROJECT_ENVIRONMENT=/venv UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
if [ ! -x /venv/bin/python ] || ! /venv/bin/python -c "import uv" 2>/dev/null; then
  python -m venv /venv
  /venv/bin/python -m pip install -q "uv==0.13.10"
fi
/venv/bin/python -m uv sync --frozen --all-extras -q
# shellcheck disable=SC1091
source /venv/bin/activate
if [ "$#" -eq 0 ]; then
  set -- python -m pytest tests -q -p no:cacheprovider
fi
exec "$@"
