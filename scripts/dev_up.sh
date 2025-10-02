#!/usr/bin/env bash
set -euo pipefail
poetry install
poetry run pre-commit install
make docker-up
