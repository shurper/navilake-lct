.PHONY: install run-api run-worker lint fmt type test pre-commit docker-up docker-down

install:
	poetry install
	poetry run pre-commit install

run-api:
	poetry run uvicorn navilake.api.main:app --reload --port 8080

run-worker:
	poetry run celery -A navilake.workers.tasks.celery_app worker -l INFO

lint:
	poetry run ruff check .

fmt:
	poetry run ruff check . --fix
	poetry run black .

type:
	poetry run mypy src tests

test:
	poetry run pytest

pre-commit:
	poetry run pre-commit run --all-files

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down -v
