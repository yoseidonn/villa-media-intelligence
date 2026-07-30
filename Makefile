.PHONY: help install dev-install db-init db-migrate pipeline pipeline-resume pipeline-stage clean test lint format docker-up docker-down artifact restore

help:
	@echo "Media Intelligence Platform"
	@echo ""
	@echo "Usage:"
	@echo "  make install         Install production dependencies"
	@echo "  make dev-install     Install with dev dependencies"
	@echo "  make db-init         Initialize database schema"
	@echo "  make pipeline        Run full pipeline"
	@echo "  make pipeline-resume Resume from last checkpoint"
	@echo "  make api             Start FastAPI server"
	@echo "  make docker-up       Start all services via Docker Compose"
	@echo "  make docker-down     Stop all services"
	@echo "  make artifact        Generate artifact from database"
	@echo "  make test            Run tests"
	@echo "  make lint            Run linter"
	@echo "  make clean           Remove artifacts and cache"

install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

db-init:
	python -m database.init_db

pipeline:
	python -m pipeline.orchestrator --full

pipeline-resume:
	python -m pipeline.orchestrator --resume

pipeline-stage:
	python -m pipeline.orchestrator --stage $(STAGE)

api:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

docker-up:
	docker compose -f docker/docker-compose.yml up -d

docker-down:
	docker compose -f docker/docker-compose.yml down

artifact:
	python -m pipeline.artifact --export

restore:
	bash scripts/restore.sh $(ARTIFACT_DIR)

test:
	pytest tests/ -v

lint:
	ruff check .

format:
	ruff format .

clean:
	rm -rf artifacts/*
	rm -rf cache/models/*
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
