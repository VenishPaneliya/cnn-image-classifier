.PHONY: install train evaluate api web test lint format up down

install:
	pip install -r backend/requirements-dev.txt -r ml/requirements.txt
	cd frontend && npm ci

train:
	python -m ml.train --data-dir data/raw --output-dir models

evaluate:
	python -m ml.evaluate --model-dir models

api:
	uvicorn app.main:app --app-dir backend --reload --port 8000

web:
	cd frontend && npm run dev

test:
	cd backend && pytest tests
	pytest ml/tests
	cd frontend && npm test

lint:
	ruff check backend ml && ruff format --check backend ml
	cd frontend && npm run typecheck

format:
	ruff check --fix backend ml && ruff format backend ml

up:
	docker compose up --build -d

down:
	docker compose down
