.PHONY: help install test serve lint check dev export

.DEFAULT_GOAL := help

help: ## List available make targets
	@grep -E '^[a-zA-Z_/-]+:.*?##' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?##"} {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install inferno package in editable mode
	pip install -e .

test: ## Run the unit test suite with coverage reports
	mkdir -p reports
	rm -rf reports/coverage_html
	PYTHONPATH=. pytest \
	  --junitxml=reports/junit.xml \
	  --cov=app \
	  --cov-report=term-missing \
	  --cov-report=xml:reports/coverage.xml \
	  --cov-report=html:reports/coverage_html

serve: ## Launch the API locally with uvicorn
	uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000

lint: ## Lint the code using ruff
	ruff format

check: ## Format the code using ruff
	ruff format --check

dev: ## Start the development server
	fastapi dev app/main.py

export: ## Export UV lock to requirements.txt
	uv export --format requirements-txt > requirements.txt
