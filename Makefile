.PHONY: setup install test test-mlx clean help

# Default target
.DEFAULT_GOAL := help

setup: ## Create clean conda environment and install GeoCLIP (RECOMMENDED)
	@echo "Creating clean GeoCLIP environment..."
	@bash setup_env.sh

install: ## Install in current environment (may have dependency conflicts)
	@echo "Installing in current environment..."
	pip install -r requirements.txt
	@if [ "$$(uname -m)" = "arm64" ]; then \
		echo "Installing MLX for Apple Silicon..."; \
		pip install -r requirements-mlx.txt; \
	fi
	pip install -e .

test: ## Run basic compatibility tests
	@echo "Running GeoCLIP compatibility tests..."
	python test_mlx_compatibility.py

test-mlx: ## Run MLX forward pass comparison test
	@echo "Running MLX forward pass comparison..."
	python test_mlx_forward_pass.py

clean: ## Remove build artifacts and cache
	@echo "Cleaning build artifacts..."
	rm -rf build/ dist/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

help: ## Show this help message
	@echo "GeoCLIP - Makefile Commands"
	@echo "============================"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Quick Start:"
	@echo "  make setup     # Create clean environment (RECOMMENDED)"
	@echo "  conda activate geoclip"
	@echo "  make test      # Verify installation"
