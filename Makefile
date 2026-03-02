PYTHON ?= python3
VENV ?= .venv
VENV_PY ?= $(VENV)/bin/python
PIP ?= $(VENV_PY) -m pip

NOTEBOOK_DEPS = \
	numpy \
	pandas \
	matplotlib \
	seaborn \
	python-dotenv \
	openai \
	sentence-transformers \
	scikit-learn \
	chromadb \
	langchain-openai \
	langchain-community \
	jupyterlab \
	ipykernel

.PHONY: help venv install install-notebook env check-env clean

help:
	@echo "Targets disponibles:"
	@echo "  make venv            -> crea el entorno virtual en $(VENV)"
	@echo "  make install         -> crea venv e instala dependencias del notebook"
	@echo "  make env             -> crea .env con variables base (si no existe)"
	@echo "  make check-env       -> valida que OPENAI_API_KEY este seteada"
	@echo "  make clean           -> elimina el entorno virtual"

venv:
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv install-notebook env

install-notebook:
	$(PIP) install $(NOTEBOOK_DEPS)

env:
	@if [ ! -f .env ]; then \
		echo "Creando .env base..."; \
		printf "OPENAI_API_KEY=\nHF_TOKEN=\n" > .env; \
	else \
		echo ".env ya existe, no se sobrescribe."; \
	fi

check-env:
	@if [ ! -f .env ]; then \
		echo "Falta .env. Ejecuta: make env"; \
		exit 1; \
	fi
	@if ! grep -q '^OPENAI_API_KEY=.' .env; then \
		echo "OPENAI_API_KEY esta vacia en .env"; \
		exit 1; \
	fi
	@echo "Variables de entorno OK."

clean:
	rm -rf $(VENV)
