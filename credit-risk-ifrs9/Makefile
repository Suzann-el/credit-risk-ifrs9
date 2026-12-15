PY ?= python

.PHONY: install demo pipeline test lint dashboard api docker

install:
	$(PY) -m pip install -e ".[api,dashboard,dev]"

demo:            ## pipeline complet sur données synthétiques (aucun téléchargement)
	$(PY) -m creditrisk.pipeline --synthetic

pipeline:        ## pipeline sur Lending Club (placer le CSV dans data/raw/)
	$(PY) -m creditrisk.pipeline --raw data/raw/accepted_2007_to_2018Q4.csv

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests app

dashboard:
	$(PY) -m streamlit run app/dashboard.py

api:
	$(PY) -m uvicorn creditrisk.api.main:app --reload

docker:
	docker compose up --build
