FROM python:3.11-slim

# libgomp1 : requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY sql ./sql
COPY app ./app
COPY .streamlit ./.streamlit
COPY models ./models
COPY artifacts ./artifacts

RUN pip install --no-cache-dir -e ".[api,dashboard]"

EXPOSE 8000 8501
# Par défaut : l'API. Le dashboard est lancé par docker-compose.
CMD ["uvicorn", "creditrisk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
