FROM python:3.11-slim

# Create a non-root system user to run the app
RUN groupadd -r appgroup && useradd -r -g appgroup -m appuser

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY app/ app/
COPY regression_model.pkl .
COPY classification_model.pkl .
COPY regression_features.json .
COPY classification_features.json .

# Hand ownership of the app directory to the non-root user
RUN chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
