FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=9101

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fraud_engine ./fraud_engine
COPY artifacts ./artifacts

EXPOSE 9101

CMD ["python", "-m", "fraud_engine.api", "--model", "artifacts/model.joblib"]
