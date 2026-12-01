# [COURSE-STANDARD: INSY670 Dockerfile — python:3.11-slim + Flask on port 5050]
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# [EXPERIMENTAL: Copy requirements.txt before application source to leverage Docker layer caching]
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# [COURSE-STANDARD: INSY670 Dockerfile — copy application and run app.py]
COPY . .

EXPOSE 5050

CMD ["python", "app.py"]
