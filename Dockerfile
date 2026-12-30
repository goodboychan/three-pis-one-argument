FROM python:3.12-slim
LABEL org.opencontainers.image.source=https://github.com/goodboychan/three-pis-one-argument
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tools/fetch_models.py tools/
RUN python tools/fetch_models.py models
RUN apt-get update && apt-get install -y --no-install-recommends v4l-utils espeak-ng alsa-utils && rm -rf /var/lib/apt/lists/*
COPY family family
CMD ["python", "-m", "family.server"]
