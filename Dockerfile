FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tools/fetch_models.py tools/
RUN python tools/fetch_models.py models
COPY family family
CMD ["python", "-m", "family.server"]
