# syntax=docker/dockerfile:1

FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_DEBUG=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ffmpeg libsm6 libxext6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir -e .

EXPOSE 5000

# app.py starts Waitress when FLASK_DEBUG is false.
CMD ["python", "app/app.py"]
