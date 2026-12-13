FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY config/brand.json /config/brand.json
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY config ./config
COPY ml ./ml
COPY api ./api
COPY streaming ./streaming
COPY monitoring ./monitoring
COPY evaluation ./evaluation
COPY simulator ./simulator
COPY --from=frontend-builder /frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
