FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib HF_HOME=/app/artifacts/huggingface TORCH_HOME=/app/artifacts/torch
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --uid 10001 --create-home appuser
COPY --chown=appuser:appuser . .
RUN mkdir -p data mlruns artifacts && chown -R appuser:appuser /app
USER appuser
CMD ["python", "-m", "pytest", "-q"]
