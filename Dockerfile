# ── Build stage: install deps in a clean layer ──────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install only CPU-only PyTorch to keep image small
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# ── Runtime stage ────────────────────────────────────────────────────────
FROM python:3.11-slim

# Non-root user for security
RUN useradd --create-home appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Pre-create writable dirs the app / Gradio / torch may need
RUN mkdir -p /home/appuser/.cache && chown -R appuser:appuser /home/appuser /app

USER appuser

# HF Spaces default port
EXPOSE 7860

ENV PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
