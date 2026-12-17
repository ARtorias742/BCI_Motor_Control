# BCI Motor Control — Multi-stage Dockerfile
# Build: docker build -t bci-motor-control .
# Run:   docker run --rm -e SDL_VIDEODRIVER=dummy bci-motor-control

# ─── Builder stage ───────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Install system deps for building wheels and pygame
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libsdl2-dev \
    libsdl2-image-dev \
    libsdl2-mixer-dev \
    libsdl2-ttf-dev \
    libfreetype6-dev \
    libportmidi-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps to /install
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ─── Runtime stage ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Install runtime system deps (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsdl2-2.0-0 \
    libsdl2-image-2.0-0 \
    libsdl2-mixer-2.0-0 \
    libsdl2-ttf-2.0-0 \
    libfreetype6 \
    libportmidi0 \
    libopenblas0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy source code
COPY . .

# Create directories
RUN mkdir -p /models /data/training \
    && chown -R 1000:1000 /app /models /data

# Non-root user for security
RUN useradd -m -u 1000 bci && chown -R bci:bci /app /models /data
USER bci

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CONFIG_PATH=/app/config/config.yaml \
    SDL_VIDEODRIVER=dummy

# Headless mode for servers/CI
ENV SDL_VIDEODRIVER=dummy

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import src; print('OK')" || exit 1

# Entry point
ENTRYPOINT ["python", "src/main.py"]
CMD ["--help"]