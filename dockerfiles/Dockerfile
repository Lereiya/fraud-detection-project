# Dockerfile
# Containerised version of the fraud detection pipeline.
#
# Design choices:
#   - python:3.11-slim base keeps the final image small (~500MB vs ~1GB for full python)
#   - Dependencies installed in a separate layer so they cache across code changes
#   - Non-root user so the container can't be used to escalate on the host
#   - PIP_NO_CACHE_DIR to keep layer size down
#   - The pipeline is invoked via `python -m src.<script>` so any stage can be run

FROM python:3.14-slim

# Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps
# build-essential is only needed if a wheel isn't available;
# libgomp1 is required by xgboost at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

#  Python deps (separate layer for caching) 
COPY dockerfiles/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY src/ /app/src/
COPY models/ /app/models/

#  Non-root user 
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

# Default command
# Override at runtime, e.g.:
#   docker run fraud-detector python -m src.train_model
#   docker run fraud-detector python -m src.evaluate_model
CMD ["python", "-m", "src.evaluate_model"]