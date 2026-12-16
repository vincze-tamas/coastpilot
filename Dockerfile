FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    COASTPILOT_ROOT=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tracked runtime inputs only. Generated data/ and demo/ stay out of the image.
COPY run_pipeline.py .
COPY pipeline ./pipeline
COPY scripts ./scripts
COPY tools ./tools
COPY fixtures ./fixtures

# Offline Istria demo writes demo/public/coastpilot_map.html at runtime.
# Mount ./demo to keep those artifacts on the host.
CMD ["python", "scripts/run_demo.py"]
