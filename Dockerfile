FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    COASTPILOT_ROOT=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Offline Istria demo writes demo/public/coastpilot_map.html.
# Mount ./demo to keep those artifacts on the host. Pipeline data/ is not used.
CMD ["python", "scripts/run_demo.py"]
