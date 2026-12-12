FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    COASTPILOT_ROOT=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Offline Istria demo: heuristic labels and public/coastpilot_map.html.
# Mount ./data and ./public to keep artifacts on the host.
CMD ["python", "scripts/run_demo.py"]
