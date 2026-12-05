FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CAMP_RANK_HOST=0.0.0.0 \
    CAMP_RANK_PORT=8000 \
    CAMP_RANK_DB_PATH=/tmp/camp_site_rank_state.db \
    CAMP_RANK_POLICY_PATH=/app/configs/campsite_rank_policy.json \
    CAMP_RANK_EXPORT_DIR=/tmp/camp_site_rank_exports

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["python3", "-m", "camp_site_rank.server", "--host", "0.0.0.0", "--port", "8000"]
