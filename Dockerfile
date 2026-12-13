FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt requirements-production.txt ./
RUN pip install --no-cache-dir -r requirements-production.txt
COPY dashboard.py activity.py graph.py config.py models.py state.py providers.py llm.py openrouter_client.py reporting.py ./
COPY agents ./agents
COPY tools ./tools
COPY web ./web
ENV DISABLE_BENCHMARKS=1 PYTHONUNBUFFERED=1
CMD ["sh", "-c", "exec uvicorn dashboard:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --proxy-headers --forwarded-allow-ips '*' "]
