FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
COPY brawl_lab ./brawl_lab
RUN uv sync --locked --no-dev
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["uv", "run", "--no-sync", "brawl-lab"]
