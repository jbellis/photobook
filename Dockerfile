# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.10-bookworm-slim

WORKDIR /app

# Keep runtime output immediate and make image output location explicit.
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Install only reflow-path dependencies from lockfile.
COPY . .

RUN uv sync --frozen

ENTRYPOINT ["uv", "run", "photobook/collage.py", "--faces", "none", "--no-render"]
