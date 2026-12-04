FROM ghcr.io/astral-sh/uv:0.12.13 AS uv
FROM python:3.12-slim
LABEL io.infergrid.owner="ha-validation"
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" HOME=/tmp
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev --extra postgres
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra postgres --no-editable \
    && groupadd --gid 10001 infergrid \
    && useradd --uid 10001 --gid infergrid --no-create-home infergrid
USER 10001:10001
ENTRYPOINT ["infergrid"]
