FROM ghcr.io/astral-sh/uv:0.12.13 AS uv
FROM python:3.12-slim
ARG VCS_REF=unavailable
LABEL org.opencontainers.image.source="https://github.com/RaghulKS/InferGrid" \
      org.opencontainers.image.revision=$VCS_REF
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" HOME=/tmp
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev --extra evaluation --extra gpu
COPY README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts
RUN uv sync --locked --no-dev --extra evaluation --extra gpu --no-editable \
    && groupadd --gid 10001 infergrid \
    && useradd --uid 10001 --gid infergrid --no-create-home infergrid \
    && mkdir /state /artifacts && chown infergrid:infergrid /state /artifacts
USER 10001:10001
EXPOSE 8080 50051
ENTRYPOINT ["infergrid"]
CMD ["serve", "--db", "/state/infergrid.db", "--artifacts", "/artifacts", "--host", "0.0.0.0"]
