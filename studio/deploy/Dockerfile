# Build from the same checkout as the API. The worker requires no Python or Docker client.
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS python-runtime
FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS debian
COPY --from=python-runtime /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
FROM debian AS engine-build
RUN --mount=type=secret,id=ca,mode=0444,target=/etc/ssl/certs/ca-certificates.crt apt-get update && apt-get install -y --no-install-recommends cmake g++ make libssl-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=engine_src CMakeLists.txt ./
COPY --from=engine_src engine ./engine
COPY --from=engine_src apps/native ./apps/native
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DWF_WORKFLOW=ON -DWF_CT=ON -DWF_CURL=OFF && \
    cmake --build /build --target sprezzatura sprezzatura-mesh --parallel 3 && \
    sha256sum /build/sprezzatura | cut -d' ' -f1 > /build/engine.sha256

FROM debian AS worker
RUN --mount=type=secret,id=ca,mode=0444,target=/etc/ssl/certs/ca-certificates.crt apt-get update && apt-get install -y --no-install-recommends libssl3 zlib1g liblapack3 libsqlite3-0 libblosc1 libzstd1 && rm -rf /var/lib/apt/lists/*
COPY --from=engine-build /build/sprezzatura /build/sprezzatura-mesh /usr/local/bin/
COPY --from=engine-build /build/engine.sha256 /usr/share/doc/sprezzatura/engine.sha256
COPY --from=engine-build /src/engine/licenses /usr/share/doc/sprezzatura/licenses
USER 10001:10001
ENTRYPOINT ["/bin/sh","-ec"]
CMD ["umask 077 && mkdir -p \"$STUDIO_DATA_ROOT/engine\" && exec /usr/local/bin/sprezzatura worker --root \"$STUDIO_DATA_ROOT/engine\" --queue pending"]

FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
FROM python-runtime AS base
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_SYSTEM_CERTS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STUDIO_DATA_ROOT=/data \
    STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json PATH=/opt/studio/bin:$PATH
COPY --from=engine-build /build/engine.sha256 /app/engine.sha256
COPY --chmod=0555 deploy/engine-entrypoint.sh /app/
RUN uv venv --python /usr/local/bin/python /opt/studio && mkdir /data && chown 10001:10001 /data
RUN --mount=type=bind,target=/repo/studio --mount=type=bind,from=engine_src,source=python/sprezzatura,target=/repo/python/sprezzatura \
    python -I /repo/studio/packages/contracts/studio_contracts/profiles.py export control
ENTRYPOINT ["/bin/sh","/app/engine-entrypoint.sh"]

FROM base AS control
COPY --from=engine_src python/sprezzatura/src/sprezzatura /opt/studio/lib/python3.12/site-packages/sprezzatura
COPY --chmod=0444 alembic.ini cli-contract.snapshot.json ./
COPY --chmod=0555 migrations ./migrations
RUN --mount=type=secret,id=ca,mode=0444,target=/etc/ssl/certs/ca-certificates.crt --mount=type=bind,target=/src \
    uv pip install --python /opt/studio/bin/python --no-cache --require-hashes --only-binary :all: -r control.txt && \
    uv pip check --python /opt/studio/bin/python && \
    python -I /src/packages/contracts/studio_contracts/profiles.py deploy control
USER 10001:10001
RUN /bin/sh /app/engine-entrypoint.sh python -I -c "import studio_api.main, studio_scheduler.main"
EXPOSE 8000
CMD ["studio-api"]

FROM base AS preview
RUN --mount=type=secret,id=ca,mode=0444,target=/etc/ssl/certs/ca-certificates.crt --mount=type=bind,target=/src \
    uv pip install --python /opt/studio/bin/python --no-cache --require-hashes --only-binary :all: -r preview.txt && \
    uv pip check --python /opt/studio/bin/python && \
    python -I /src/packages/contracts/studio_contracts/profiles.py deploy preview
USER 10001:10001
RUN /bin/sh /app/engine-entrypoint.sh python -I -c "import studio_preview.main"
EXPOSE 8010
CMD ["studio-preview"]
