# BuildKit mounts the checkout read-only. Source and requirements are bound to the candidate lock.
ARG CLI_IMAGE
FROM ghcr.io/astral-sh/uv:0.9.17@sha256:5cb6b54d2bc3fe2eb9a8483db958a0b9eebf9edff68adedb369df8e7b98711a2 AS uv
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS base
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STUDIO_DATA_ROOT=/data \
    STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json PATH=/opt/studio/bin:$PATH
COPY deploy/candidate/ ./
RUN uv venv --python /usr/local/bin/python /opt/studio && mkdir /data && chown 10001:10001 /data

FROM base AS control
COPY alembic.ini ./
COPY migrations ./migrations
RUN --mount=type=bind,target=/src \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py check control && \
    uv pip install --python /opt/studio/bin/python --no-cache --require-hashes --only-binary :all: -r control.txt && \
    uv pip check --python /opt/studio/bin/python && \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py install control
RUN python -I -c "import studio_api.main, studio_scheduler.main"
USER 10001:10001
EXPOSE 8000
CMD ["studio-api"]

FROM base AS worker
RUN --mount=type=bind,target=/src \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py check worker && \
    uv pip install --python /opt/studio/bin/python --no-cache --require-hashes --only-binary :all: -r worker.txt && \
    uv pip check --python /opt/studio/bin/python && \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py install worker
# Static docker client for the worker (verified by checksum; no daemon in this image).
ARG DOCKER_CLI_VERSION=27.3.1
ARG DOCKER_CLI_SHA256=9b4f6fe406e50f9085ee474c451e2bb5adb119a03591f467922d3b4e2ddf31d3
RUN python -c "import hashlib,io,os,tarfile,urllib.request; v=os.environ['DOCKER_CLI_VERSION']; raw=urllib.request.urlopen(f'https://download.docker.com/linux/static/stable/x86_64/docker-{v}.tgz', timeout=300).read(); assert hashlib.sha256(raw).hexdigest()==os.environ['DOCKER_CLI_SHA256'], 'docker CLI checksum mismatch'; member=tarfile.open(fileobj=io.BytesIO(raw)).extractfile('docker/docker'); open('/usr/local/bin/docker','wb').write(member.read()); os.chmod('/usr/local/bin/docker',0o755)"

RUN python -I -c "import studio_worker.main" && docker --version
USER 10001:10001
CMD ["studio-worker"]

FROM ${CLI_IMAGE} AS preview
USER 0:0
# Verify candidate routing without requiring a GPU on the builder.
RUN env -u WINDING_SLIM_BACKEND /opt/winding-field/bin/python -I -c "from winding_field.flattening import slim_cuda; from winding_field.flattening.flatboi import native_slim_recipe; assert native_slim_recipe() == slim_cuda.RECIPE == 'cuda-resident-fp64-v1'"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/studio/bin:$PATH \
    STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json \
    WINDING_FIELD_CLI_BIN=/opt/winding-field/bin/winding-field \
    WINDING_FIELD_CLI_PYTHON=/opt/winding-field/bin/python \
    WINDING_SLIM_BACKEND=cuda

WORKDIR /app

COPY deploy/candidate/ ./
RUN --network=none --mount=type=bind,target=/src \
    /opt/winding-field/bin/python -I /src/packages/contracts/studio_contracts/preview_identity.py \
    runtime.lock.json /opt/runtime-provenance/science.json

RUN uv venv --python /opt/winding-field/bin/python /opt/studio
RUN --mount=type=bind,target=/src \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py check preview && \
    uv pip install --python /opt/studio/bin/python --no-cache --require-hashes --only-binary :all: -r preview.txt && \
    uv pip check --python /opt/studio/bin/python && \
    /opt/studio/bin/python -I /src/packages/contracts/studio_contracts/profiles.py install preview
RUN python -I -c "import studio_preview.main"
USER 10001:10001
ENV STUDIO_DATA_ROOT=/data
EXPOSE 8010
ENTRYPOINT []
CMD ["studio-preview"]
