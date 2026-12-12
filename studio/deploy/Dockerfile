# Studio runtime image, built FROM the pinned CLI image.
#
# - science service (`studio-preview`): every Studio scientific function and the
#   CLI runtime probes run here, against the CLI installed in this image;
# - api / scheduler: orchestration only (they never import the scientific code);
# - worker: launches each CLI job as `docker run <CLI image>` through the
#   mounted docker socket; it never executes the CLI in its own process tree.
ARG CLI_IMAGE
FROM ${CLI_IMAGE}
USER 0:0

# Verify candidate routing without requiring a GPU on the builder.
RUN env -u WINDING_SLIM_BACKEND /opt/winding-field/bin/python -I -c "from winding_field.flattening import slim_cuda; from winding_field.flattening.flatboi import native_slim_recipe; assert native_slim_recipe() == slim_cuda.RECIPE == 'cuda-resident-fp64-v1'"

# Static docker client for the worker (verified by checksum; no daemon in this image).
ARG DOCKER_CLI_VERSION=27.3.1
ARG DOCKER_CLI_SHA256=9b4f6fe406e50f9085ee474c451e2bb5adb119a03591f467922d3b4e2ddf31d3
RUN /opt/winding-field/bin/python -c "import hashlib,io,os,tarfile,urllib.request; v=os.environ['DOCKER_CLI_VERSION']; raw=urllib.request.urlopen(f'https://download.docker.com/linux/static/stable/x86_64/docker-{v}.tgz', timeout=300).read(); assert hashlib.sha256(raw).hexdigest()==os.environ['DOCKER_CLI_SHA256'], 'docker CLI checksum mismatch'; member=tarfile.open(fileobj=io.BytesIO(raw)).extractfile('docker/docker'); open('/usr/local/bin/docker','wb').write(member.read()); os.chmod('/usr/local/bin/docker',0o755)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/studio/bin:$PATH \
    STUDIO_CONTRACT_PATH=/app/cli-contract.snapshot.json \
    WINDING_FIELD_CLI_BIN=/opt/winding-field/bin/winding-field \
    WINDING_FIELD_CLI_PYTHON=/opt/winding-field/bin/python \
    WINDING_SLIM_BACKEND=cuda

WORKDIR /app

COPY pyproject.toml alembic.ini ./
COPY packages ./packages
COPY services ./services
COPY migrations ./migrations
COPY deploy/candidate/ ./
RUN /opt/winding-field/bin/python -I -c "import json, pathlib; lock=json.loads(pathlib.Path('runtime.lock.json').read_bytes()); science=json.loads(pathlib.Path('/opt/runtime-provenance/science.json').read_bytes()); assert all(lock[name][key]==science[name][key] for name in ('cli','core') for key in ('source_tree','version','sha256')) and lock['revision']==science['revision']"

RUN uv venv --python /opt/winding-field/bin/python /opt/studio \
    && uv pip install --python /opt/studio/bin/python . \
    && rm -rf /app/build /app/winding_field_studio.egg-info \
    && mkdir -p /data \
    && chown 10001:10001 /data

USER 10001:10001

ENV STUDIO_DATA_ROOT=/data

VOLUME ["/data"]
EXPOSE 8000
ENTRYPOINT []
CMD ["studio-api"]
