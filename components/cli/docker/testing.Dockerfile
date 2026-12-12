# Test tooling is a derivative image; production runtime dependencies stay locked.
ARG IMAGE=winding-field:cpu
FROM ${IMAGE}
USER root
RUN retry() { n=1; until "$@"; do [ "$n" -lt 8 ] || return 1; echo "retry $n: $*" >&2; sleep $((n * 30)); n=$((n + 1)); done; } && \
    retry apt-get update -o APT::Update::Error-Mode=any && \
    retry apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/* && \
    uv pip install --python /opt/winding-field/bin/python pytest==8.4.2 pytest-xdist==3.8.0 build==1.2.2.post1 wheel==0.45.1 packaging==25.0 && \
    mkdir /src && \
    ln -s /opt/winding-field/lib/python3.12/site-packages/winding_field /src/winding_field
# The CPU compatibility suite explicitly runs historical Flatboi offline.
# Its complete pinned runtime belongs only to this derivative image.
RUN WINDING_FLATBOI_CACHE=/opt/reference-flatboi python -c \
    'from winding_field.flattening.flatboi import provision; from pathlib import Path; Path("/opt/vc3d").symlink_to(provision().parent)'
USER 10001:10001
ENTRYPOINT ["python", "-m", "pytest"]
