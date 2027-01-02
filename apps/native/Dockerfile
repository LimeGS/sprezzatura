# Build from the standalone C++ source distribution.
FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      libstdc++6 libssl3 zlib1g liblapack3 libsqlite3-0 libblosc1 libzstd1 \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake g++ make libssl-dev zlib1g-dev bash coreutils diffutils \
      findutils grep mawk sed util-linux \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY engine ./engine
COPY apps/native ./apps/native
COPY tests/scripts ./tests/scripts
COPY tests/fixtures/oracle/coupled.rows ./tests/fixtures/oracle/
ARG JOBS=2
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON \
      -DWF_CT=ON -DWF_CURL=OFF \
    && cmake --build /build --parallel "$JOBS" \
    && ctest --test-dir /build --output-on-failure --no-tests=error \
    && cmake --install /build --component cpp --prefix /dist

FROM runtime AS cpu
COPY --from=build /dist/bin/sprezzatura /usr/local/bin/
COPY docs/guides/surfaces/native-spiral.md /usr/share/doc/sprezzatura/
COPY components/core/LICENSE /usr/share/doc/sprezzatura/core/
COPY engine/licenses/cli/LICENSE engine/licenses/cli/THIRD_PARTY.md /usr/share/doc/sprezzatura/cli/
COPY engine/licenses/cli/licenses /usr/share/doc/sprezzatura/cli/licenses
WORKDIR /data
USER 65534:65534
RUN ! command -v python && ! command -v python3 && sprezzatura doctor \
    && sprezzatura demo --output /tmp/scan && sprezzatura verify --output /tmp/scan/run \
    && rm -rf /tmp/scan
ENTRYPOINT ["/usr/local/bin/sprezzatura"]
CMD ["doctor"]
