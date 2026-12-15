# Build from the standalone C++ source distribution.
FROM debian:bookworm-slim AS runtime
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
COPY components/cli/src/winding_field/native ./components/cli/src/winding_field/native
COPY tests/native ./tests/native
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
COPY components/cli/LICENSE components/cli/THIRD_PARTY.md /usr/share/doc/sprezzatura/cli/
COPY components/cli/licenses /usr/share/doc/sprezzatura/cli/licenses
WORKDIR /data
USER 65534:65534
RUN ! command -v python && ! command -v python3 && sprezzatura doctor \
    && sprezzatura demo --output /tmp/scan && sprezzatura verify --output /tmp/scan/run \
    && rm -rf /tmp/scan
ENTRYPOINT ["/usr/local/bin/sprezzatura"]
CMD ["doctor"]
