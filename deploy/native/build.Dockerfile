# SDK image fragment. Provide the toolchain, uv and /opt/winding-field venv first.
COPY src/ /build/native/
COPY candidate/ /build/
WORKDIR /build
ENV PATH=/opt/winding-field/bin:$PATH \
    WF_SOLVER_LIBRARY=/opt/winding-field/lib/libwf_solver.so
# The CPU image has no CUDA toolkit. The cu128 build includes Turing and newer cards.
RUN --network=none set -eu; \
    set -- -DWF_CUDA=OFF; \
    if [ "$TORCH_VARIANT" = cu128 ]; then \
        set -- -DWF_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90'; \
        export WF_CUDA_LIBRARY=/opt/winding-field/lib/libwf_cuda.so; \
    fi; \
    mkdir -p /opt/runtime-provenance && \
    cmake -S native -B /scratch/sp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DWF_CT=ON "$@" && \
    cmake --build /scratch/sp-build --parallel 2 && \
    cmake --install /scratch/sp-build --prefix /opt/winding-field && \
    sha256sum /opt/winding-field/bin/sprezzatura-native > /opt/runtime-provenance/sprezzatura-native.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_solver.so > /opt/runtime-provenance/libwf_solver.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_ct.so > /opt/runtime-provenance/libwf_ct.sha256 && \
    if [ "$TORCH_VARIANT" = cu128 ]; then \
        sha256sum /opt/winding-field/lib/libwf_cuda.so > /opt/runtime-provenance/libwf_cuda.sha256; \
    fi && \
    uv pip install --python /opt/winding-field/bin/python --offline --no-index --no-deps --require-hashes -r science.txt && \
    cp science.json science.txt verify_native.sh verify_runtime.py /opt/runtime-provenance/ && \
    /opt/winding-field/bin/python -IB /opt/runtime-provenance/verify_runtime.py /opt/runtime-provenance && \
    rm -rf /scratch/sp-build
