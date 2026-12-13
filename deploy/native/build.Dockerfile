# The CPU image has no CUDA toolkit. The cu128 build includes Turing and newer cards.
RUN --network=none set -eu; \
    set -- -DWF_CUDA=OFF; \
    if [ "$TORCH_VARIANT" = cu128 ]; then \
        set -- -DWF_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90'; \
    fi; \
    cmake -S native -B /scratch/sp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DWF_CT=ON "$@" && \
    cmake --build /scratch/sp-build --parallel 2 && \
    cmake --install /scratch/sp-build --prefix /opt/winding-field && \
    sha256sum /opt/winding-field/bin/sprezzatura-native > /opt/runtime-provenance/sprezzatura-native.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_solver.so > /opt/runtime-provenance/libwf_solver.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_ct.so > /opt/runtime-provenance/libwf_ct.sha256 && \
    if [ "$TORCH_VARIANT" = cu128 ]; then \
        sha256sum /opt/winding-field/lib/libwf_cuda.so > /opt/runtime-provenance/libwf_cuda.sha256; \
    fi && \
    cp native/deploy/native/verify_native.py /opt/runtime-provenance/ && \
    rm -rf /scratch/sp-build
