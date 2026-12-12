# Build the CPU executable in both candidate variants with the snapshot toolchain.
RUN --network=none cmake -S native -B /scratch/sp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DWF_CT=ON && \
    cmake --build /scratch/sp-build --parallel 2 && \
    cmake --install /scratch/sp-build --prefix /opt/winding-field && \
    sha256sum /opt/winding-field/bin/sprezzatura-native > /opt/runtime-provenance/sprezzatura-native.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_solver.so > /opt/runtime-provenance/libwf_solver.sha256 && \
    sha256sum /opt/winding-field/lib/libwf_ct.so > /opt/runtime-provenance/libwf_ct.sha256 && \
    cp native/deploy/native/verify_native.py /opt/runtime-provenance/ && \
    rm -rf /scratch/sp-build
