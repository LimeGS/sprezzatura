#!/usr/bin/env bash
# Build an indexed source release with a native GCC toolchain and no Python.
# The host supplies trusted executables, shared libraries and headers.
set -euo pipefail
unset DESTDIR TAR_OPTIONS GZIP LD_LIBRARY_PATH LD_PRELOAD
export LC_ALL=C
umask 077
fail() { echo "test-cpp-isolated: $*" >&2; exit 1; }
usage() {
    echo 'Usage: bash tools/ci/test-cpp-isolated.sh --output NEW_DIR [--jobs N] [--configure-only]'
}

jobs=2
output=
configure_only=0
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --output) [[ $# -ge 2 && -z $output ]] || fail "expected one output"
                  output=$2; shift 2 ;;
        --jobs) jobs=${2:?expected job count}; shift 2 ;;
        --configure-only) configure_only=1; shift ;;
        *) usage >&2; fail "unknown option $1" ;;
    esac
done
[[ -n "$output" && "$output" != -* ]] || fail "expected an output path"
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "invalid job count"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail "requires x86-64 Linux"
cmake=$(realpath -e -- "${CMAKE:-$(command -v cmake)}")
ctest="$(dirname "$cmake")/ctest"
for tool in "$cmake" "$ctest"; do
    [[ -x "$tool" && $(head -c 4 "$tool") == $'\177ELF' ]] || fail "set CMAKE to a native ELF cmake with sibling ctest"
done
version=$("$cmake" --version | awk 'NR==1 {split($3,v,"."); print v[1]"."v[2]}')
share="$(dirname "$(dirname "$cmake")")/share/cmake-$version"
[[ -d "$share/Modules" ]] || fail "missing CMake modules in $share"
command -v bwrap >/dev/null || fail "install bubblewrap"
network=(--unshare-net)
if [[ ${WF_ALLOW_HOST_NETWORK:-0} == 1 ]]; then
    echo "Using host network namespace. The build still has WF_CURL=OFF." >&2
    network=()
fi
root=$(cd "$(dirname "$0")/../.." && pwd -P)
mkdir -- "$output"
output=$(realpath -e -- "$output")
bash "$root/tools/packaging/package-cpp.sh" --output "$output/source"
(cd "$output/source" && sha256sum -c SHA256SUMS)
tar -xzf "$output/source/sprezzatura-cpp-source.tar.gz" -C "$output"
source_dir="$output/sprezzatura-cpp-source"
[[ -f "$source_dir/tests/scripts/native-isolation.sh" ]] || fail "stage the isolation test in Git first"

# Populate a temporary system tree from an explicit list of host tools.
# ldd only examines trusted system files. It never inspects the candidate.
system=$(mktemp -d "$output/system.XXXXXXXX")
trap 'rm -rf -- "$system"' EXIT
arch=x86_64-linux-gnu
lib="/usr/lib/$arch"
bin="$system/usr/bin"
libs="$system$lib"
mkdir -p "$bin" "$libs" "$system/usr/lib/gcc" "$output/build"
for name in bash sh env make g++ gcc ar ranlib ld as nm strip objdump objcopy \
            uname awk sed grep cat head dd tail seq wc tr yes sha256sum sort uniq \
            cut od stat find xargs cp mv mkdir mktemp rm rmdir touch chmod readlink \
            ln sleep expr realpath du diff cmp dirname basename tee paste timeout \
            ls sync df nproc id base64 flock truncate mkfifo; do
    cp -L "/usr/bin/$name" "$bin/$name"
done
ln -s g++ "$bin/c++"
ln -s gcc "$bin/cc"
for name in liblapack.so.3 libblas.so.3 libsqlite3.so.0 libzstd.so.1 libblosc.so.1 \
            libz.so.1 libcrypto.so.3 libssl.so.3 libstdc++.so.6 libc.so.6 libm.so.6 \
            libmvec.so.1 libgcc_s.so.1; do
    cp -L "$lib/$name" "$libs/$name"
done
cp -L "$lib"/*crt*.o "$lib"/{libpthread.a,libdl.a,libc_nonshared.a,libc.so,libm.so} "$libs/"
cp -L /lib64/ld-linux-x86-64.so.2 "$libs/"
for name in crypto ssl z stdc++ mvec; do
    case "$name" in
        crypto|ssl) major=3 ;;
        stdc++) major=6 ;;
        *) major=1 ;;
    esac
    ln -s "lib$name.so.$major" "$libs/lib$name.so"
done
if [[ -d /usr/lib/linux/uapi ]]; then
    mkdir "$system/usr/lib/linux"
    cp -a /usr/lib/linux/uapi "$system/usr/lib/linux/"
fi
{
    for exe in "$bin"/* "$cmake" "$ctest" "$libs"/*.so.*; do
        ldd "$exe"
    done
    for tool in cc1plus collect2; do
        ldd "$(/usr/bin/g++ -print-prog-name="$tool")"
    done
    ldd "$(/usr/bin/g++ -print-file-name=liblto_plugin.so)"
} | awk '/=> \// {print $3}' | sort -u > "$system/dependencies"
while IFS= read -r library; do
    cp -L "$library" "$libs/$(basename "$library")"
done < "$system/dependencies"

extra=()
if [[ -d /usr/libexec/gcc ]]; then extra=(--ro-bind /usr/libexec/gcc /usr/libexec/gcc); fi
# No inherited search paths, wrappers, home directory or checkout in the namespace.
bwrap --die-with-parent --clearenv --unshare-pid --new-session "${network[@]}" \
    --proc /proc --dev /dev --tmpfs /tmp --dir /etc --dir /var \
    --setenv PATH /opt/cmake/bin:/usr/bin --setenv HOME /tmp --setenv LC_ALL C \
    --ro-bind "$bin" /usr/bin --symlink usr/bin /bin --ro-bind "$system/usr/lib" /usr/lib \
    --ro-bind /usr/lib/gcc /usr/lib/gcc --symlink usr/lib /lib --symlink /lib/$arch /lib64 \
    --ro-bind /usr/include /usr/include "${extra[@]}" \
    --ro-bind "$cmake" /opt/cmake/bin/cmake --ro-bind "$ctest" /opt/cmake/bin/ctest \
    --ro-bind "$share" "/opt/cmake/share/cmake-$version" \
    --ro-bind "$source_dir" /src --bind "$output/build" /build --chdir /build \
    -- /bin/bash -seu -o pipefail -- "$jobs" "$configure_only" <<'ISOLATED' 2>&1 | tee "$output/test.log"
if command -v python || command -v python3; then exit 1; fi
audit_files() {
    bad=$(find "$@" \( -iname '*.py' -o -iname '*.pyc' -o -iname '*.ipynb' \
        -o -iname 'libpython*' -o -name python -o -name python3 -o -name 'python3.[0-9]*' \) \
        ! -type d -print -quit)
    [[ -z $bad ]] || { echo "Unexpected Python dependency $bad"; exit 1; }
}
audit_files /src /opt /usr
cmake --version
c++ --version
cmake -S /src -B /build -DWF_WORKFLOW=ON -DWF_CT=ON -DWF_CURL=OFF \
      -DWF_CUDA=OFF -DWF_CUDSS=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
if (( $2 )); then echo "Configured only. No build or test evidence."; exit 0; fi
cmake --build /build --parallel "$1"
ctest --test-dir /build --output-on-failure --no-tests=error -j "$1"
for component in cpp cpp-sdk; do
    cmake --install /build --prefix /build/dist --component "$component"
done
audit_files /build/dist
exe=/build/dist/bin/sprezzatura
/lib64/ld-linux-x86-64.so.2 --list "$exe"
sha256sum "$exe"
/bin/bash /src/tests/scripts/native-isolation.sh "$exe" /build
ISOLATED
if (( !configure_only )); then
    sha256sum "$output/build/dist/bin/sprezzatura" > "$output/binary.sha256"
    echo "Passed isolated build, CTest and installed CLI verification"
fi
