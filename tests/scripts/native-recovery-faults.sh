#!/usr/bin/env bash
# Linux release build. Inject faults in the test CLI only, as a regular user.
set -euo pipefail
build=$(realpath "$1")
t=$(mktemp -d /tmp/sweep-recovery-XXXXXXXX)
trap 'rm -rf -- "$t"' EXIT
"$build/engine/tests/workflow_sweeps_test" --recovery-fixture "$t/input"
cli=("$build/sprezzatura" scroll solve --config "$t/input/recipe.json")

# Fail during a core update, after the initial field copy and first row.
"${CXX:-c++}" -std=c++20 -fPIC -shared -x c++ -o "$t/fault.so" - -ldl <<'CPP'
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <string_view>
#include <unistd.h>
extern "C" int posix_fallocate(int fd,off_t offset,off_t length) {
    static const auto next=reinterpret_cast<decltype(&posix_fallocate)>(dlsym(RTLD_NEXT,"posix_fallocate"));
    const auto occupied=std::getenv("SWEEP_FULL_UNTIL_REMOVED");
    if (occupied && access(occupied,F_OK)==0) return ENOSPC;
    return next(fd,offset,length);
}
extern "C" ssize_t pwrite(int fd,const void* data,size_t n,off_t offset) {
    static const auto next=reinterpret_cast<decltype(&pwrite)>(dlsym(RTLD_NEXT,"pwrite"));
    char link[64],path[4096];
    std::snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);
    const auto count=readlink(link,path,sizeof(path));
    const char* fault=std::getenv("SWEEP_FAULT");
    const char* parent=std::getenv("SWEEP_SCRATCH_DIR");
    if (fault && std::string_view(fault)=="scratch-full" && count>0 && offset>0 && parent) {
        const std::string_view file(path,count);
        const auto slash=file.rfind('/');
        if (slash!=file.npos && file.substr(0,slash)==parent &&
            file.substr(slash+1).starts_with("sweep-") && file.ends_with(" (deleted)")) {
            errno=ENOSPC;
            return -1;
        }
    }
    if (fault && count>0 && offset>128 && std::string_view(path,count).ends_with("/field.npy")) {
        if (std::string_view(fault)=="kill") std::raise(SIGKILL);
        errno=ENOSPC;
        return -1;
    }
    return next(fd,data,n,offset);
}
CPP

"${cli[@]}" --output "$t/reference" --sweeps 2 >"$t/expected"
for fault in full kill; do
    root=$t/$fault
    "${cli[@]}" --output "$root" --sweeps 0 >"$t/start"
    sha256sum "$root"/sweep-0/* >"$t/hashes"
    status=0
    env -i PATH=/nonexistent LC_ALL=C LD_PRELOAD="$t/fault.so" SWEEP_FAULT="$fault" \
        "${cli[@]}" --output "$root" --sweeps 2 >"$t/log" 2>&1 || status=$?
    test "$status" -ne 0
    test ! -e "$root/sweep-1"
    if [[ $fault == kill ]]; then
        test "$status" -eq 137
        test -s "$root"/.sweep-*/field.npy
    else
        grep -E 'ENOSPC|No space left on device' "$t/log"
        if compgen -G "$root/.sweep-*" >/dev/null; then exit 1; fi
    fi
    sha256sum -c "$t/hashes"
    "${cli[@]}" --output "$root" --sweeps 2 >"$t/resumed"
    if compgen -G "$root/.sweep-*" >/dev/null; then exit 1; fi
    cmp "$t/expected" "$t/resumed"
    diff -r "$t/reference" "$root"
    echo "$fault recovery passed"
done

# A paused run cannot reserve another field while the oldest is present.
# The same reservation must succeed after applying retention at restart.
root=$t/pressure
"${cli[@]}" --output "$root" --sweeps 1 >"$t/start"
sha256sum "$root"/sweep-{0,1}/* >"$t/hashes"
pressure=(env -i PATH=/nonexistent LC_ALL=C LD_PRELOAD="$t/fault.so"
          SWEEP_FULL_UNTIL_REMOVED="$root/sweep-0/field.npy" "${cli[@]}" --output "$root" --sweeps 2)
status=0
"${pressure[@]}" >"$t/log" 2>&1 || status=$?
test "$status" -eq 1
grep -E 'ENOSPC|No space left on device' "$t/log"
sha256sum -c "$t/hashes"
test ! -e "$root/sweep-2"
"${pressure[@]}" --keep-sweeps 1 >"$t/resumed"
cmp "$t/expected" "$t/resumed"
for n in 0 1; do
    test -s "$root/sweep-$n/PRUNED"
    test ! -e "$root/sweep-$n/field.npy"
    cmp "$t/reference/sweep-$n/receipt.json" "$root/sweep-$n/receipt.json"
done
diff -r "$t/reference/sweep-2" "$root/sweep-2"
echo "retention recovery passed"

# Running out of scratch space or dying with an expanded three-page NPZ
# must preserve the checkpoint without stranding a second copy of the input.
cli=("$build/sprezzatura" scroll solve --config "$t/input/paged.json")
root=$t/paged
"${cli[@]}" --output "$t/paged-reference" --sweeps 2 >"$t/expected"
grep -q '"stencil_rows":8193' "$t/expected"
"${cli[@]}" --output "$root" --sweeps 0 >"$t/start"
sha256sum "$root"/sweep-0/* >"$t/hashes"
for fault in kill scratch-full; do
    status=0
    env -i PATH=/nonexistent LC_ALL=C LD_PRELOAD="$t/fault.so" SWEEP_FAULT="$fault" SWEEP_SCRATCH_DIR="$t" \
        "${cli[@]}" --output "$root" --sweeps 2 >"$t/log" 2>&1 || status=$?
    if [[ $fault == kill ]]; then
        test "$status" -eq 137
        test -s "$root"/.sweep-*/field.npy
    else
        test "$status" -ne 0
        grep -F 'write sweep scratch: No space left on device' "$t/log"
    fi
    test ! -e "$root/sweep-1"
    if compgen -G "$t/.constraints-*" >/dev/null || compgen -G "$t/sweep-*" >/dev/null; then
        echo "retained stencil scratch after $fault" >&2
        exit 1
    fi
    sha256sum -c "$t/hashes"
done
"${cli[@]}" --output "$root" --sweeps 2 >"$t/resumed"
cmp "$t/expected" "$t/resumed"
diff -r "$t/paged-reference" "$root"
echo "paged recovery passed"
