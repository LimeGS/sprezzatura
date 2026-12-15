#!/usr/bin/env bash
# Linux release build. Inject faults in the test CLI only, as a regular user.
set -euo pipefail
build=$(realpath "$1")
t=$(mktemp -d /tmp/sweep-recovery-XXXXXXXX)
trap 'rm -rf -- "$t"' EXIT
"$build/engine/src/workflow/workflow_sweeps_test" --recovery-fixture "$t/input"
cli=("$build/sprezzatura" scroll solve --config "$t/input/recipe.json")

# Fail during a core update, after the initial field copy and first row.
"${CXX:-c++}" -std=c++20 -fPIC -shared -x c++ -o "$t/fault.so" - -ldl <<'CPP'
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string_view>
#include <unistd.h>
extern "C" ssize_t pwrite(int fd,const void* data,size_t n,off_t offset) {
    static const auto next=reinterpret_cast<decltype(&pwrite)>(dlsym(RTLD_NEXT,"pwrite"));
    char link[64],path[4096];
    std::snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);
    const auto count=readlink(link,path,sizeof(path));
    if (count>0 && offset>128 && std::string_view(path,count).ends_with("/field.npy")) {
        const char* fault=std::getenv("SWEEP_FAULT");
        if (fault && std::string_view(fault)=="kill") std::raise(SIGKILL);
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
