"""Linux SDK-055 check: terminate on connect, including in child processes."""

import ctypes as ct
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path


def isolate():
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    lib.seccomp_load.argtypes = [ct.c_void_p]
    lib.seccomp_release.argtypes = [ct.c_void_p]
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("cannot initialize seccomp")
    try:
        for name in (b"connect", b"socket"):
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add(context, 0x80000000, number, 0):
                raise RuntimeError(f"cannot deny {name!r}")
        if lib.seccomp_load(context):
            raise RuntimeError("cannot install offline filter")
    finally:
        lib.seccomp_release(context)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    script = (
        Path(__file__).resolve().parents[1] / "integration/native_inference_chain.py"
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    isolate()
    probe = subprocess.run(
        [sys.executable, "-IS", "-c", "import socket; socket.socket()"], check=False
    )
    if probe.returncode != -signal.SIGSYS:
        raise RuntimeError("network guard did not stop the probe")
    os.execv(sys.executable, [sys.executable, "-IS", str(script), str(binary)])
