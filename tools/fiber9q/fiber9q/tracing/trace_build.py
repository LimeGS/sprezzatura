"""Build the native ridge benchmark without installing or linking Python."""

import os
import re
import shutil
import site
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]
SOURCES = (
    "tools/fiber9q/native/trace_main.cpp",
    "tools/fiber9q/native/trace_models.cpp",
    "tools/fiber9q/native/trace_metrics.cpp",
    "engine/src/workflow/ridge.cpp",
    "engine/src/workflow/json.cpp",
    "engine/src/nn/cpu.cpp",
    "engine/src/nn/profile.cpp",
    "engine/src/nn/pth.cpp",
    "engine/src/nn/qual.cpp",
)


def _wheels():
    return [
        Path(p) / "nvidia"
        for p in (*site.getsitepackages(), site.getusersitepackages())
    ]


def _nvcc():
    for key in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"):
        if os.environ.get(key):
            path = shutil.which(str(Path(os.environ[key]) / "bin/nvcc"))
            if path:
                return Path(path)
    path = shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc")
    if path:
        return Path(path)
    for nvidia in _wheels():
        compiler = shutil.which(str(nvidia / "cu13/bin/nvcc"))
        if compiler:
            return Path(compiler)
    return None


def _libraries(roots, major):
    """Find headers and versioned shared libraries in toolkits or NVIDIA wheels."""
    inc = []
    libs = []
    for label, header, names, abi in (
        ("CUDA runtime", "cuda_runtime.h", ["cudart"], major),
        ("cuBLAS", "cublas_v2.h", ["cublas", "cublasLt"], major),
        ("cuDNN 9", "cudnn.h", ["cudnn"], 9),
    ):
        for root in roots:
            include = root / "include"
            if not (include / header).is_file():
                # Debian packages can install cuDNN headers under multiarch.
                include = include / "x86_64-linux-gnu"
                if not (include / header).is_file():
                    continue
            for lib in ("lib64", "lib", "lib/x86_64-linux-gnu"):
                group = [root / lib / f"lib{name}.so.{abi}" for name in names]
                if all(f.is_file() for f in group):
                    libs.extend(group)
                    inc.append(include)
                    if (include / "cccl").is_dir():
                        inc.append(include / "cccl")
                    break
            else:
                continue
            break
        else:
            raise RuntimeError(
                f"Missing {label} headers or libraries for CUDA {major}. "
                "Check CUDA_HOME, CUDNN_ROOT and NVIDIA wheel versions."
            )
    return list(dict.fromkeys(inc)), libs


def _cuda(nvcc, arch):
    version = subprocess.check_output([nvcc, "--version"], text=True)
    match = re.search(r"release (\d+)\.(\d+)", version)
    if not match or int(match[1]) < 12:
        raise RuntimeError("A CUDA 12 or newer nvcc is required")
    major = int(match[1])
    if arch >= 100 and (major, int(match[2])) < (12, 8):
        raise RuntimeError(
            "Blackwell requires nvcc 12.8 or newer. Set CUDA_HOME to a compatible toolkit."
        )
    roots = []
    if os.environ.get("CUDNN_ROOT"):
        roots.append(Path(os.environ["CUDNN_ROOT"]))
    for path in (nvcc, nvcc.resolve()):
        base = path.parent.parent
        roots.extend((base, base / "targets/x86_64-linux", base / "cudnn"))
    for base in _wheels():
        roots.extend(
            base / name for name in ("cudnn", f"cu{major}", "cublas", "cuda_runtime")
        )
    roots.extend((Path("/usr/local/cuda"), Path("/usr")))
    return _libraries(roots, major)


def build(folder: Path, cuda: bool, arch: int = 120) -> Path:
    """Build for one SM. A failed CUDA build never substitutes the CPU worker."""
    nvcc = _nvcc() if cuda else None
    if cuda and not nvcc:
        raise RuntimeError(
            "CUDA benchmark requires nvcc. Set CUDA_HOME to the toolkit."
        )
    if cuda and (type(arch) is not int or not 80 <= arch <= 999):
        raise ValueError("Expected a BF16-capable CUDA architecture such as 120")
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("Install g++ with C++20 support and libssl-dev")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    flags = [
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        "-Iengine/include",
        "-Iengine/src/nn",
        "-Iengine/src/workflow",
        "-Itools/fiber9q/native",
    ]
    host = [
        "-pthread",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-ffunction-sections",
        "-fdata-sections",
    ]
    libs = []
    with TemporaryDirectory(prefix="trace-build-", dir=folder) as temp:
        work = Path(temp)
        jobs = []
        if cuda:
            inc, libs = _cuda(nvcc, arch)
            flags += ["-DWF_NN_CUDA", *(f"-I{p}" for p in inc)]
            for src in (
                "engine/src/nn/cuda.cu",
                "tools/fiber9q/native/trace_gather.cu",
            ):
                jobs.append(
                    [
                        nvcc,
                        *flags,
                        "-ccbin",
                        compiler,
                        f"-arch=sm_{arch}",
                        "-Xcompiler=" + ",".join(host),
                        "-c",
                        src,
                        "-o",
                        work / (Path(src).stem + ".o"),
                    ]
                )
        for i, src in enumerate(SOURCES):
            jobs.append([compiler, *flags, *host, "-c", src, "-o", work / f"{i}.o"])

        def compile_one(cmd):
            subprocess.run(cmd, cwd=ROOT, check=True)
            return cmd[-1]

        # Limit compiler memory when hosted notebooks expose many CPU cores.
        with ThreadPoolExecutor(max_workers=2) as pool:
            objects = list(pool.map(compile_one, jobs))
        # cuDNN loads components at runtime. Include transitive wheel paths.
        rpath = [f"-Wl,-rpath,{d}" for d in dict.fromkeys(p.parent for p in libs)]
        exe = work / ("trace-cuda" if cuda else "trace-cpu")
        subprocess.run(
            [
                compiler,
                "-Wl,--gc-sections",
                "-Wl,--disable-new-dtags",
                *rpath,
                *objects,
                *libs,
                "-lcrypto",
                "-pthread",
                "-o",
                exe,
            ],
            cwd=ROOT,
            check=True,
        )
        return exe.replace(folder / exe.name)


def colab_toolkit(cache: Path, arch: int, torch_cuda: str) -> str:
    """Prefer the matching toolkit. Keep the optional CUDA 13 build entirely local."""
    import sys

    major = int(torch_cuda.split(".")[0])
    home = cache / "toolkit-13.1" / "nvidia"
    candidates = [
        _nvcc(),
        Path(f"/usr/local/cuda-{torch_cuda}/bin/nvcc"),
        *(root / "cu13/bin/nvcc" for root in _wheels()),
        home / "cu13/bin/nvcc",
    ]
    for path in dict.fromkeys(candidates):
        if path is None or not path.is_file():
            continue
        version = subprocess.check_output([path, "--version"], text=True)
        if f"release {major}." not in version:
            continue
        os.environ["CUDA_HOME"] = str(path.parent.parent)
        if path == candidates[-1]:
            os.environ["CUDNN_ROOT"] = str(home / "cudnn")
        try:
            _cuda(path, arch)
        except RuntimeError:
            continue
        return version.strip().splitlines()[-1]
    if major != 13:
        raise RuntimeError(
            "No compatible CUDA toolkit. Blackwell requires nvcc >=12.8 and cuDNN 9."
        )
    print("Descargando herramientas CUDA 13.1 en la caché local de Colab…", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--target",
            str(home.parent),
            "--upgrade",
            "nvidia-cuda-nvcc==13.1.115",
            "nvidia-cuda-crt==13.1.115",
            "nvidia-cuda-runtime==13.1.80",
            "nvidia-cuda-cccl==13.1.115",
            "nvidia-nvvm==13.1.115",
            "nvidia-cublas==13.1.2.11",
            "nvidia-cudnn-cu13==9.17.1.4",
        ],
        check=True,
    )
    os.environ["CUDA_HOME"] = str(home / "cu13")
    os.environ["CUDNN_ROOT"] = str(home / "cudnn")
    path = home / "cu13/bin/nvcc"
    _cuda(path, arch)
    return (
        subprocess.check_output([path, "--version"], text=True).strip().splitlines()[-1]
    )
