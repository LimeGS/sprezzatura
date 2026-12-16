"""No driver, network access or checkpoint is needed for the build tests."""

import subprocess
from pathlib import Path

import pytest
from fiber9q.tracing import trace_build


def _file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_versioned_runtime_libraries_and_split_wheels(tmp_path):
    toolkit = tmp_path / "cuda"
    site = tmp_path / "site-packages"
    dnn = site / "nvidia/cudnn"
    blas = site / "nvidia/cu13"
    _file(toolkit / "include/cuda_runtime.h")
    _file(toolkit / "include/cccl/nv/target")
    _file(toolkit / "lib64/libcudart.so.13")
    _file(dnn / "include/cudnn.h")
    _file(dnn / "lib/libcudnn.so.9")
    _file(blas / "include/cublas_v2.h")
    _file(blas / "lib/libcublas.so.13")
    _file(blas / "lib/libcublasLt.so.13")
    inc, libs = trace_build._libraries([toolkit, dnn, blas], 13)
    assert toolkit / "include/cccl" in inc
    assert dnn / "include" in inc
    assert blas / "include" in inc
    assert {p.name for p in libs} == {
        "libcudart.so.13",
        "libcublas.so.13",
        "libcublasLt.so.13",
        "libcudnn.so.9",
    }
    with pytest.raises(RuntimeError, match="cuDNN"):
        trace_build._libraries([toolkit, blas], 13)


def test_fail_closed_when_gpu_compiler_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_build, "_nvcc", lambda: None)
    with pytest.raises(RuntimeError, match="nvcc"):
        trace_build.build(tmp_path, True)
    assert not any(tmp_path.iterdir())


def test_cpu_real_compiler_in_isolated_output(tmp_path, monkeypatch):
    root = tmp_path / "source tree"
    src = root / "main.cpp"
    _file(src).write_text("#include <iostream>\nint main(){ std::cout << 123; }\n")
    monkeypatch.setattr(trace_build, "ROOT", root)
    monkeypatch.setattr(trace_build, "SOURCES", ["main.cpp"])
    monkeypatch.setattr(trace_build, "_nvcc", lambda: pytest.fail("CPU requested"))
    binary = trace_build.build(tmp_path / "output folder", False)
    assert subprocess.check_output([binary]) == b"123"
    assert binary.is_absolute()


def test_blackwell_requires_modern_toolkit(monkeypatch):
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "release 12.6, V12.6.0"
    )
    with pytest.raises(RuntimeError, match="Blackwell"):
        trace_build._cuda(Path("/usr/local/cuda/bin/nvcc"), 120)


def test_cu13_wheel_layout(monkeypatch, tmp_path):
    nvcc = _file(tmp_path / "cu13/bin/nvcc")
    nvcc.chmod(0o755)
    for key in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT", "CUDNN_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(trace_build, "_wheels", lambda: [tmp_path])
    monkeypatch.setattr(
        trace_build.shutil,
        "which",
        lambda path: str(nvcc) if path == str(nvcc) else None,
    )
    assert trace_build._nvcc() == nvcc
    for name in ("cuda_runtime.h", "cublas_v2.h"):
        _file(tmp_path / "cu13/include" / name)
    for name in ("cudart", "cublas", "cublasLt"):
        _file(tmp_path / "cu13/lib" / f"lib{name}.so.13")
    _file(tmp_path / "cudnn/include/cudnn.h")
    _file(tmp_path / "cudnn/lib/libcudnn.so.9")
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "release 13.0, V13.0.1"
    )
    inc, libs = trace_build._cuda(nvcc, 120)
    assert len(inc) == 2
    assert len(libs) == 4 and all(f.is_relative_to(tmp_path) for f in libs)


def test_colab_cached_fallback_over_stale_nvcc(tmp_path, monkeypatch):
    cached = tmp_path / "toolkit-13.1/nvidia"
    nvcc = _file(cached / "cu13/bin/nvcc")
    stale = _file(tmp_path / "other/nvcc")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "other"))
    monkeypatch.setenv("CUDNN_ROOT", "")
    monkeypatch.setattr(trace_build, "_wheels", list)
    monkeypatch.setattr(trace_build, "_nvcc", lambda: stale)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, text: (
            "release 13.1, V13.1.115" if cmd[0] == nvcc else "release 12.5, V12.5"
        ),
    )
    monkeypatch.setattr(trace_build, "_cuda", lambda path, arch: ([], []))
    assert trace_build.colab_toolkit(tmp_path, 120, "13.0").endswith("V13.1.115")
    assert trace_build.os.environ["CUDNN_ROOT"] == str(cached / "cudnn")
    assert trace_build.os.environ["CUDA_HOME"] == str(cached / "cu13")
