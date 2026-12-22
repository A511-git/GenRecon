import os
import sysconfig
from pathlib import Path

# Colab RAM is tight; compiling several Eigen/CUDA files at once gets cc1plus killed.
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("NVCC_THREADS", "1")


def _detect_compute_cap():
    try:
        import subprocess

        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    caps = [line.strip() for line in output.splitlines() if line.strip()]
    return caps[0] if caps else None


def _configure_cuda_arch():
    compute_cap = _detect_compute_cap()
    if not compute_cap:
        return
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", compute_cap)
    os.environ.setdefault("FLASH_ATTN_CUDA_ARCHS", compute_cap.replace(".", ""))


_configure_cuda_arch()


def _prepend_env(key, value):
    current = os.environ.get(key, "")
    entries = current.split(os.pathsep) if current else []
    if value not in entries:
        os.environ[key] = value + (os.pathsep + current if current else "")


def _ensure_symlink(target, link):
    if link.exists() or link.is_symlink():
        return
    try:
        link.symlink_to(target)
    except OSError:
        pass


def _unversioned_name(filename):
    if ".so." not in filename:
        return None
    return filename.split(".so.", 1)[0] + ".so"


def _expose_unversioned_libs(lib_dir):
    if not lib_dir.is_dir():
        return
    for path in lib_dir.iterdir():
        unversioned = _unversioned_name(path.name)
        if unversioned is None:
            continue
        _ensure_symlink(path.name, lib_dir / unversioned)


def _find_libcuda():
    candidates = [
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so"),
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
        Path("/usr/lib64/libcuda.so"),
        Path("/usr/lib64/libcuda.so.1"),
        Path("/usr/local/nvidia/lib64/libcuda.so"),
        Path("/usr/local/nvidia/lib64/libcuda.so.1"),
        Path("/usr/local/cuda/lib64/stubs/libcuda.so"),
        Path("/usr/lib/x86_64-linux-gnu/stubs/libcuda.so"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _prepare_linker_libs(cuda_home):
    lib_dir = cuda_home / "lib"
    lib64_dir = cuda_home / "lib64"
    if not lib_dir.is_dir():
        return None

    _expose_unversioned_libs(lib_dir)

    if not lib64_dir.exists():
        _ensure_symlink("lib", lib64_dir)
    elif lib64_dir.is_dir() and not lib64_dir.is_symlink():
        for path in lib_dir.iterdir():
            _ensure_symlink(Path("..") / "lib" / path.name, lib64_dir / path.name)
        _expose_unversioned_libs(lib64_dir)

    libcuda = _find_libcuda()
    if libcuda is not None:
        _ensure_symlink(libcuda, lib_dir / "libcuda.so")
        if lib64_dir.exists():
            _ensure_symlink(libcuda, lib64_dir / "libcuda.so")
        _prepend_env("LIBRARY_PATH", str(libcuda.parent))
        _prepend_env("LD_LIBRARY_PATH", str(libcuda.parent))

    return lib64_dir if lib64_dir.exists() else lib_dir


def _configure_venv_cuda():
    cuda_home = Path(sysconfig.get_path("purelib")) / "nvidia" / "cu13"
    nvcc = cuda_home / "bin" / "nvcc"
    if not nvcc.exists():
        return

    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)
    _prepend_env("PATH", str(cuda_home / "bin"))

    include_dir = cuda_home / "include"
    if include_dir.is_dir():
        for key in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
            _prepend_env(key, str(include_dir))

    linker_dir = _prepare_linker_libs(cuda_home)
    lib_dir = cuda_home / "lib"
    for path in (linker_dir, lib_dir):
        if path is not None and path.exists():
            _prepend_env("LIBRARY_PATH", str(path))
            _prepend_env("LD_LIBRARY_PATH", str(path))


_configure_venv_cuda()
