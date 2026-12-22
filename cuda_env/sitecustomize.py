import os
import sysconfig
from pathlib import Path


def _configure_venv_cuda():
    cuda_home = Path(sysconfig.get_path("purelib")) / "nvidia" / "cu13"
    nvcc = cuda_home / "bin" / "nvcc"
    if not nvcc.exists():
        return

    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)

    bin_dir = str(cuda_home / "bin")
    path = os.environ.get("PATH", "")
    parts = path.split(os.pathsep) if path else []
    if bin_dir not in parts:
        os.environ["PATH"] = bin_dir + (os.pathsep + path if path else "")

    lib_dir = cuda_home / "lib"
    lib64_dir = cuda_home / "lib64"
    if lib_dir.is_dir() and not lib64_dir.exists():
        try:
            lib64_dir.symlink_to("lib")
        except OSError:
            pass

    include_dir = str(cuda_home / "include")
    for key in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        current = os.environ.get(key, "")
        entries = current.split(os.pathsep) if current else []
        if include_dir not in entries:
            os.environ[key] = include_dir + (os.pathsep + current if current else "")

    library_path = str(lib_dir if lib_dir.is_dir() else lib64_dir)
    for key in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        current = os.environ.get(key, "")
        entries = current.split(os.pathsep) if current else []
        if library_path not in entries:
            os.environ[key] = library_path + (os.pathsep + current if current else "")


_configure_venv_cuda()
