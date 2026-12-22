import hashlib
import os
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# Colab RAM is tight; compiling several Eigen/CUDA files at once gets cc1plus killed.
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("NVCC_THREADS", "1")

_CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
_CUDA12_COMPONENTS = (
    (
        "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz",
        "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3",
    ),
    (
        "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
        "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
    ),
    (
        "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz",
        "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b",
    ),
)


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
        return
    except OSError:
        pass
    source = Path(target)
    try:
        if source.is_file():
            link.write_bytes(source.read_bytes())
            link.chmod(source.stat().st_mode)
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


def _expose_pip_cuda_sdk(cuda_home):
    nvidia_root = cuda_home.parent
    include_dst = cuda_home / "include"
    lib_dst = cuda_home / "lib"
    include_dst.mkdir(parents=True, exist_ok=True)
    lib_dst.mkdir(parents=True, exist_ok=True)

    for package_dir in nvidia_root.iterdir():
        if not package_dir.is_dir() or package_dir.name in {"cu11", "cu12", "cu13"}:
            continue

        include_src = package_dir / "include"
        if include_src.is_dir():
            for item in include_src.iterdir():
                if item.name == "__init__.py":
                    continue
                _ensure_symlink(item, include_dst / item.name)
            for key in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
                _prepend_env(key, str(include_src))

        lib_src = package_dir / "lib"
        if lib_src.is_dir():
            for item in lib_src.iterdir():
                if item.name == "__init__.py" or item.suffix == ".py":
                    continue
                _ensure_symlink(item, lib_dst / item.name)
            _prepend_env("LIBRARY_PATH", str(lib_src))
            _prepend_env("LD_LIBRARY_PATH", str(lib_src))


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


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _merge_tree(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            source = Path(root) / name
            target = target_dir / name
            if source.is_symlink():
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(os.readlink(source))
            else:
                target.write_bytes(source.read_bytes())
                target.chmod(source.stat().st_mode)


def _download_cuda12_toolkit(cuda_home):
    nvcc = cuda_home / "bin" / "nvcc"
    if nvcc.exists():
        return True
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        return False

    cuda_home.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for relative_path, expected_hash in _CUDA12_COMPONENTS:
                archive = tmp_path / Path(relative_path).name
                urllib.request.urlretrieve(_CUDA_REDIST + relative_path, archive)
                if _sha256(archive) != expected_hash:
                    raise RuntimeError(f"CUDA redistributable hash mismatch: {archive.name}")
                extract_dir = tmp_path / archive.stem
                extract_dir.mkdir()
                with tarfile.open(archive) as tar:
                    tar.extractall(extract_dir)
                tops = [path for path in extract_dir.iterdir()]
                if len(tops) != 1:
                    raise RuntimeError(f"Unexpected CUDA archive layout: {archive.name}")
                _merge_tree(tops[0], cuda_home)
    except Exception:
        return False
    return nvcc.exists()


def _configure_cuda_home(cuda_home):
    nvcc = cuda_home / "bin" / "nvcc"
    if not nvcc.exists():
        return False

    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)
    _prepend_env("PATH", str(cuda_home / "bin"))

    if cuda_home.name in {"cu12", "cu13"}:
        _expose_pip_cuda_sdk(cuda_home)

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
    return True


def _configure_venv_cuda():
    site_packages = Path(sysconfig.get_path("purelib"))
    cuda12_home = site_packages / "nvidia" / "cu12"
    if _download_cuda12_toolkit(cuda12_home) and _configure_cuda_home(cuda12_home):
        return

    cuda13_home = site_packages / "nvidia" / "cu13"
    if _configure_cuda_home(cuda13_home):
        return

    for candidate in (Path("/usr/local/cuda"), Path("/usr/local/cuda-12.8"), Path("/usr/local/cuda-12")):
        if _configure_cuda_home(candidate):
            return


_configure_venv_cuda()
