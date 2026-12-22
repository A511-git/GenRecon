"""Download the published GenRecon checkpoints."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

CHECKPOINT_URLS = {
    "sparse_structure.pt": "https://kaldir.vc.cit.tum.de/genrecon/sparse_structure.pt",
    "shape_slat.pt": "https://kaldir.vc.cit.tum.de/genrecon/shape_slat.pt",
    "texture_slat.pt": "https://kaldir.vc.cit.tum.de/genrecon/texture_slat.pt",
}

DEFAULT_CKPT_DIR = Path("ckpts")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dest)


def ensure_checkpoint(path: str | Path | None, filename: str, ckpt_dir: Path = DEFAULT_CKPT_DIR) -> Path:
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")
        return resolved

    dest = ckpt_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    download_file(CHECKPOINT_URLS[filename], dest)
    return dest


def ensure_default_checkpoints(
    ss_ckpt: str | None,
    shape_ckpt: str | None,
    tex_ckpt: str | None,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> tuple[Path, Path, Path]:
    return (
        ensure_checkpoint(ss_ckpt, "sparse_structure.pt", ckpt_dir),
        ensure_checkpoint(shape_ckpt, "shape_slat.pt", ckpt_dir),
        ensure_checkpoint(tex_ckpt, "texture_slat.pt", ckpt_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GenRecon pretrained checkpoints.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_CKPT_DIR)
    args = parser.parse_args()
    for filename in CHECKPOINT_URLS:
        ensure_checkpoint(None, filename, args.output_dir)


if __name__ == "__main__":
    main()
