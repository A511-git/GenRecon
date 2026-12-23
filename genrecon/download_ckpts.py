"""Download the published GenRecon checkpoints."""

from __future__ import annotations

import argparse
import http.cookiejar
import re
import urllib.parse
import urllib.request
from pathlib import Path

CHECKPOINT_DRIVE_IDS = {
    "sparse_structure.pt": "1Pw_XdwMtFuozJuheUCZom_h4-Qz-1Sp9",
    "shape_slat.pt": "1TNoa_eOjGzcnXjYElUPk0m28ajWhSfz6",
    "texture_slat.pt": "1u0seWUtGn83SuGALexvGopRSIqYBUDti",
}

CHECKPOINT_FALLBACK_URLS = {
    "sparse_structure.pt": "https://kaldir.vc.cit.tum.de/genrecon/sparse_structure.pt",
    "shape_slat.pt": "https://kaldir.vc.cit.tum.de/genrecon/shape_slat.pt",
    "texture_slat.pt": "https://kaldir.vc.cit.tum.de/genrecon/texture_slat.pt",
}

# Kept for callers that still import the original mapping.
CHECKPOINT_URLS = CHECKPOINT_FALLBACK_URLS

DEFAULT_CKPT_DIR = Path("ckpts")
_DRIVE_CONFIRM_RE = re.compile(r"confirm=([0-9A-Za-z_]+)")
_MIN_CKPT_BYTES = 1_000_000


def _opener() -> urllib.request.OpenerDirector:
    cookie_jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))


def _stream_response(response, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    with tmp_path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(dest)


def _looks_like_html(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(256).lstrip().lower()
    return head.startswith(b"<!doctype") or head.startswith(b"<html")


def _is_valid_checkpoint(path: Path) -> bool:
    return path.exists() and path.stat().st_size >= _MIN_CKPT_BYTES and not _looks_like_html(path)


def download_file(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as response:
        _stream_response(response, dest)
    if not _is_valid_checkpoint(dest):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Download did not produce a checkpoint file: {url}")


def _drive_confirm_token(response, html: str) -> str:
    for cookie in response.headers.get_all("Set-Cookie") or []:
        if "download_warning" in cookie:
            match = re.search(r"download_warning[^=]*=([^;]+)", cookie)
            if match:
                return match.group(1)
    match = _DRIVE_CONFIRM_RE.search(html)
    if match:
        return match.group(1)
    return "t"


def download_google_drive(file_id: str, dest: Path) -> None:
    print(f"Downloading Google Drive {file_id} -> {dest}")
    opener = _opener()
    query = urllib.parse.urlencode({"id": file_id, "export": "download"})
    first_url = f"https://drive.google.com/uc?{query}"
    with opener.open(first_url) as response:
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type:
            html = response.read().decode("utf-8", errors="ignore")
            token = _drive_confirm_token(response, html)
            confirm_query = urllib.parse.urlencode(
                {"id": file_id, "export": "download", "confirm": token}
            )
            confirm_url = f"https://drive.usercontent.google.com/download?{confirm_query}"
            with opener.open(confirm_url) as confirmed:
                _stream_response(confirmed, dest)
        else:
            _stream_response(response, dest)
    if not _is_valid_checkpoint(dest):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Google Drive download did not produce a checkpoint file: {file_id}")


def download_checkpoint(filename: str, dest: Path) -> None:
    drive_id = CHECKPOINT_DRIVE_IDS[filename]
    try:
        download_google_drive(drive_id, dest)
        return
    except Exception as exc:
        print(f"Google Drive download failed for {filename}: {exc}")
        print(f"Falling back to {CHECKPOINT_FALLBACK_URLS[filename]}")
    download_file(CHECKPOINT_FALLBACK_URLS[filename], dest)


def ensure_checkpoint(path: str | Path | None, filename: str, ckpt_dir: Path = DEFAULT_CKPT_DIR) -> Path:
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")
        return resolved

    dest = ckpt_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    download_checkpoint(filename, dest)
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
    for filename in CHECKPOINT_DRIVE_IDS:
        ensure_checkpoint(None, filename, args.output_dir)


if __name__ == "__main__":
    main()
