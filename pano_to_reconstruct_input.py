#!/usr/bin/env python3
"""Turn one equirectangular panorama + radial depth into a reconstruct_scene input folder.

The photo is a 2:1 equirect. The .npy is metric radial distance on the same
layout (row 0 is the top). The script:

1. Splits the panorama into 6 cubemap faces at 90 deg FOV.
2. Unprojects the depth into a 3D point cloud.
3. Writes the Iphone COLMAP layout that reconstruct_scene.py expects:

    <output>/
      rgb/{front,right,back,left,up,down}.jpg
      colmap/cameras.txt
      colmap/images.txt
      colmap/points3D.txt

World frame is Z-up (reconstruct_scene chunks along Z as height). The panorama
sits at the origin. Heading 0 looks along world +Y.

Usage:
    python pano_to_reconstruct_input.py ^
        --image C:\\Users\\A-511\\Downloads\\jobdata\\zihGHBKMFc.jpg ^
        --depth C:\\Users\\A-511\\Downloads\\jobdata\\zihGHBKMFc.npy ^
        --output C:\\Users\\A-511\\Downloads\\jobdata\\zihGHBKMFc_reconstruct

Then:
    python reconstruct_scene.py --mode Iphone --path <output> --colmap_subdir colmap --output_path <out>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

FACE_ORDER = ("front", "right", "back", "left", "up", "down")

# Columns are the face camera axes in the front-face OpenCV RDF frame
# (+X right, +Y down, +Z forward). Same convention as the cubemap splitter.
LOCAL_ROTATIONS = {
    "front": np.eye(3, dtype=np.float64),
    "right": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
    "back": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "left": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
    "up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "down": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
}

# Heading 0, Y-up world: columns are right, down, forward. Front looks along -Z.
FRONT_ROTATION_YUP = np.array(
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)

# Y-up (x, y, z) -> Z-up (x, -z, y). reconstruct_scene treats Z as vertical.
YUP_TO_ZUP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def require_equirect(width: int, height: int, label: str) -> None:
    if height <= 0 or width != 2 * height:
        raise ValueError(f"{label} must be a 2:1 equirect, got {width}x{height}.")


def load_depth(path: Path) -> np.ndarray:
    depth = np.asarray(np.load(path))
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"{path.name} has shape {depth.shape}; expected a 2D equirect depth map.")
    require_equirect(depth.shape[1], depth.shape[0], path.name)
    return depth.astype(np.float64)


def bilinear_sample(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float64)
    wy = (map_y - y0).astype(np.float64)
    x0 = np.mod(x0, width)
    x1 = np.mod(x0 + 1, width)
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    if image.ndim == 2:
        top = image[y0, x0] * (1.0 - wx) + image[y0, x1] * wx
        bot = image[y1, x0] * (1.0 - wx) + image[y1, x1] * wx
        return top * (1.0 - wy) + bot * wy
    wx = wx[..., None]
    wy = wy[..., None]
    top = image[y0, x0].astype(np.float64) * (1.0 - wx) + image[y0, x1].astype(np.float64) * wx
    bot = image[y1, x0].astype(np.float64) * (1.0 - wx) + image[y1, x1].astype(np.float64) * wx
    return top * (1.0 - wy) + bot * wy


def face_maps(face: str, face_size: int, fov_deg: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Equirect lookup for one cubemap face. Pixel centers are (u+0.5, v+0.5)."""
    half = face_size / 2.0
    tan_half_fov = float(np.tan(np.deg2rad(fov_deg) / 2.0))
    cols = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half_fov
    rows = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half_fov
    grid_x, grid_y = np.meshgrid(cols, rows)
    rays = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
    pano = rays @ LOCAL_ROTATIONS[face].T
    x = pano[..., 0]
    y = pano[..., 1]
    z = pano[..., 2]
    lon = np.arctan2(x, z)
    lat_up = np.arctan2(-y, np.hypot(x, z))
    map_x = np.mod((lon / (2.0 * np.pi) + 0.5) * width, width)
    map_y = np.clip((0.5 - lat_up / np.pi) * height, 0.0, height - 1.0)
    return map_x, map_y


def rotmat_to_qvec(rotation: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (qw, qx, qy, qz) from a 3x3 rotation."""
    rxx, ryx, rzx, rxy, ryy, rzy, rxz, ryz, rzz = rotation.reshape(-1)
    k = np.array(
        [
            [rxx - ryy - rzz, 0.0, 0.0, 0.0],
            [ryx + rxy, ryy - rxx - rzz, 0.0, 0.0],
            [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0.0],
            [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz],
        ],
        dtype=np.float64,
    ) / 3.0
    eigvals, eigvecs = np.linalg.eigh(k)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def unproject_equirect(depth: np.ndarray, rgb: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Unproject radial depth into Z-up world points, with RGB from the panorama."""
    depth_s = depth[::stride, ::stride]
    height, width = depth_s.shape
    us = (np.arange(width, dtype=np.float64) + 0.5) / width
    vs = (np.arange(height, dtype=np.float64) + 0.5) / height
    uu, vv = np.meshgrid(us, vs)
    lon = (uu - 0.5) * (2.0 * np.pi)
    lat_up = (0.5 - vv) * np.pi

    # OpenCV RDF directions in the front-face frame, then heading-0 Y-up world.
    dx = np.cos(lat_up) * np.sin(lon)
    dy = -np.sin(lat_up)
    dz = np.cos(lat_up) * np.cos(lon)
    dirs_yup = np.stack([dx, -dy, -dz], axis=-1)
    dirs_zup = dirs_yup @ YUP_TO_ZUP.T

    valid = np.isfinite(depth_s) & (depth_s > 0.0)
    points = dirs_zup[valid] * depth_s[valid, None]

    pano_h, pano_w = rgb.shape[:2]
    map_x = np.mod(uu * pano_w, pano_w)
    map_y = np.clip(vv * pano_h, 0.0, pano_h - 1.0)
    colors = bilinear_sample(rgb, map_x, map_y)
    colors = np.clip(np.rint(colors[valid]), 0, 255).astype(np.uint8)
    return points, colors


def write_colmap(
    colmap_dir: Path,
    face_size: int,
    fov_deg: float,
    c2w_zup: dict[str, np.ndarray],
    points: np.ndarray,
    colors: np.ndarray,
) -> None:
    colmap_dir.mkdir(parents=True, exist_ok=True)
    focal = (face_size / 2.0) / float(np.tan(np.deg2rad(fov_deg) / 2.0))
    cx = cy = face_size / 2.0

    cameras_txt = colmap_dir / "cameras.txt"
    with cameras_txt.open("w", encoding="utf-8") as handle:
        handle.write("# Camera list with one line of data per camera:\n")
        handle.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        handle.write(f"1 PINHOLE {face_size} {face_size} {focal:.10f} {focal:.10f} {cx:.10f} {cy:.10f}\n")

    images_txt = colmap_dir / "images.txt"
    with images_txt.open("w", encoding="utf-8") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for image_id, face in enumerate(FACE_ORDER, start=1):
            w2c = np.linalg.inv(c2w_zup[face])
            qvec = rotmat_to_qvec(w2c[:3, :3])
            tvec = w2c[:3, 3]
            handle.write(
                f"{image_id} {qvec[0]:.10f} {qvec[1]:.10f} {qvec[2]:.10f} {qvec[3]:.10f} "
                f"{tvec[0]:.10f} {tvec[1]:.10f} {tvec[2]:.10f} 1 {face}.jpg\n"
            )
            handle.write("\n")

    points_txt = colmap_dir / "points3D.txt"
    with points_txt.open("w", encoding="utf-8") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for point_id, (xyz, rgb) in enumerate(zip(points, colors), start=1):
            handle.write(
                f"{point_id} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} "
                f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])} 0.0\n"
            )


def build_scene(
    image_path: Path,
    depth_path: Path,
    output_dir: Path,
    face_size: int,
    fov_deg: float,
    point_stride: int,
) -> None:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{image_path.name} is not an RGB panorama.")
    require_equirect(rgb.shape[1], rgb.shape[0], image_path.name)

    depth = load_depth(depth_path)
    if point_stride < 1:
        raise ValueError("--point_stride must be >= 1")

    rgb_dir = output_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    c2w_zup: dict[str, np.ndarray] = {}
    origin = np.zeros(3, dtype=np.float64)
    for face in FACE_ORDER:
        map_x, map_y = face_maps(face, face_size, fov_deg, rgb.shape[1], rgb.shape[0])
        face_rgb = np.clip(np.rint(bilinear_sample(rgb, map_x, map_y)), 0, 255).astype(np.uint8)
        Image.fromarray(face_rgb, mode="RGB").save(rgb_dir / f"{face}.jpg", quality=95)

        rotation_yup = FRONT_ROTATION_YUP @ LOCAL_ROTATIONS[face]
        rotation_zup = YUP_TO_ZUP @ rotation_yup
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = rotation_zup
        c2w[:3, 3] = origin
        c2w_zup[face] = c2w
        print(f"wrote {rgb_dir / f'{face}.jpg'}")

    points, colors = unproject_equirect(depth, rgb, point_stride)
    if len(points) == 0:
        raise ValueError(f"{depth_path.name} produced no valid 3D points.")

    write_colmap(output_dir / "colmap", face_size, fov_deg, c2w_zup, points, colors)

    z = points[:, 2]
    print(f"wrote {len(points)} points to {output_dir / 'colmap' / 'points3D.txt'}")
    print(
        "Z-up bounds  "
        f"x[{points[:, 0].min():.3f}, {points[:, 0].max():.3f}]  "
        f"y[{points[:, 1].min():.3f}, {points[:, 1].max():.3f}]  "
        f"z[{z.min():.3f}, {z.max():.3f}]"
    )
    print()
    print("reconstruct_scene input folder:")
    print(f"  {output_dir}")
    print("run:")
    print(
        "  python reconstruct_scene.py --mode Iphone "
        f"--path \"{output_dir}\" --colmap_subdir colmap --output_path <out> "
        "--num_imgs_per_scene 6"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="Equirectangular panorama (.jpg/.png)")
    parser.add_argument("--depth", type=Path, required=True, help="Equirectangular radial depth (.npy)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output folder. Default: <image_stem>_reconstruct next to the image.",
    )
    parser.add_argument("--face_size", type=int, default=1024, help="Square cubemap face size (default 1024)")
    parser.add_argument("--fov", type=float, default=90.0, help="Face FOV in degrees (default 90)")
    parser.add_argument(
        "--point_stride",
        type=int,
        default=1,
        help="Keep every Nth depth pixel when unprojecting (default 1 = all points)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    depth_path = args.depth.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not depth_path.is_file():
        raise FileNotFoundError(f"depth not found: {depth_path}")
    output_dir = args.output
    if output_dir is None:
        output_dir = image_path.with_name(f"{image_path.stem}_reconstruct")
    else:
        output_dir = output_dir.expanduser().resolve()
    build_scene(image_path, depth_path, output_dir, args.face_size, args.fov, args.point_stride)


if __name__ == "__main__":
    main()
