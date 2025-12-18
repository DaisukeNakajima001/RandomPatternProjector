from __future__ import annotations

import os
import sys
import time
import binascii
import tempfile
from pathlib import Path

import numpy as np
import pygame
from PIL import Image, ImageFile

from speckle_pattern import generate_and_save  # speckle_pattern の公開API  [oai_citation:2‡PyPI](https://pypi.org/project/speckle-pattern/)


def px_to_mm(px: int, dpi: int) -> float:
    return px / dpi * 25.4


# Some speckle_pattern versions may write the file slightly later than the call returns.
# Make Pillow more tolerant and add a small verification/retry loop.
ImageFile.LOAD_TRUNCATED_IMAGES = True

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPG_MAGIC = b"\xff\xd8\xff"
TIFF_MAGIC_LE = b"II*\x00"
TIFF_MAGIC_BE = b"MM\x00*"


def generate_channel_png(
    width_px: int,
    height_px: int,
    dpi: int,
    speckle_diameter_mm: float,
    *,
    size_randomness: float,
    position_randomness: float,
    speckle_blur: float,
    grid_step: float,
) -> np.ndarray:
    """
    speckle_pattern はファイル出力型なので、PNGに保存→読み込みでチャンネル配列化する。
    返り値: uint8 (H,W) のグレースケール
    """
    width_mm = px_to_mm(width_px, dpi)
    height_mm = px_to_mm(height_px, dpi)

    with tempfile.TemporaryDirectory() as td:
        # Do NOT pre-create the file (mkstemp). Some writers do not like overwriting an existing empty file.
        # speckle-pattern examples use .jpg/.tiff; using .jpg here avoids writers that don't support PNG.
        path = str(Path(td) / "ch.jpg")

        # speckle_pattern API: (image_height, image_width, dpi, speckle_diameter, save_path, ...)
        generate_and_save(
            height_mm,                 # image_height (mm)
            width_mm,                  # image_width  (mm)
            dpi,                       # dpi
            speckle_diameter_mm,       # speckle_diameter (mm)
            path,                      # save_path (positional)
            size_randomness=size_randomness,
            position_randomness=position_randomness,
            speckle_blur=speckle_blur,
            grid_step=grid_step,
        )

        # Verify file is a real image (not 0 bytes / partially written) and retry briefly.
        size = 0
        head = b""
        for _ in range(40):  # ~0.8s max
            try:
                size = os.path.getsize(path)
                if size > 16:
                    with open(path, "rb") as f:
                        head = f.read(16)
                    if (
                        head.startswith(PNG_MAGIC)
                        or head.startswith(JPG_MAGIC)
                        or head.startswith(TIFF_MAGIC_LE)
                        or head.startswith(TIFF_MAGIC_BE)
                    ):
                        break
            except OSError:
                pass
            time.sleep(0.02)

        if not (
            head.startswith(PNG_MAGIC)
            or head.startswith(JPG_MAGIC)
            or head.startswith(TIFF_MAGIC_LE)
            or head.startswith(TIFF_MAGIC_BE)
        ):
            # Dump first bytes for debugging; then fail fast.
            try:
                with open(path, "rb") as f:
                    raw = f.read(64)
            except OSError:
                raw = b""
            raise RuntimeError(
                "speckle_pattern output is not a valid PNG/JPEG/TIFF. "
                f"size={size}, head={binascii.hexlify(raw).decode()}"
            )

        img = Image.open(path).convert("L")  # 念のためグレースケール
        arr = np.array(img, dtype=np.uint8)

        # 生成側の丸めでサイズがズレた場合に備え、最後に画面サイズへ強制リサイズ
        if arr.shape[0] != height_px or arr.shape[1] != width_px:
            img = img.resize((width_px, height_px), resample=Image.Resampling.NEAREST)
            arr = np.array(img, dtype=np.uint8)

        return arr


def generate_rgb_speckle(width_px: int, height_px: int, dpi: int) -> np.ndarray:
    # Density control:
    # - smaller speckle diameter and smaller grid_step => more speckles per area
    # Randomness control:
    # - higher size_randomness => wider variation of speckle sizes
    base_d_mm = np.random.uniform(0.6, 3.0)          # speckle直径(mm) を小さめにして密度↑
    size_rand = np.random.uniform(0.75, 1.0)         # サイズばらつき↑（強め）
    pos_rand = np.random.uniform(1.5, 4.0)           # 位置ばらつき↑（密でも周期感を減らす）
    blur = np.random.uniform(0.0, 0.6)               # ぼかしは控えめ（潰れ防止）
    grid_step = np.random.uniform(1.0, 1.6)          # グリッド間隔を詰めて密度↑（D基準）

    channels = []
    for _ in range(3):
        # チャンネルごとに少しだけパラメータを揺らす（色の“模様”が分離する）
        d = base_d_mm * np.random.uniform(0.8, 1.25)
        ch = generate_channel_png(
            width_px,
            height_px,
            dpi,
            d,
            size_randomness=float(np.clip(size_rand * np.random.uniform(0.9, 1.1), 0.0, 1.0)),
            position_randomness=float(pos_rand),
            speckle_blur=float(blur),
            grid_step=float(grid_step),
        )
        channels.append(ch)

    rgb = np.stack(channels, axis=-1)  # (H, W, 3)
    return rgb


def main() -> None:
    pygame.init()

    # 全画面（プロジェクター解像度に追従）
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("Random RGB Speckle Projector")

    width_px, height_px = screen.get_size()
    print(f"Resolution: {width_px} x {height_px}")

    # dpi は「px→mm換算」用。投影用途なので絶対値より相対調整が重要。
    dpi = 200

    def render_new() -> pygame.Surface:
        rgb = generate_rgb_speckle(width_px, height_px, dpi)
        # pygame は (W,H,3) を期待するので転置
        return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))

    surface = render_new()
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    # 再生成（検証効率のため）
                    surface = render_new()
            elif event.type == pygame.QUIT:
                running = False

        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()