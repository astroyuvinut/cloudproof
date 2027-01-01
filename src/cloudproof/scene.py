import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch import nn

from cloudproof.data import scale_optical, scale_radar
from cloudproof.evaluate import predict
from cloudproof.train import load_model


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, tile - overlap))
    return [*starts, length - tile]


def blend_window(tile: int) -> np.ndarray:
    ramp = np.hanning(tile + 2)[1:-1].astype("float32")
    return np.outer(ramp, ramp) + 1e-3


def read_tile(source: rasterio.DatasetReader, row: int, column: int, tile: int) -> np.ndarray:
    return source.read(window=Window(column, row, tile, tile), boundless=True, fill_value=0)


def map_scene(
    model: nn.Module, radar_path: Path, camera_path: Path, output: Path,
    threshold: float = 0.5, tile: int = 512, overlap: int = 128,
) -> None:
    device = str(next(model.parameters()).device)
    weight = blend_window(tile)
    with rasterio.open(radar_path) as radar, rasterio.open(camera_path) as camera:
        if (radar.shape, radar.transform, radar.crs) != (camera.shape, camera.transform, camera.crs):
            raise ValueError("Radar and camera images must share the same grid")
        height, width = radar.shape
        total = np.zeros((height, width), dtype="float32")
        weights = np.zeros((height, width), dtype="float32")
        missing = np.zeros((height, width), dtype=bool)
        for row in tile_starts(height, tile, overlap):
            for column in tile_starts(width, tile, overlap):
                raw_radar = read_tile(radar, row, column, tile)
                raw_camera = read_tile(camera, row, column, tile)
                valid = np.isfinite(raw_radar)
                images = (
                    np.where(valid, scale_radar(raw_radar), np.float32(0)),
                    scale_optical(raw_camera),
                )
                chance = predict(model, *(torch.from_numpy(image)[None].to(device) for image in images))[0].cpu().numpy()
                rows = min(tile, height - row)
                columns = min(tile, width - column)
                area = (slice(row, row + rows), slice(column, column + columns))
                total[area] += (chance * weight)[:rows, :columns]
                weights[area] += weight[:rows, :columns]
                empty = ~valid.all(axis=0) & (raw_camera == 0).all(axis=0)
                missing[area] |= empty[:rows, :columns]
        chance = total / weights
        certainty = np.where(chance > threshold, (chance - threshold) / (1 - threshold), (threshold - chance) / threshold)
        water = np.where(missing, 255, chance > threshold).astype("uint8")
        confidence = np.where(missing, 255, np.rint(100 * certainty)).astype("uint8")
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 2,
            "dtype": "uint8",
            "crs": radar.crs,
            "transform": radar.transform,
            "nodata": 255,
            "compress": "deflate",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as target:
        target.write(np.stack([water, confidence]))
        target.set_band_description(1, "water")
        target.set_band_description(2, "confidence_percent")


def main() -> None:
    parser = argparse.ArgumentParser(description="Map water across a large radar and camera image pair.")
    parser.add_argument("model", type=Path)
    parser.add_argument("radar", type=Path, help="GeoTIFF with VV and VH in decibels")
    parser.add_argument("camera", type=Path, help="GeoTIFF with 13 Sentinel-2 bands on the same grid")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config, model = load_model(args.model, args.device)
    map_scene(model, args.radar, args.camera, args.output, config.threshold)
    print(args.output)


if __name__ == "__main__":
    main()
