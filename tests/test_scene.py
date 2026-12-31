from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from torch import nn

from cloudproof.scene import map_scene, tile_starts


class DarkRadar(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(-40.0))

    def forward(self, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        return self.scale * (radar[:, :1] - 0.5)


def write(path: Path, array: np.ndarray, column: float = 77.0) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2], count=array.shape[0],
        dtype=array.dtype, crs="EPSG:4326", transform=from_origin(column, 20, 0.0001, 0.0001),
    ) as target:
        target.write(array)


@pytest.mark.parametrize(("length", "expected"), [(400, [0]), (512, [0]), (700, [0, 188]), (1000, [0, 384, 488])])
def test_tiles_cover_the_whole_length(length: int, expected: list[int]) -> None:
    assert tile_starts(length, 512, 128) == expected


@pytest.mark.parametrize("shape", [(150, 230), (40, 64)])
def test_scene_matches_direct_answer_and_keeps_coordinates(tmp_path: Path, shape: tuple[int, int]) -> None:
    radar = np.full((2, *shape), -5, dtype="float32")
    radar[:, 10:30, 20:60] = -40
    camera = np.full((13, *shape), 500, dtype="int16")
    radar[:, :4, :4] = np.nan
    camera[:, :4, :4] = 0
    write(tmp_path / "radar.tif", radar)
    write(tmp_path / "camera.tif", camera)
    map_scene(DarkRadar(), tmp_path / "radar.tif", tmp_path / "camera.tif", tmp_path / "water.tif", tile=64, overlap=16)
    with rasterio.open(tmp_path / "radar.tif") as source, rasterio.open(tmp_path / "water.tif") as result:
        assert (result.crs, result.transform, result.shape) == (source.crs, source.transform, source.shape)
        water, confidence = result.read()
    expected = (radar[0] == -40).astype("uint8")
    expected[:4, :4] = 255
    np.testing.assert_array_equal(water, expected)
    assert (confidence[water != 255] > 90).all() and (confidence[:4, :4] == 255).all()


def test_mismatched_grids_are_rejected(tmp_path: Path) -> None:
    write(tmp_path / "radar.tif", np.zeros((2, 64, 64), dtype="float32"))
    write(tmp_path / "camera.tif", np.zeros((13, 64, 64), dtype="int16"), column=78.0)
    with pytest.raises(ValueError, match="same grid"):
        map_scene(DarkRadar(), tmp_path / "radar.tif", tmp_path / "camera.tif", tmp_path / "out.tif", tile=64)
