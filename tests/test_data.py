from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from cloudproof.data import (
    IGNORE,
    WaterDataset,
    load_chip,
    read_split,
    scale_optical,
    scale_radar,
    without_event,
)
from cloudproof.download import HAND_LABELLED
from cloudproof.paths import data_dir

SIZE = 64
NAME = "India_1"
SPLITS = Path("v1.1/splits/flood_handlabeled")


def write_tif(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=array.shape[2],
        height=array.shape[1],
        count=array.shape[0],
        dtype=array.dtype,
        crs="EPSG:4326",
        transform=from_origin(77, 20, 0.0001, 0.0001),
    ) as target:
        target.write(array)


def write_chip(root: Path, name: str, radar: np.ndarray, optical: np.ndarray, label: np.ndarray) -> None:
    folder = root / HAND_LABELLED
    write_tif(folder / "S1Hand" / f"{name}_S1Hand.tif", radar.astype("float32"))
    write_tif(folder / "S2Hand" / f"{name}_S2Hand.tif", optical.astype("int16"))
    write_tif(folder / "LabelHand" / f"{name}_LabelHand.tif", label[None].astype("int16"))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    position = np.arange(SIZE * SIZE).reshape(SIZE, SIZE)
    radar = np.stack([-50 + 55 * position / position.max(), np.full((SIZE, SIZE), -17.0)])
    radar[0, 0, 0] = np.nan
    radar[1, 0, 1] = np.inf
    optical = np.stack([position + 400 * band + 1 for band in range(13)])
    label = position % 2
    label[0, 5] = IGNORE
    write_chip(tmp_path, NAME, radar, optical, label)
    return tmp_path


def test_read_split_returns_chip_names_in_order(tmp_path: Path) -> None:
    path = tmp_path / "split.csv"
    path.write_text(
        "Sri-Lanka_12_S1Hand.tif,Sri-Lanka_12_LabelHand.tif\nIndia_7_S1Hand.tif,India_7_LabelHand.tif\n"
    )
    assert read_split(path) == ["Sri-Lanka_12", "India_7"]


def test_without_event_removes_only_that_event() -> None:
    assert without_event(["India_1", "Ghana_2", "Sri-Lanka_3", "India_4"], "India") == ["Ghana_2", "Sri-Lanka_3"]


def test_scale_radar_maps_minus_50_to_5_decibels_onto_0_to_1() -> None:
    scaled = scale_radar(np.array([-80, -50, -22.5, 5, 30], dtype="float32"))
    np.testing.assert_allclose(scaled, [0, 0, 0.5, 1, 1], atol=1e-6)
    assert scaled.dtype == np.float32


def test_scale_optical_divides_by_10000_and_clips() -> None:
    scaled = scale_optical(np.array([-5, 0, 2500, 10000, 13000], dtype="int16"))
    np.testing.assert_allclose(scaled, [0, 0, 0.25, 1, 1], atol=1e-6)
    assert scaled.dtype == np.float32


def test_load_chip_shapes_and_types(root: Path) -> None:
    chip = load_chip(root, NAME)
    assert (chip.radar.shape, chip.radar.dtype) == ((2, SIZE, SIZE), np.float32)
    assert (chip.optical.shape, chip.optical.dtype) == ((13, SIZE, SIZE), np.float32)
    assert (chip.label.shape, chip.label.dtype) == ((SIZE, SIZE), np.int64)


def test_load_chip_keeps_band_order_and_scales(root: Path) -> None:
    chip = load_chip(root, NAME)
    assert chip.radar[0, -1, -1] == pytest.approx(1)
    assert chip.radar[1, -1, -1] == pytest.approx(0.6)
    np.testing.assert_allclose(chip.optical[:, 0, 0], [(400 * band + 1) / 10000 for band in range(13)], atol=1e-6)


def test_load_chip_fills_missing_radar_and_ignores_its_label(root: Path) -> None:
    chip = load_chip(root, NAME)
    assert np.isfinite(chip.radar).all()
    assert chip.radar[0, 0, 0] == 0
    assert chip.radar[1, 0, 1] == 0
    assert chip.label[0, 0] == IGNORE
    assert chip.label[0, 1] == IGNORE


def test_load_chip_keeps_every_other_label(root: Path) -> None:
    label = load_chip(root, NAME).label
    expected = np.arange(SIZE * SIZE).reshape(SIZE, SIZE) % 2
    expected[0, [0, 1, 5]] = IGNORE
    np.testing.assert_array_equal(label, expected)


def test_load_chip_ignores_pixels_with_empty_camera(tmp_path: Path) -> None:
    optical = np.full((13, SIZE, SIZE), 500)
    optical[:, 3, 4] = 0
    optical[0, 6, 7] = 0
    write_chip(tmp_path, NAME, np.full((2, SIZE, SIZE), -10.0), optical, np.ones((SIZE, SIZE)))
    label = load_chip(tmp_path, NAME).label
    assert label[3, 4] == IGNORE
    assert label[6, 7] == 1
    assert (label == IGNORE).sum() == 1


def test_dataset_returns_full_image_as_tensors(root: Path) -> None:
    dataset = WaterDataset(root, [NAME])
    sample = dataset[0]
    assert len(dataset) == 1
    assert set(sample) == {"radar", "optical", "label"}
    assert sample["radar"].shape == (2, SIZE, SIZE)
    assert sample["optical"].shape == (13, SIZE, SIZE)
    assert sample["label"].shape == (SIZE, SIZE)
    assert sample["radar"].dtype == sample["optical"].dtype == torch.float32
    assert sample["label"].dtype == torch.int64


def test_random_crop_takes_same_window_from_every_layer(root: Path) -> None:
    dataset = WaterDataset(root, [NAME], crop=16)
    corners = set()
    for _ in range(30):
        sample = dataset[0]
        assert sample["radar"].shape == (2, 16, 16)
        assert sample["optical"].shape == (13, 16, 16)
        position = (sample["optical"][0] * 10000 - 1).round().long()
        row, column = divmod(position[0, 0].item(), SIZE)
        expected = torch.arange(SIZE * SIZE).reshape(SIZE, SIZE)[row : row + 16, column : column + 16]
        assert torch.equal(position, expected)
        known = sample["label"] != IGNORE
        assert torch.equal(sample["label"][known], position[known] % 2)
        torch.testing.assert_close(
            sample["radar"][0][known], (position[known] / (SIZE * SIZE - 1)).float(), atol=1e-5, rtol=0
        )
        corners.add((row, column))
    assert len(corners) > 5


def test_crop_as_large_as_image_works(root: Path) -> None:
    assert WaterDataset(root, [NAME], crop=SIZE)[0]["label"].shape == (SIZE, SIZE)


@pytest.mark.skipif(not (data_dir() / SPLITS).is_dir(), reason="Sen1Floods11 is not in CLOUDPROOF_DATA")
def test_real_splits_and_image() -> None:
    folder = data_dir() / SPLITS
    names = {part: read_split(folder / f"flood_{part}_data.csv") for part in ("train", "valid", "test", "bolivia")}
    assert {part: len(chips) for part, chips in names.items()} == {"train": 252, "valid": 89, "test": 90, "bolivia": 15}
    assert len(without_event(names["train"], "India")) == 212
    assert len(without_event(names["valid"], "India")) == 75
    chip = load_chip(data_dir(), "Bolivia_23014")
    assert np.isfinite(chip.radar).all()
    assert set(np.unique(chip.label)) <= {-1, 0, 1}
