import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from cloudproof.download import HAND_LABELLED

IGNORE = -1
RADAR_MIN_DB = -50.0
RADAR_MAX_DB = 5.0
OPTICAL_MAX = 10000.0


@dataclass(frozen=True)
class Chip:
    radar: np.ndarray
    optical: np.ndarray
    label: np.ndarray


def read_split(path: Path) -> list[str]:
    with path.open(newline="") as stream:
        return [row[0].removesuffix("_S1Hand.tif") for row in csv.reader(stream) if row]


def without_event(chips: list[str], event: str) -> list[str]:
    return [chip for chip in chips if chip.rsplit("_", 1)[0] != event]


def scale_radar(decibels: np.ndarray) -> np.ndarray:
    scaled = (decibels - RADAR_MIN_DB) / (RADAR_MAX_DB - RADAR_MIN_DB)
    return np.clip(scaled, 0, 1).astype("float32")


def scale_optical(reflectance: np.ndarray) -> np.ndarray:
    return np.clip(reflectance / OPTICAL_MAX, 0, 1).astype("float32")


def read_layer(root: Path, name: str, layer: str) -> np.ndarray:
    with rasterio.open(root / HAND_LABELLED / layer / f"{name}_{layer}.tif") as source:
        return source.read()


def load_chip(root: Path, name: str) -> Chip:
    radar = read_layer(root, name, "S1Hand")
    optical = read_layer(root, name, "S2Hand")
    label = read_layer(root, name, "LabelHand")[0].astype("int64")

    radar_valid = np.isfinite(radar)
    camera_empty = (optical == 0).all(axis=0)
    label[~radar_valid.all(axis=0) | camera_empty] = IGNORE

    return Chip(
        radar=np.where(radar_valid, scale_radar(radar), np.float32(0)),
        optical=scale_optical(optical),
        label=label,
    )


class WaterDataset(Dataset):
    def __init__(self, root: Path, names: list[str], crop: int | None = None) -> None:
        self.root = root
        self.names = names
        self.crop = crop

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        chip = load_chip(self.root, self.names[index])
        sample = {
            "radar": torch.from_numpy(chip.radar),
            "optical": torch.from_numpy(chip.optical),
            "label": torch.from_numpy(chip.label),
        }
        if self.crop is None:
            return sample
        height, width = chip.label.shape
        top = int(torch.randint(height - self.crop + 1, ()))
        left = int(torch.randint(width - self.crop + 1, ()))
        window = (..., slice(top, top + self.crop), slice(left, left + self.crop))
        return {key: layer[window].clone() for key, layer in sample.items()}
