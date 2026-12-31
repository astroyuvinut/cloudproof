from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from cloudproof.data import load_chip, read_split

SPLITS = Path("v1.1/splits/flood_handlabeled")
PARTS = ("train", "valid", "test", "bolivia")


@dataclass
class ImageSet:
    names: list[str]
    radar: torch.Tensor
    camera: torch.Tensor
    label: torch.Tensor

    def __len__(self) -> int:
        return len(self.names)

    def to(self, device: str) -> "ImageSet":
        return ImageSet(self.names, self.radar.to(device), self.camera.to(device), self.label.to(device))

    def select(self, names: list[str]) -> "ImageSet":
        rows = [self.names.index(name) for name in names]
        return ImageSet(names, self.radar[rows], self.camera[rows], self.label[rows])


def split_names(root: Path, part: str) -> list[str]:
    return read_split(root / SPLITS / f"flood_{part}_data.csv")


def load_part(root: Path, part: str) -> ImageSet:
    cached = root / "cache" / f"{part}.pt"
    if cached.is_file():
        return ImageSet(**torch.load(cached, weights_only=True))
    names = split_names(root, part)
    with ThreadPoolExecutor(4) as pool:
        chips = list(pool.map(lambda name: load_chip(root, name), names))
    images = ImageSet(
        names=names,
        radar=torch.stack([torch.from_numpy(chip.radar).half() for chip in chips]),
        camera=torch.stack([torch.from_numpy(chip.optical).half() for chip in chips]),
        label=torch.stack([torch.from_numpy(chip.label).to(torch.int8) for chip in chips]),
    )
    cached.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vars(images), cached)
    return images
