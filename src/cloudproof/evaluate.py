import zlib

import torch
from torch import nn

from cloudproof.cache import ImageSet
from cloudproof.clouds import LEVELS, cloud_noise, fixed_clouds
from cloudproof.metrics import WaterScore

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def image_noise(images: ImageSet) -> torch.Tensor:
    seeds = [zlib.crc32(name.encode()) for name in images.names]
    return cloud_noise(seeds, images.label.shape[-1]).to(images.camera.device)


@torch.inference_mode()
def predict(model: nn.Module, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    with torch.autocast(radar.device.type, dtype=torch.bfloat16, enabled=radar.device.type == "cuda"):
        logits = model(radar, camera)
    return logits[:, 0].float().sigmoid()


def best_threshold(model: nn.Module, images: ImageSet, noise: torch.Tensor) -> float:
    def average(threshold: float) -> float:
        scores = score_levels(model, images, noise, threshold)
        return sum(score.iou for score in scores.values()) / len(scores)

    return max(THRESHOLDS, key=average)


@torch.inference_mode()
def score_levels(
    model: nn.Module,
    images: ImageSet,
    noise: torch.Tensor,
    threshold: float = 0.5,
    levels: tuple[int, ...] = LEVELS,
    batch: int = 8,
) -> dict[int, WaterScore]:
    model.eval()
    scores = {}
    for level in levels:
        scores[level] = WaterScore()
        for start in range(0, len(images), batch):
            rows = slice(start, start + batch)
            camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
            water = predict(model, images.radar[rows].float(), camera) > threshold
            scores[level].add(water, images.label[rows])
    return scores
