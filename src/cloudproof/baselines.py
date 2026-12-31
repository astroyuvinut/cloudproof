import torch
import torch.nn.functional as F

from cloudproof.cache import ImageSet
from cloudproof.clouds import fixed_clouds
from cloudproof.data import IGNORE
from cloudproof.metrics import WaterScore

GREEN = 2
SWIR = 11
VH = 1


def otsu_threshold(values: torch.Tensor, bins: int = 256) -> float:
    low, high = float(values.min()), float(values.max())
    if low == high:
        return low
    histogram = torch.histc(values.float(), bins=bins, min=low, max=high).double()
    centres = low + (torch.arange(bins, dtype=torch.float64, device=values.device) + 0.5) * (high - low) / bins
    below = histogram.cumsum(0)
    above = below[-1] - below
    moment = (histogram * centres).cumsum(0)
    gap = moment / below.clamp(min=1) - (moment[-1] - moment) / above.clamp(min=1)
    between = below * above * gap**2
    best = torch.nonzero(between == between.max()).flatten()
    return float((centres[best[0]] + centres[best[-1]]) / 2 + (high - low) / bins / 2)


def smooth(image: torch.Tensor, window: int) -> torch.Tensor:
    if window == 1:
        return image
    return F.avg_pool2d(image, window, stride=1, padding=window // 2, count_include_pad=False)


def radar_water(radar: torch.Tensor, threshold: float, window: int) -> torch.Tensor:
    return smooth(radar[:, VH : VH + 1].float(), window)[:, 0] < threshold


def water_index(optical: torch.Tensor) -> torch.Tensor:
    green, swir = optical[:, GREEN].float(), optical[:, SWIR].float()
    return (green - swir) / (green + swir).clamp(min=1e-6)


def radar_threshold(images: ImageSet, window: int) -> float:
    values = [
        smooth(images.radar[row : row + 1, VH : VH + 1].float(), window)[0, 0][images.label[row] != IGNORE][::16]
        for row in range(len(images))
    ]
    return otsu_threshold(torch.cat(values))


def score_radar(images: ImageSet, threshold: float, window: int) -> WaterScore:
    score = WaterScore()
    for row in range(len(images)):
        score.add(radar_water(images.radar[row : row + 1], threshold, window), images.label[row : row + 1])
    return score


def score_index(images: ImageSet, noise: torch.Tensor, level: int, threshold: float) -> WaterScore:
    score = WaterScore()
    for start in range(0, len(images), 8):
        rows = slice(start, start + 8)
        camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
        score.add(water_index(camera) > threshold, images.label[rows])
    return score
