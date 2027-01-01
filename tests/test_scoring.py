import math

import pytest
import torch

from cloudproof.baselines import otsu_threshold, radar_water, water_index
from cloudproof.cache import ImageSet
from cloudproof.clouds import cloud_noise
from cloudproof.evaluate import best_threshold
from cloudproof.metrics import WaterScore


def test_iou_matches_hand_count_and_skips_unknown_pixels() -> None:
    score = WaterScore()
    score.add(torch.tensor([True, True, False, False, True]), torch.tensor([1, 0, 1, 0, -1]))
    assert (score.hit, score.false_alarm, score.miss) == (1, 1, 1)
    assert score.iou == pytest.approx(1 / 3)
    assert score.precision == score.recall == pytest.approx(0.5)


def test_score_pools_pixels_across_images() -> None:
    score = WaterScore()
    score.add(torch.tensor([True]), torch.tensor([1]))
    score.add(torch.tensor([False, False, False]), torch.tensor([1, 1, 1]))
    assert score.iou == pytest.approx(0.25)


def test_score_without_water_is_undefined() -> None:
    assert math.isnan(WaterScore().iou)


def test_otsu_separates_two_groups() -> None:
    generator = torch.Generator().manual_seed(0)
    dark = 0.2 + 0.02 * torch.randn(1000, generator=generator)
    bright = 0.7 + 0.02 * torch.randn(3000, generator=generator)
    assert 0.27 < otsu_threshold(torch.cat([dark, bright])) < 0.63


def test_radar_baseline_marks_dark_vh_as_water() -> None:
    radar = torch.ones(1, 2, 8, 8)
    radar[0, 1, :, :4] = 0
    water = radar_water(radar, 0.5, 1)
    assert water[0, :, :4].all() and not water[0, :, 4:].any()


def test_water_index_is_positive_over_water() -> None:
    camera = torch.zeros(1, 13, 1, 2)
    camera[0, 2] = torch.tensor([0.10, 0.10])
    camera[0, 11] = torch.tensor([0.02, 0.30])
    index = water_index(camera)
    assert index[0, 0, 0] == pytest.approx(0.6667, abs=1e-3) and index[0, 0, 1] < 0


def test_best_threshold_finds_the_cut_off_with_highest_iou() -> None:
    class RadarChance(torch.nn.Module):
        def forward(self, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
            return torch.logit(radar[:, :1])

    label = torch.zeros(1, 16, 16, dtype=torch.int8)
    label[0, :8] = 1
    chance = torch.where(label == 1, 0.25, 0.15)[:, None].repeat(1, 2, 1, 1)
    images = ImageSet(["a"], chance, torch.zeros(1, 13, 16, 16), label)
    assert best_threshold(RadarChance(), images, cloud_noise([1], 16)) == 0.2
