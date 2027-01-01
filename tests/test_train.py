from pathlib import Path

import pytest
import torch

from cloudproof.cache import ImageSet
from cloudproof.data import IGNORE
from cloudproof.model import build_model
from cloudproof.train import Config, band_statistics, load_model, random_batch, save_model, water_loss


def image_set(size: int = 32) -> ImageSet:
    position = torch.arange(3 * size * size, dtype=torch.float32).reshape(3, 1, size, size)
    label = (position[:, 0] % 2).to(torch.int8)
    return ImageSet(["India_1", "Ghana_2", "Spain_3"], position.repeat(1, 2, 1, 1), position.repeat(1, 13, 1, 1), label)


def test_batch_keeps_sensors_and_label_aligned() -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(10):
        radar, camera, label = random_batch(image_set(), 6, 16, generator)
        assert radar.shape == (6, 2, 16, 16) and camera.shape == (6, 13, 16, 16) and label.shape == (6, 16, 16)
        assert torch.equal(radar[:, 0], camera[:, 12])
        assert torch.equal(label, (radar[:, 0] % 2).to(torch.int8))
        assert radar[0].unique().numel() == 256


def test_loss_ignores_unknown_pixels() -> None:
    label = torch.tensor([[[1, 0], [IGNORE, IGNORE]]])
    first = torch.tensor([[[[2.0, -1.0], [5.0, -5.0]]]])
    second = torch.tensor([[[[2.0, -1.0], [-9.0, 9.0]]]])
    assert water_loss(first, label) == pytest.approx(water_loss(second, label).item())


def test_loss_is_finite_without_labels_and_low_when_right() -> None:
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    loss = water_loss(logits, torch.full((1, 4, 4), IGNORE))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    label = torch.zeros(1, 4, 4, dtype=torch.long)
    label[0, :2] = 1
    right = torch.where(label == 1, 12.0, -12.0)[None]
    assert water_loss(right, label) < 0.05 < water_loss(-right, label)


def test_image_dice_weighs_each_image_equally() -> None:
    label = torch.zeros(2, 8, 8, dtype=torch.long)
    label[0] = 1
    label[1, 0, 0] = 1
    logits = torch.where(label == 1, 12.0, -12.0)[:, None]
    logits[1, 0, 0, 0] = -12
    cross_entropy = 12 / 128
    assert water_loss(logits, label, "image") - cross_entropy == pytest.approx(0.25, abs=0.01)
    assert water_loss(logits, label, "batch") - cross_entropy < 0.02


def test_band_statistics_use_labelled_pixels_only() -> None:
    images = torch.tensor([[[[1.0, 3.0], [100.0, 100.0]]]])
    mean, deviation = band_statistics(images, torch.tensor([[[0, 1], [IGNORE, IGNORE]]]))
    assert (mean.item(), deviation.item()) == pytest.approx((2, 1))


@pytest.mark.parametrize("fusion", ["stack", "gated"])
def test_saved_model_gives_same_answer(tmp_path: Path, fusion: str) -> None:
    config = Config(fusion=fusion)
    model = build_model("both", config.encoder, fusion, weights=None).eval()
    save_model(tmp_path / "model.pt", config, model)
    loaded_config, loaded = load_model(tmp_path / "model.pt")
    images = torch.rand(1, 2, 64, 64), torch.rand(1, 13, 64, 64)
    assert loaded_config == config
    with torch.no_grad():
        assert torch.equal(model(*images), loaded(*images))
