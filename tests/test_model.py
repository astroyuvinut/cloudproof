import pytest
import torch

from cloudproof.model import build_model


def images(size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(2, 2, size, size, generator=generator), torch.rand(2, 13, size, size, generator=generator)


@pytest.mark.parametrize(("sensors", "fusion"), [("camera", "stack"), ("radar", "stack"), ("both", "stack"), ("both", "gated")])
def test_output_is_one_score_per_pixel(sensors: str, fusion: str) -> None:
    model = build_model(sensors, "resnet18", fusion, weights=None).eval()
    assert model(*images()).shape == (2, 1, 64, 64)


@pytest.mark.parametrize(("sensors", "uses_radar", "uses_camera"), [("camera", False, True), ("radar", True, False), ("both", True, True)])
def test_model_reads_only_its_sensors(sensors: str, uses_radar: bool, uses_camera: bool) -> None:
    model = build_model(sensors, "resnet18", weights=None).eval()
    radar, camera = images()
    with torch.no_grad():
        base = model(radar, camera)
        assert torch.equal(base, model(1 - radar, camera)) is not uses_radar
        assert torch.equal(base, model(radar, 1 - camera)) is not uses_camera


def test_trust_is_a_share_per_pixel() -> None:
    model = build_model("both", "resnet18", "gated", weights=None).eval()
    with torch.no_grad():
        trust = model.radar_trust(*images())
    assert trust.shape == (2, 1, 64, 64)
    assert trust.min() >= 0 and trust.max() <= 1


def test_gated_fusion_rejects_single_sensor() -> None:
    with pytest.raises(ValueError):
        build_model("radar", "resnet18", "gated", weights=None)
