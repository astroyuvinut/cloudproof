import pytest
import torch

from cloudproof.clouds import LEVELS, cloud_noise, cloud_opacity, fixed_clouds, fractal_noise, training_clouds


def scene(count: int = 2, size: int = 128) -> torch.Tensor:
    return torch.rand(count, 13, size, size, generator=torch.Generator().manual_seed(1)) * 0.2


@pytest.mark.parametrize("level", LEVELS)
def test_cover_matches_requested_level(level: int) -> None:
    density = fractal_noise(4, 256, torch.Generator().manual_seed(0))
    opacity = cloud_opacity(density, torch.full((4,), level / 100))
    assert (opacity > 0.5).float().mean(dim=(1, 2, 3)).tolist() == pytest.approx([level / 100] * 4, abs=0.06)


def test_zero_cover_leaves_image_unchanged() -> None:
    image = scene()
    assert torch.equal(fixed_clouds(image, 0, cloud_noise([1, 2], 128)), image)


def test_full_cover_removes_all_ground_information() -> None:
    first = fixed_clouds(scene(), 100, cloud_noise([1, 2], 128))
    second = fixed_clouds(torch.zeros(2, 13, 128, 128), 100, cloud_noise([1, 2], 128))
    torch.testing.assert_close(first, second)


def test_clouds_only_grow_as_level_rises() -> None:
    density = fractal_noise(1, 128, torch.Generator().manual_seed(3))
    layers = [cloud_opacity(density, torch.tensor([level / 100])) for level in LEVELS]
    assert all((after >= before - 1e-5).all() for before, after in zip(layers, layers[1:]))


def test_clouds_do_not_depend_on_batch() -> None:
    image = scene()
    together = fixed_clouds(image, 50, cloud_noise([7, 8], 128))
    alone = fixed_clouds(image[1:], 50, cloud_noise([8], 128))
    torch.testing.assert_close(together[1:], alone)


def test_training_clouds_stay_in_range_and_can_be_turned_off() -> None:
    image = scene()
    generator = torch.Generator().manual_seed(0)
    clouded = training_clouds(image, 1.0, generator)
    assert clouded.min() >= 0 and clouded.max() <= 1 and not torch.equal(clouded, image)
    torch.testing.assert_close(training_clouds(image, 0.0, generator), image)
