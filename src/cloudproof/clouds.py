import torch
import torch.nn.functional as F

CLOUD_REFLECTANCE = (0.399, 0.397, 0.388, 0.403, 0.399, 0.470, 0.520, 0.474, 0.548, 0.080, 0.004, 0.443, 0.326)
LEVELS = (0, 25, 50, 75, 100)
SOFTNESS = 0.35


def fractal_noise(count: int, size: int, generator: torch.Generator, cells: int = 3, octaves: int = 6) -> torch.Tensor:
    device = generator.device
    total = torch.zeros(count, 1, size, size, device=device)
    for octave in range(octaves):
        grid = cells * 2**octave + 3
        coarse = torch.randn(count, 1, grid, grid, generator=generator, device=device)
        total += F.interpolate(coarse, size=(size, size), mode="bicubic", align_corners=True) * 0.5**octave
    mean = total.mean(dim=(2, 3), keepdim=True)
    deviation = total.std(dim=(2, 3), keepdim=True)
    return (total - mean) / deviation


def cloud_opacity(density: torch.Tensor, cover: torch.Tensor, softness: float = SOFTNESS) -> torch.Tensor:
    ranked = density.flatten(1).sort(dim=1).values
    last = ranked.shape[1] - 1
    position = ((1 - cover) * last).round().long().clamp(0, last)
    cutoff = ranked.gather(1, position[:, None])[:, :, None, None]
    share = cover[:, None, None, None]
    ramp = ((density - cutoff + softness * share) / softness).clamp(0, 1)
    smooth = ramp * ramp * (3 - 2 * ramp)
    return torch.where(share > 0, smooth, torch.zeros_like(smooth))


def add_clouds(optical: torch.Tensor, opacity: torch.Tensor, texture: torch.Tensor) -> torch.Tensor:
    colour = torch.tensor(CLOUD_REFLECTANCE, device=optical.device, dtype=optical.dtype).view(1, -1, 1, 1)
    brightness = (1 + 0.2 * texture).clamp(0.5, 1.6)
    return (optical * (1 - opacity) + colour * brightness * opacity).clamp(0, 1)


def cloud_noise(seeds: list[int], size: int) -> torch.Tensor:
    layers = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        layers.append(torch.cat([fractal_noise(1, size, generator), fractal_noise(1, size, generator, cells=6)], dim=1))
    return torch.cat(layers)


def fixed_clouds(optical: torch.Tensor, level: int, noise: torch.Tensor) -> torch.Tensor:
    if level == 0:
        return optical
    cover = torch.full((len(noise),), level / 100, device=noise.device, dtype=noise.dtype)
    return add_clouds(optical, cloud_opacity(noise[:, :1], cover), noise[:, 1:])


def training_clouds(optical: torch.Tensor, probability: float, generator: torch.Generator) -> torch.Tensor:
    count, _, size, _ = optical.shape
    device = optical.device
    clouded = torch.rand(count, generator=generator, device=device) < probability
    full = torch.rand(count, generator=generator, device=device) < 0.2
    cover = torch.where(full, 1.0, torch.rand(count, generator=generator, device=device)) * clouded
    cells = int(torch.randint(1, 6, (), generator=generator, device=device))
    softness = 0.15 + 0.85 * float(torch.rand((), generator=generator, device=device))
    density = fractal_noise(count, size, generator, cells=cells)
    texture = fractal_noise(count, size, generator, cells=2 * cells)
    thickness = 0.6 + 0.4 * torch.rand(count, 1, 1, 1, generator=generator, device=device).sqrt()
    thickness = torch.where(full[:, None, None, None], 1.0, thickness)
    return add_clouds(optical, cloud_opacity(density, cover, softness) * thickness, texture)
