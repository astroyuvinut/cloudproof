import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from cloudproof.cache import ImageSet, load_part
from cloudproof.clouds import training_clouds
from cloudproof.data import IGNORE, without_event
from cloudproof.evaluate import best_threshold, image_noise, score_levels
from cloudproof.model import build_model
from cloudproof.paths import data_dir

EMA_DECAY = 0.995


@dataclass
class Config:
    sensors: str = "both"
    fusion: str = "stack"
    encoder: str = "resnet18"
    clouds: float = 0.5
    dropout: float = 0.0
    steps: int = 3000
    batch: int = 16
    crop: int = 256
    rate: float = 1e-3
    decay: float = 1e-2
    seed: int = 0
    holdout: str = ""
    dice: str = "batch"
    threshold: float = 0.5


def band_statistics(images: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    known = (label != IGNORE).unsqueeze(1)
    count = known.sum(dtype=torch.float64)
    total = torch.zeros(images.shape[1], device=images.device, dtype=torch.float64)
    squares = torch.zeros_like(total)
    for start in range(0, len(images), 16):
        rows = slice(start, start + 16)
        values = images[rows].double() * known[rows]
        total += values.sum(dim=(0, 2, 3))
        squares += (values**2).sum(dim=(0, 2, 3))
    mean = total / count
    return mean.float(), (squares / count - mean**2).sqrt().float()


def random_batch(
    images: ImageSet, size: int, crop: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = images.label.device
    full = images.label.shape[-1]

    def draw(high: int) -> torch.Tensor:
        return torch.randint(high, (size, 1), generator=generator, device=device)

    steps = torch.arange(crop, device=device)[None]
    rows = draw(full - crop + 1) + torch.where(draw(2) == 1, steps.flip(1), steps)
    columns = draw(full - crop + 1) + torch.where(draw(2) == 1, steps.flip(1), steps)
    chosen = draw(len(images))[:, :, None]
    where = (chosen, slice(None), rows[:, :, None], columns[:, None, :])
    radar = images.radar[where].permute(0, 3, 1, 2).float()
    camera = images.camera[where].permute(0, 3, 1, 2).float()
    label = images.label[chosen, rows[:, :, None], columns[:, None, :]]
    if int(torch.randint(2, (), generator=generator, device=device)):
        radar, camera, label = radar.mT, camera.mT, label.mT
    return radar, camera, label


def water_loss(logits: torch.Tensor, label: torch.Tensor, dice_per: str = "batch") -> torch.Tensor:
    logits = logits[:, 0].float()
    known = (label != IGNORE).float()
    target = (label == 1).float()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    cross_entropy = (cross_entropy * known).sum() / known.sum().clamp(min=1)
    chance = logits.sigmoid() * known
    axes = (0, 1, 2) if dice_per == "batch" else (1, 2)
    dice = 1 - (2 * (chance * target).sum(axes) + 1) / (chance.sum(axes) + target.sum(axes) + 1)
    if dice_per == "image":
        has_water = (target.sum(axes) > 0).float()
        dice = (dice * has_water).sum() / has_water.sum().clamp(min=1)
    return cross_entropy + dice


def train(config: Config, images: ImageSet) -> nn.Module:
    torch.manual_seed(config.seed)
    device = images.label.device
    generator = torch.Generator(device=device).manual_seed(config.seed)
    model = build_model(config.sensors, config.encoder, config.fusion)
    model.standardise["radar"].fit(*(value.cpu() for value in band_statistics(images.radar, images.label)))
    model.standardise["camera"].fit(*(value.cpu() for value in band_statistics(images.camera, images.label)))
    model = model.to(device, memory_format=torch.channels_last).train()
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.rate, weight_decay=config.decay, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, config.rate, total_steps=config.steps, pct_start=0.1)

    for _ in range(config.steps):
        radar, camera, label = random_batch(images, config.batch, config.crop, generator)
        if config.clouds and config.sensors != "radar":
            camera = training_clouds(camera, config.clouds, generator)
        if config.dropout:
            hidden = torch.rand(config.batch, 1, 1, 1, generator=generator, device=device) < config.dropout
            camera = camera.masked_fill(hidden, 0)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(radar.contiguous(memory_format=torch.channels_last), camera.contiguous(memory_format=torch.channels_last))
        loss = water_loss(logits, label, config.dice)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        average.update_parameters(model)
    return average.module.eval()


def save_model(path: Path, config: Config, model: nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "weights": model.state_dict()}, path)


def load_model(path: Path, device: str = "cpu") -> tuple[Config, nn.Module]:
    saved = torch.load(path, map_location=device, weights_only=True)
    config = Config(**saved["config"])
    model = build_model(config.sensors, config.encoder, config.fusion, weights=None)
    model.load_state_dict(saved["weights"])
    return config, model.to(device).eval()


def run(name: str, config: Config, images: ImageSet, valid: ImageSet, folder: Path) -> dict:
    target = folder / name
    report = target.with_suffix(".json")
    if report.is_file():
        return json.loads(report.read_text())
    if config.holdout:
        images = images.select(without_event(images.names, config.holdout))
        valid = valid.select(without_event(valid.names, config.holdout))
    images, valid = images.to("cuda"), valid.to("cuda")
    noise = image_noise(valid)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = train(config, images)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    config.threshold = best_threshold(model, valid, noise)
    scores = score_levels(model, valid, noise, config.threshold)
    result = {
        "name": name,
        "config": asdict(config),
        "train_images": len(images),
        "seconds": round(seconds, 1),
        "peak_memory_mb": torch.cuda.max_memory_allocated() // 2**20,
        "parameters": sum(p.numel() for p in model.parameters()),
        "valid_iou": {level: round(score.iou, 4) for level, score in scores.items()},
        "valid_mean_iou": round(sum(score.iou for score in scores.values()) / len(scores), 4),
    }
    save_model(target.with_suffix(".pt"), config, model)
    report.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one or more models listed in a JSON plan.")
    parser.add_argument("plan", type=Path, help='JSON file such as {"both": {"sensors": "both", "clouds": 0.5}}')
    parser.add_argument("--runs", type=Path, default=data_dir() / "runs", help="where to save models and reports")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    images = load_part(data_dir(), "train")
    valid = load_part(data_dir(), "valid")
    for name, options in json.loads(args.plan.read_text()).items():
        result = run(name, Config(**options), images, valid, args.runs)
        print(name, result["valid_iou"], "mean", result["valid_mean_iou"], "cut-off", result["config"].get("threshold", 0.5), f"{result['seconds']}s", f"{result['peak_memory_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
