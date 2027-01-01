import argparse
import json
from pathlib import Path

import torch

from cloudproof.baselines import radar_threshold, score_index, score_radar
from cloudproof.cache import PARTS, ImageSet, load_part
from cloudproof.clouds import LEVELS
from cloudproof.evaluate import image_noise, score_levels
from cloudproof.metrics import WaterScore
from cloudproof.paths import data_dir
from cloudproof.train import load_model

OTSU_WINDOW = 9
INDEX_THRESHOLD = 0.1


def summary(score: WaterScore) -> dict[str, float]:
    return {"iou": round(score.iou, 4), "precision": round(score.precision, 4), "recall": round(score.recall, 4)}


def join(parts: list[ImageSet]) -> ImageSet:
    return ImageSet(
        [name for part in parts for name in part.names],
        *(torch.cat([getattr(part, key) for part in parts]) for key in ("radar", "camera", "label")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the final models on test images and unseen floods.")
    parser.add_argument("--runs", type=Path, default=data_dir() / "runs" / "final")
    parser.add_argument("--output", type=Path, default=Path("results/scores.json"))
    args = parser.parse_args()

    loaded = {part: load_part(data_dir(), part) for part in PARTS}
    india = [part.select([name for name in part.names if name.startswith("India_")]) for part in loaded.values()]
    places = {"test": loaded["test"], "bolivia": loaded["bolivia"], "india": join([part for part in india if len(part)])}
    places = {place: images.to("cuda") for place, images in places.items()}
    noise = {place: image_noise(images) for place, images in places.items()}

    threshold = radar_threshold(loaded["train"].to("cuda"), OTSU_WINDOW)
    report = {"images": {place: len(images) for place, images in places.items()}, "baselines": {}, "runs": {}}
    for place, images in places.items():
        radar = summary(score_radar(images, threshold, OTSU_WINDOW))
        report["baselines"].setdefault("otsu", {})[place] = {level: radar for level in LEVELS}
        report["baselines"].setdefault("mndwi", {})[place] = {
            level: summary(score_index(images, noise[place], level, INDEX_THRESHOLD)) for level in LEVELS
        }
    for path in sorted(args.runs.glob("*.pt")):
        config, model = load_model(path, "cuda")
        scored = ("india",) if config.holdout else ("test", "bolivia")
        report["runs"][path.stem] = {
            place: {level: summary(score) for level, score in score_levels(model, places[place], noise[place], config.threshold).items()}
            for place in scored
        }
        print(path.stem, {p: [v["iou"] for v in s.values()] for p, s in report["runs"][path.stem].items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
