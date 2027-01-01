import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from PIL import Image

from cloudproof.cache import ImageSet, load_part
from cloudproof.clouds import LEVELS, fixed_clouds
from cloudproof.data import IGNORE
from cloudproof.evaluate import image_noise, predict
from cloudproof.final import join
from cloudproof.metrics import WaterScore
from cloudproof.paths import data_dir
from cloudproof.plot import BLUE, GREEN, LABELS, RED, stretch
from cloudproof.train import Config, load_model

COLOURS = {"camera": "#d95926", "radar": "#9085e9", "both": "#199e70"}
NAMES = {"camera": "Camera only", "radar": "Radar only", "both": "Camera and radar"}
WATER, LAND = (141, 180, 192), (18, 27, 31)


def seeds(report: dict, group: str, place: str, level: int) -> list[float]:
    runs = [run for name, run in report["runs"].items() if name.rsplit("-s", 1)[0] == group]
    return [run[place][str(level)]["iou"] for run in runs]


def spread(values: list[float]) -> dict[str, float]:
    return {"mean": round(mean(values), 4), "sd": round(stdev(values), 4) if len(values) > 1 else 0.0}


def main_chart(report: dict, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for key, colour in COLOURS.items():
        points = [spread(seeds(report, key, "test", level)) for level in LEVELS]
        middle = np.array([point["mean"] for point in points])
        width = np.array([point["sd"] for point in points])
        axis.fill_between(LEVELS, middle - width, middle + width, color=colour, alpha=0.18, linewidth=0)
        axis.plot(LEVELS, middle, color=colour, linewidth=2.2, marker="o", markersize=6, label=NAMES[key])
    axis.set(xlabel="Cloud cover (%)", ylabel="Water IoU", xticks=LEVELS, xlim=(-2, 102), ylim=(0, 1))
    axis.set_title("Water found as clouds cover the camera", loc="left")
    axis.grid(axis="y", color="#d9dfe1", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower left")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def cell(point: dict[str, float]) -> str:
    return f"{point['mean']:.2f}" + (f" ± {point['sd']:.2f}" if "sd" in point else "")


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def write_tables(report: dict, speed: dict, tuning: Path, output: Path) -> None:
    names = {"camera": "Camera only", "radar": "Radar only", "both": "Both", "both-plain": "Both, trained without clouds"}
    baselines = {"otsu": "Otsu threshold on radar", "mndwi": "MNDWI on camera"}
    header = ["Method", *(f"{level}% cloud" for level in LEVELS)]
    sections = []
    for place, title in (("test", "Test images"), ("bolivia", "Bolivia"), ("india", "India")):
        rows = [
            [name, *(f"{report['baselines'][key][place][str(level)]['iou']:.2f}" for level in LEVELS)]
            for key, name in baselines.items()
        ]
        for key, name in names.items():
            group = f"india-{key}" if place == "india" else key
            if seeds(report, group, "india" if place == "india" else "test", 0):
                rows.append([name, *(cell(spread(seeds(report, group, place, level))) for level in LEVELS)])
        sections.append(f"## {title} ({report['images'][place]} images)\n\n{table(header, rows)}")
    formats = [
        [name, f"{speed[key]['size_mb']}", f"{speed[key]['cpu_ms']}", *(f"{score:.3f}" for score in speed[key]["iou"].values())]
        for key, name in (("onnx", "ONNX"), ("int8", "ONNX, INT8"))
    ]
    levels = [f"IoU at {level}%" for level in speed["onnx"]["iou"]]
    sections.append(f"## Export ({speed['part']} images)\n\n{table(['Format', 'Size (MB)', 'CPU (ms)', *levels], formats)}\n\nGPU: {speed['gpu_ms']} ms.")
    runs = [json.loads(path.read_text()) for path in sorted(tuning.glob("*.json"))]
    rows = [
        [run["name"], *(f"{score:.3f}" for score in run["valid_iou"].values()), f"{run['valid_mean_iou']:.3f}", f"{run['parameters'] / 1e6:.1f}"]
        for run in sorted(runs, key=lambda run: -run["valid_mean_iou"])
    ]
    sections.append(f"## Tuning (validation images)\n\n{table([*header, 'Mean', 'Parameters (M)'], rows)}")
    output.write_text("\n\n".join(["# Results", "Scores are water IoU, as mean ± standard deviation over 3 seeds.", *sections]) + "\n", encoding="utf-8", newline="\n")


def picture(array: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, quality=84, method=6)
    return f"data/{path.parent.name}/{path.name}"


def pixels(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0, 1) * 255).astype("uint8")


def colour_view(camera: torch.Tensor) -> np.ndarray:
    rgb = camera[[RED - 1, GREEN - 1, BLUE - 1]].float().cpu().numpy()
    return pixels(np.moveaxis(np.clip(rgb / 0.32, 0, 1) ** 0.8, 0, -1))


def water_view(chance: torch.Tensor, threshold: float) -> np.ndarray:
    water = (chance > threshold).cpu().numpy()[..., None]
    return np.where(water, WATER, LAND).astype("uint8")


@torch.inference_mode()
def site_scene(name: str, title: str, images: ImageSet, noise: torch.Tensor, models: dict, folder: Path) -> dict:
    row = images.names.index(name)
    rows = slice(row, row + 1)
    radar = images.radar[rows].float()
    scene = {"name": title, "camera": {}, "maps": {key: {} for key in COLOURS}}
    vv = pixels(stretch(radar[0, 0].cpu().numpy()))
    scene["radar"] = picture(vv, folder / name / "radar.webp")
    label = images.label[row].cpu().numpy()
    truth = np.select([(label == 1)[..., None], (label == 0)[..., None]], [WATER, LAND], (90, 101, 106)).astype("uint8")
    scene["label"] = picture(truth, folder / name / "label.webp")
    for level in LEVELS:
        camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
        scene["camera"][level] = picture(colour_view(camera[0]), folder / name / f"camera-{level}.webp")
        for key, (config, model) in models.items():
            chance = predict(model, radar, camera)[0]
            scene["maps"][key][level] = picture(water_view(chance, config.threshold), folder / name / f"{key}-{level}.webp")
    return scene


def site_results(report: dict, scenes: list[dict], latency: float | None) -> dict:
    curve = {
        key: [{"cloud": level, **spread(seeds(report, key, "test", level))} for level in LEVELS] for key in COLOURS
    }
    columns = {"clear": ("test", 0), "cloudy": ("test", 100)}
    unseen = {f"{place}{suffix}": (place, level) for place in ("bolivia", "india") for suffix, level in (("Clear", 0), ("Cloudy", 100))}
    methods = {}
    for key in ("otsu", "mndwi"):
        methods[key] = {
            column: {"mean": report["baselines"][key][place][str(level)]["iou"]}
            for column, (place, level) in (columns | unseen).items()
        }
    for key in COLOURS:
        methods[key] = {
            column: spread(seeds(report, f"india-{key}" if place == "india" else key, place, level))
            for column, (place, level) in (columns | unseen).items()
        }
    return {"scenes": scenes, "curve": curve, "methods": methods, "latencyMs": latency}


def image_scores(
    config: Config, model: torch.nn.Module, images: ImageSet, noise: torch.Tensor, level: int
) -> list[tuple[float, int, str]]:
    ranked = []
    for row, name in enumerate(images.names):
        rows = slice(row, row + 1)
        camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
        score = WaterScore()
        score.add(predict(model, images.radar[rows].float(), camera) > config.threshold, images.label[rows])
        wrong = score.false_alarm + score.miss
        if not math.isnan(score.iou):
            ranked.append((score.iou, wrong, name))
    return ranked


def failure_figure(
    config: Config, model: torch.nn.Module, images: ImageSet, noise: torch.Tensor, names: list[str], level: int, output: Path
) -> None:
    figure, axes = plt.subplots(len(names), 4, figsize=(12, 3.05 * len(names)), layout="constrained")
    errors = ListedColormap(["#8a8a8a", "#e9e4d8", "#1f6f8b", "#d95926", "#c98500"])
    for line, name in zip(axes, names):
        row = images.names.index(name)
        rows = slice(row, row + 1)
        camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
        water = (predict(model, images.radar[rows].float(), camera)[0] > config.threshold).cpu().numpy()
        label = images.label[row].cpu().numpy()
        result = np.select([label == IGNORE, water & (label == 1), water & (label == 0), ~water & (label == 1)], [0, 2, 3, 4], 1)
        line[0].imshow(stretch(images.radar[row, 0].float().cpu().numpy()), cmap="gray")
        line[1].imshow(colour_view(images.camera[row]))
        line[2].imshow(label, cmap=ListedColormap([colour for _, colour in LABELS.values()]), vmin=-1, vmax=1, interpolation="nearest")
        line[3].imshow(result, cmap=errors, vmin=0, vmax=4, interpolation="nearest")
        line[0].set_ylabel(name)
        for axis in line:
            axis.set_xticks([])
            axis.set_yticks([])
    for axis, title in zip(axes[0], ("Radar VV", "Camera, no added cloud", "Label", "Result")):
        axis.set_title(title)
    keys = ("No data", "Correct land", "Correct water", "False water", "Missed water")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=errors(index), edgecolor="#555555") for index in range(5)]
    figure.legend(handles, keys, loc="outside lower center", ncols=5, frameon=False)
    figure.savefig(output, dpi=90)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn scores into the chart, failure pictures and page results.")
    parser.add_argument("settings", type=Path, help="JSON with the scenes and failures to show")
    parser.add_argument("--scores", type=Path, default=Path("results/scores.json"))
    parser.add_argument("--runs", type=Path, default=data_dir() / "runs" / "final")
    args = parser.parse_args()

    report = json.loads(args.scores.read_text())
    settings = json.loads(args.settings.read_text())
    figures = Path("figures")
    figures.mkdir(exist_ok=True)
    main_chart(report, figures / "cloud_curve.png")

    images = {part: load_part(data_dir(), part).to("cuda") for part in ("test", "bolivia")}
    noise = {part: image_noise(part_images) for part, part_images in images.items()}
    models = {key: load_model(args.runs / f"{key}-s0.pt", "cuda") for key in COLOURS}
    everything = join(list(images.values()))
    failure_figure(*models["both"], everything, image_noise(everything), settings["failures"], 0, figures / "failures.png")
    site = Path("site/data")
    scenes = [
        site_scene(item["image"], item["title"], images[item["part"]], noise[item["part"]], models, site)
        for item in settings["scenes"]
    ]
    exported = json.loads((args.runs / "both-s0.export.json").read_text())
    args.scores.with_name("speed.json").write_text(json.dumps(exported, indent=2) + "\n", newline="\n")
    write_tables(report, exported, args.runs.parent / "tuning", args.scores.with_name("tables.md"))
    results = site_results(report, scenes, exported["gpu_ms"])
    (site / "results.js").write_text(f"window.CLOUDPROOF_RESULTS = {json.dumps(results, indent=2)};\n", newline="\n")


if __name__ == "__main__":
    main()
