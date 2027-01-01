import argparse
import json
import math
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from cloudproof.cache import ImageSet, load_part
from cloudproof.clouds import LEVELS, fixed_clouds
from cloudproof.evaluate import image_noise, predict
from cloudproof.metrics import WaterScore
from cloudproof.paths import data_dir
from cloudproof.train import load_model

SIZE = 512


class TrainingImages(CalibrationDataReader):
    def __init__(self, images: ImageSet, noise: torch.Tensor, count: int) -> None:
        rows = np.linspace(0, len(images) - 1, count).astype(int)
        self.samples = iter(
            [
                sample(images, noise, int(row), LEVELS[index % len(LEVELS)])
                for index, row in enumerate(rows)
            ]
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.samples, None)


def sample(images: ImageSet, noise: torch.Tensor, row: int, level: int) -> dict[str, np.ndarray]:
    rows = slice(row, row + 1)
    camera = fixed_clouds(images.camera[rows].float(), level, noise[rows])
    return {"radar": images.radar[rows].float().numpy(), "camera": camera.numpy()}


def export_onnx(model: torch.nn.Module, path: Path) -> None:
    images = (torch.rand(1, 2, SIZE, SIZE), torch.rand(1, 13, SIZE, SIZE))
    torch.onnx.export(
        model, images, path, input_names=["radar", "camera"], output_names=["logits"],
        opset_version=18, dynamo=True, external_data=False, verbose=False,
    )


def export_int8(source: Path, target: Path, images: ImageSet, noise: torch.Tensor, count: int = 50) -> None:
    prepared = target.with_suffix(".prepared.onnx")
    quant_pre_process(str(source), str(prepared))
    quantize_static(
        str(prepared), str(target), TrainingImages(images, noise, count),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )
    prepared.unlink()


def open_session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def score_session(session: ort.InferenceSession, images: ImageSet, noise: torch.Tensor, level: int, threshold: float) -> float:
    score = WaterScore()
    for row in range(len(images)):
        logits = session.run(None, sample(images, noise, row, level))[0]
        score.add(torch.from_numpy(logits[:, 0] > math.log(threshold / (1 - threshold))), images.label[row : row + 1])
    return score.iou


def median_ms(step: Callable[[], object], repeats: int = 40, warmup: int = 8) -> float:
    for _ in range(warmup):
        step()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        times.append(time.perf_counter() - start)
    return round(1000 * float(np.median(times)), 1)


def gpu_ms(path: Path) -> float:
    model = load_model(path, "cuda")[1].to(memory_format=torch.channels_last)
    radar, camera = torch.rand(1, 2, SIZE, SIZE, device="cuda"), torch.rand(1, 13, SIZE, SIZE, device="cuda")

    def step() -> None:
        predict(model, radar, camera)
        torch.cuda.synchronize()

    return median_ms(step)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a model to ONNX and INT8, then measure size, speed and accuracy.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--part", default="valid", choices=("valid", "test"), help="images to score")
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    args = parser.parse_args()

    full, small = args.model.with_suffix(".onnx"), args.model.with_suffix(".int8.onnx")
    config, model = load_model(args.model)
    export_onnx(model, full)
    train = load_part(data_dir(), "train")
    rows = train.names[:: max(len(train) // 50, 1)]
    chosen = train.select(rows)
    export_int8(full, small, chosen, image_noise(chosen), count=len(chosen))

    images = load_part(data_dir(), args.part)
    noise = image_noise(images)
    probe = sample(images, noise, 0, 0)
    report = {"part": args.part, "processor": platform.processor(), "gpu_ms": gpu_ms(args.model)}
    for name, path in (("onnx", full), ("int8", small)):
        session = open_session(path)
        report[name] = {
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "cpu_ms": median_ms(lambda: session.run(None, probe)),
            "iou": {level: round(score_session(session, images, noise, level, config.threshold), 4) for level in args.levels},
        }
    args.model.with_suffix(".export.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
