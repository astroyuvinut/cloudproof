from pathlib import Path

import numpy as np
import torch

from cloudproof.cache import ImageSet
from cloudproof.clouds import cloud_noise
from cloudproof.export import export_int8, export_onnx, open_session, sample
from cloudproof.model import build_model


def test_onnx_matches_pytorch_and_int8_is_smaller(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model("both", "resnet18", "gated", weights=None).eval()
    full, small = tmp_path / "model.onnx", tmp_path / "model.int8.onnx"
    export_onnx(model, full)
    images = ImageSet(
        ["a", "b"], torch.rand(2, 2, 512, 512), torch.rand(2, 13, 512, 512), torch.zeros(2, 512, 512, dtype=torch.int8)
    )
    noise = cloud_noise([1, 2], 512)
    inputs = sample(images, noise, 0, 50)
    with torch.no_grad():
        expected = model(*(torch.from_numpy(inputs[name]) for name in ("radar", "camera"))).numpy()
    np.testing.assert_allclose(open_session(full).run(None, inputs)[0], expected, atol=1e-3)
    export_int8(full, small, images, noise, count=2)
    assert small.stat().st_size < 0.35 * full.stat().st_size
    assert np.isfinite(open_session(small).run(None, inputs)[0]).all()
