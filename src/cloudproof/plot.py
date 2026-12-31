import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from cloudproof.download import HAND_LABELLED
from cloudproof.paths import data_dir

RED, GREEN, BLUE = 4, 3, 2
LABELS = {-1: ("No data", "#8a8a8a"), 0: ("Not water", "#e9e4d8"), 1: ("Water", "#1f6f8b")}


def read(path: Path, bands: list[int]) -> np.ndarray:
    with rasterio.open(path) as source:
        return source.read(bands).astype("float32")


def stretch(image: np.ndarray) -> np.ndarray:
    low, high = np.nanpercentile(image, (2, 98))
    return np.nan_to_num(np.clip((image - low) / max(high - low, 1e-6), 0, 1))


def plot_chip(chip: str, root: Path, output: Path) -> None:
    folder = root / HAND_LABELLED
    vv, vh = read(folder / "S1Hand" / f"{chip}_S1Hand.tif", [1, 2])
    colour = read(folder / "S2Hand" / f"{chip}_S2Hand.tif", [RED, GREEN, BLUE])
    label = read(folder / "LabelHand" / f"{chip}_LabelHand.tif", [1])[0]

    figure, axes = plt.subplots(1, 4, figsize=(16, 4.8), layout="constrained")
    axes[0].imshow(stretch(vv), cmap="gray")
    axes[1].imshow(stretch(vh), cmap="gray")
    axes[2].imshow(np.moveaxis(stretch(colour), 0, -1))
    axes[3].imshow(label, cmap=ListedColormap([c for _, c in LABELS.values()]), vmin=-1, vmax=1, interpolation="nearest")
    for axis, title in zip(axes, ("Radar VV", "Radar VH", "Camera, true colour", "Label")):
        axis.set_title(title)
        axis.set_axis_off()
    handles = [Patch(facecolor=c, edgecolor="#555555", label=name) for name, c in LABELS.values()]
    axes[3].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncols=3, frameon=False)
    figure.suptitle(chip)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot radar, camera and label for one image.")
    parser.add_argument("chip", help="image name, such as India_103447")
    parser.add_argument("--dir", type=Path, default=data_dir(), help="where the data is stored")
    parser.add_argument("--output", type=Path, help="where to save the picture")
    args = parser.parse_args()
    output = args.output or Path("figures") / f"{args.chip}.png"
    plot_chip(args.chip, args.dir, output)
    print(output)


if __name__ == "__main__":
    main()
