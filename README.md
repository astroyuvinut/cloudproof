# CloudProof

Water mapping from satellite images that keeps working under cloud.

Clouds block optical satellites, and floods happen when it is cloudy. Radar sees through cloud but is noisy. CloudProof trains small models on optical images, radar images and both, then measures one thing: as cloud cover rises from 0% to 100%, how much does radar help?

![Radar, camera and water label for one image from India](figures/India_1017769.png)

## Status

The data pipeline, baselines, models, cloud test, export and scene mapping are in place. Model selection is under way on the validation images. The test images have not been scored, so no test results are reported here.

Validation scores for the baselines, which use no learning:

| Method | Clear sky | 50% cloud | Full cloud |
| --- | --- | --- | --- |
| Otsu threshold on radar VH | 0.53 | 0.53 | 0.53 |
| MNDWI water index on optical | 0.72 | 0.41 | 0.00 |

Scores are water IoU: the overlap between predicted and real water, divided by everything either one marks as water. Pixels are pooled across all images.

## Method

- **Data:** [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), 446 hand-labelled 512 x 512 images from 11 flood events, with Sentinel-1 radar and Sentinel-2 optical bands.
- **Models:** U-Nets with a pretrained encoder, for optical only, radar only and both. Fusion is either simple stacking or a gate that weighs the two sensors at each pixel.
- **Cloud test:** artificial clouds at 0, 25, 50, 75 and 100% cover. Their colour comes from real clouds in the training images.
- **Unseen floods:** Bolivia is held out by the official split. India is held out by training separate models without it.
- **Tuning:** validation images only.

## Limits

- The labels cover all surface water, including normal rivers and lakes. This is water mapping, not flood detection.
- The labels were made with help from the optical images, which favours optical on clear days.
- The clouds are artificial. Real ones also bring haze and shadows.
- Pixels where either sensor has no data are skipped. This drops one labelled test image, `Paraguay_34417`, so scores are not directly comparable with published ones.

## Run it

Python 3.11 or later. Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your GPU first. Set `CLOUDPROOF_DATA` to choose where the data is stored.

```
pip install -e ".[train,dev]"
python -m cloudproof.download --download
python -m pytest
python -m cloudproof.train plans/tuning.json
```

The download is 1.75 GB.

| Command | Purpose |
| --- | --- |
| `python -m cloudproof.plot India_1017769` | Plot radar, optical and label for one image |
| `python -m cloudproof.export MODEL.pt` | Export to ONNX and INT8, then measure size, speed and accuracy |
| `python -m cloudproof.scene MODEL.pt RADAR.tif OPTICAL.tif OUT.tif` | Map a large scene to a GeoTIFF with water and confidence bands |

Open `site/index.html` for the interactive page. Its river scene is a drawing until model results are added.

## Data credit

Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 210-211.
