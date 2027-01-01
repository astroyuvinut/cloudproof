# CloudProof

Water mapping from satellite images that keeps working under cloud.

Clouds block optical satellites, and floods happen when it is cloudy. Radar sees through cloud but is noisy. CloudProof trains small models on optical images, radar images and both, then measures how much radar helps as cloud cover rises from 0% to 100%.

![Water IoU on the test images as cloud cover rises, for camera only, radar only and both](figures/cloud_curve.png)

## Results

Water IoU on 90 test images, as mean ± standard deviation over 3 seeds. The test images were scored once, after all choices were made on the validation images.

| Method | Clear sky | 50% cloud | 100% cloud |
| --- | --- | --- | --- |
| Otsu threshold on radar, no learning | 0.58 | 0.58 | 0.58 |
| MNDWI water index on camera, no learning | 0.77 | 0.42 | 0.00 |
| Camera only | 0.84 ± 0.01 | 0.71 ± 0.00 | 0.00 ± 0.00 |
| Radar only | 0.64 ± 0.02 | 0.64 ± 0.02 | 0.64 ± 0.02 |
| **Both** | 0.84 ± 0.01 | **0.79 ± 0.01** | **0.67 ± 0.00** |
| Both, trained without clouds | 0.84 ± 0.00 | 0.44 ± 0.05 | 0.04 ± 0.01 |

- Under clear sky, radar adds nothing. At 50% cloud it adds 0.08. Under full cloud it is the difference between 0.67 and no map at all.
- Having radar is not enough. A model with both sensors that never saw clouds in training drops to 0.04 under full cloud.

### Floods the models never saw

| Method | Bolivia, clear | Bolivia, 100% cloud | India, clear | India, 100% cloud |
| --- | --- | --- | --- | --- |
| Otsu threshold on radar | 0.71 | **0.71** | 0.53 | **0.53** |
| Camera only | **0.82 ± 0.01** | 0.00 ± 0.00 | **0.77 ± 0.00** | 0.00 ± 0.00 |
| Radar only | 0.56 ± 0.02 | 0.56 ± 0.02 | 0.51 ± 0.01 | 0.51 ± 0.01 |
| Both | 0.64 ± 0.04 | 0.51 ± 0.10 | 0.74 ± 0.00 | 0.50 ± 0.01 |

The combined model does not carry over well to new places. In India it beats camera only once clouds reach 25%, but in Bolivia it trails camera only until cloud reaches 75%. Under full cloud, a simple radar threshold beats every trained model in both places. The threshold was set on training images that include India, so its India score is not fully unseen, and its lead there is small: 0.53 against 0.51 for the best trained model.

Part of the Bolivia drop has a known cause. Two of its 15 images have a strip of missing radar, which the loader fills with zeros. Filling the strip with typical radar values instead raised the IoU on those two images for all three seeds, in one case from 0.08 to 0.78. This was found on test data, so the scores above are left unchanged.

All cloud levels are in [results/tables.md](results/tables.md).

## Where it fails

![Five images with their labels and the errors of the combined model](figures/failures.png)

Results are for the first seed of the combined model, with no added cloud.

1. **Ghana_866994:** real cloud hides the ground. Most of the missed water is bright in radar, like land, so the label may be wrong there.
2. **Paraguay_232281:** the shallow edge of the water fades into wet ground, and the model draws it too wide.
3. **Sri-Lanka_1049830:** haze covers the image, and the model marks hazy land as water.
4. **USA_595451:** the narrow river is missed, and land inside the river bend is marked as water.
5. **Bolivia_432776:** part of the radar is missing, and the model misses most of the water.

## Size and speed

One 512 x 512 image, on a laptop with an RTX 5060 and an AMD processor. Accuracy is on the validation images.

| Format | Size | CPU time | IoU, clear | IoU, 100% cloud |
| --- | --- | --- | --- | --- |
| ONNX | 23.9 MB | 93 ms | 0.822 | 0.668 |
| ONNX, INT8 | 7.1 MB | 93 ms | 0.794 | 0.618 |

INT8 makes the file 3.4 times smaller but no faster on this processor, and it costs 0.03 to 0.05 IoU. Use the full-precision file unless size matters most. PyTorch on the GPU takes 64 ms, and ranged from 30 to 68 ms between checks.

## Method

- **Data:** [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), 446 hand-labelled 512 x 512 images from 11 flood events, with Sentinel-1 radar and Sentinel-2 optical bands.
- **Model:** U-Net with an EfficientNet-B0 encoder, pretrained on ImageNet, with 6.3 million parameters. Radar and optical bands are stacked at the input.
- **Training:** 80% of training samples get artificial clouds, and one sensor is hidden in 20% of them.
- **Cloud test:** artificial clouds at 0, 25, 50, 75 and 100% cover. Their colour comes from real clouds in the training images.
- **Unseen floods:** Bolivia is held out by the official split. For India, separate models are trained without any Indian images and scored on all 68.
- **Choices:** 11 designs and the water cut-off were compared on validation images only. A gate that weighs the two sensors at each pixel helped with ResNet-18 but not with EfficientNet-B0, so the final model does not use it.
- **Score:** water IoU is the overlap between predicted and real water, divided by everything either one marks as water. Pixels are pooled across all images.

## Limits

- The labels cover all surface water, including normal rivers and lakes. This is water mapping, not flood detection.
- The labels were made with help from the optical images, which favours optical on clear days.
- The clouds are artificial. Real ones also bring haze and shadows.
- Pixels where either sensor has no data are skipped. This drops one labelled test image, `Paraguay_34417`, so scores are not directly comparable with published ones.

## Run it

Python 3.11 or later. Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your GPU first. Set `CLOUDPROOF_DATA` to choose where the data and models are stored.

```
pip install -e ".[train,dev]"
python -m cloudproof.download --download
python -m pytest
```

The download is 1.75 GB. To reproduce the results, run these in order. Training the 21 final models takes about 4 hours on an RTX 5060 laptop.

| Command | Purpose |
| --- | --- |
| `python -m cloudproof.train plans/tuning.json --runs RUNS/tuning` | Compare designs on validation images |
| `python -m cloudproof.train plans/final.json --runs RUNS/final` | Train the final models |
| `python -m cloudproof.final --runs RUNS/final` | Score test images and unseen floods |
| `python -m cloudproof.export RUNS/final/both-s0.pt` | Export to ONNX and INT8, then measure them |
| `python -m cloudproof.report plans/report.json --runs RUNS/final` | Build the charts, tables and page |

To map a larger scene to a GeoTIFF with water and confidence bands:

```
python -m cloudproof.scene MODEL.pt RADAR.tif OPTICAL.tif OUT.tif
```

Open `site/index.html` for the interactive page.

## Data credit

Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 210-211.
