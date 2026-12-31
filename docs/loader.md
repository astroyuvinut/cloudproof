# Data loading

How `src/cloudproof/data.py` turns the raw files into training samples. The tests are in `tests/test_data.py`.

## 1. `read_split`

Each CSV row holds a radar file name and a label file name, with no header. It returns the image names in order: `India_7_S1Hand.tif` becomes `India_7`.

## 2. `without_event`

Drops every image from one flood event. The event is the part before the last underscore. This is how India is held out.

## 3. `scale_radar` and `scale_optical`

| Input | Clip to | Output |
| --- | --- | --- |
| Radar, decibels | -50 to 5 | 0 to 1 |
| Optical, stored reflectance | 0 to 10000 | 0 to 1 |

Both return `float32`. The limits are fixed, so nothing is learned from the test images.

## 4. `load_chip`

Reads the three files with `rasterio`.

| Field | Shape | Type |
| --- | --- | --- |
| `radar` | 2, H, W (VV, VH) | `float32` |
| `optical` | 13, H, W | `float32` |
| `label` | H, W | `int64` |

Some pixels have no usable input:

- **Missing radar:** a pixel is missing if either band is not finite. Missing values become 0 after scaling.
- **Empty camera:** a pixel is empty if all 13 stored bands are 0. One zero band is not enough.

The label becomes -1 in both cases, so every model is scored on the same pixels.

## 5. `WaterDataset`

`dataset[i]` returns a dictionary of tensors: `radar`, `optical` and `label`.

- `crop=None` returns the whole image. This is for validation and testing.
- `crop=256` returns a random square. This is for training. All three layers are cut at the same corner.
