# autofocus (Python)

Automatic image focal point detection: give it an image, get back the `(x, y)` of the most interesting area. Use the point to make smart crops and thumbnails that keep the subject in frame.

This is a Python/OpenCV port of the PHP library [freshleafmedia/autofocus](https://github.com/freshleafmedia/autofocus).

![astronaut result](results/astronaut.jpg)
![cat result](results/chelsea.jpg)

*Left to right: detected focal point, debug heat map, naive centre crop, crop centred on the focal point.* [See all results →](results/README.md)

## How it works

The detector picks the busiest part of the image, with a bias towards the centre:

1. **Greyscale**: drop the colour.
2. **Edge detection**: a light Gaussian blur, then a Sobel gradient. Textured, detailed areas become bright and flat areas become dark.
3. **Vignette**: darken the borders so the focus is pulled towards the centre.
4. **Segment**: split the image into a grid of `segment_size` × `segment_size` cells (20 px by default).
5. **Score**: each cell gets `0.85 × mean edge brightness + 0.15 × centre factor`.
6. **Pick**: return the midpoint of the highest-scoring cell.

## Install

```bash
pip install -r requirements.txt   # or: pip install -e .[dev]
```

## Usage

### Python

```python
import cv2
from autofocus import FocalPointDetector, crop_to_focus

img = cv2.imread("photo.jpg")
point = FocalPointDetector(segment_size=20).get_point(img)
print(point.x, point.y)

thumb = crop_to_focus(img, point, 300, 300)   # 300x300 crop centred on the subject
cv2.imwrite("thumb.jpg", thumb)
```

Other useful methods:

- `get_segments(img)` returns every scored cell, best first.
- `debug(img)` returns the heat-map image.

### Command line

```bash
python -m autofocus photo.jpg
python -m autofocus photo.jpg --debug heatmap.jpg --crop 300x300 thumb.jpg
```

If you installed it with `pip install -e .`, the `autofocus` command does the same thing.

## Project layout

```
autofocus/            the library
  detector.py         FocalPointDetector, Point, Segment, crop_to_focus
  cli.py              command-line interface
images/               sample images (public domain / CC0 / MIT, see images/SOURCES.md)
results/              generated result strips + results/README.md
scripts/
  fetch_images.py     downloads the sample images
  generate_results.py regenerates everything in results/
tests/                pytest suite
```

## Reproduce the results

```bash
python scripts/fetch_images.py       # only needed if images/ is empty
python scripts/generate_results.py   # writes results/*.jpg and results/README.md
pytest
```

## Results

| Image | Size | Focal point | Comment |
|---|---|---|---|
| owl.jpg | 350×525 | (170, 330) | On the owl's face |
| bench.jpg | 500×334 | (290, 150) | Within one segment of the PHP result |
| bike.jpg | 500×334 | (270, 150) | On the middle cyclist |
| astronaut.png | 512×512 | (190, 250) | On the suit collar, just below the face |
| chelsea.png | 451×300 | (170, 150) | On the cat's eye |
| coffee.png | 600×400 | (330, 250) | Between the cup and the spoon. The spoon's highlights pull it down |
| rocket.jpg | 640×427 | (330, 210) | On the rocket |
| camera.png | 512×512 | (290, 350) | **Failure case**: the tripod's sharp edges beat the person |

The cameraman image shows the main limitation. The detector measures *edge density*, not meaning, so a thin, high-contrast object can win over a face. For subject-aware results you would combine it with a face or saliency detector.

## Differences from the PHP version

- Edges come from a Sobel gradient instead of ImageMagick's `edgeImage`, and the vignette is an approximation of `vignetteImage`. Points usually land within one segment of the PHP output. For example, PHP gives owl (178, 325), bench (283, 157) and bike (262, 178).
- The grid steps by exactly `segment_size`. The PHP loop steps by `segment_size + 1`, which skips one row and column of pixels between neighbouring cells.
- Cell means are computed with an integral image instead of reading each pixel one at a time. The PHP version calls `getImagePixelColor` once per pixel. This port takes about 30–90 ms on the sample images.
- Extras: `crop_to_focus()`, `get_segments()`, BGRA/greyscale input, and a `--crop` CLI option.

## License

MIT. See [LICENSE](LICENSE). This port is based on freshleafmedia/autofocus © 2022 Freshleaf Media Ltd. Sample image licences are listed in [images/SOURCES.md](images/SOURCES.md).
