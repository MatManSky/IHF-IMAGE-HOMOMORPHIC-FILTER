# IHF-IMAGE-HOMOMORPHIC-FILTER

**English** / [Русский](README.md)

## Homomorphic image filtering using arbitrary-precision arithmetic

**Version**: `python -c "import homomorphic; print(homomorphic.__version__)"`

**Install**: `pip install homomorphic` — from PyPI; `pip install -e .` — from
source (see [docs/INSTALL.md](docs/INSTALL.md))

![Homomorphic filter stages](docs/homomorphic_schema_en.png)

## Installation

```bash
python -m venv .venv              # Windows (PowerShell)
python3 -m venv .venv             # Linux / macOS

.venv\Scripts\Activate.ps1        # activate: Windows (PowerShell)
source .venv/bin/activate         # activate: Linux / macOS

pip install -r requirements.txt
```

The run and test commands below assume an activated environment
(`python` works on every OS inside it). Details and system dependencies
(`libgmp`, `libmpfr`, `libmpc`) — see
[docs/INSTALL.md](docs/INSTALL.md).

## Running

```bash
pip install -e ".[test]"          # pytest and flake8 for running tests
python -m pytest tests -q         # 272 tests
python tests/test_all.py          # same without pytest (stdlib only)
python examples/bw_image.py       # Grayscale photo
python examples/color_image_ycbcr.py # Color photo (YCbCr)
python examples/color_image.py    # Color photo (RGB)
python examples/color_change_lum.py # illumination -> neutral white light
```

If `pytest` is missing (`No module named pytest`), run
`pip install -e ".[test]"` (or `pip install pytest`), or use
`python tests/test_all.py` — the tests work without pytest as well.

## Command line

After `pip install -e .` the `homomorphic` command is available (or use
`python -m homomorphic` without installation):

```bash
homomorphic examples/pic1.png --use-float64                    # grayscale, float64
homomorphic examples/pic3_small.png --mode ycbcr --use-float64 # color, luma Y only
```

Full CLI guide: [docs/console.md](docs/console.md).

## Usage

### Synthetic image matrix
```python
from homomorphic.image import create_image
from homomorphic.filter import homomorphic_filter

# E — illumination (int 1..255), R — reflectance (float (R_MIN, 1]), I = E·R
e, r, i = create_image("const", "chess", 64, 64)

# LF suppression, HF emphasis
f = homomorphic_filter(lf_gain=0.5, hf_gain=2.0)
filtered = f.apply(i)
```

### Grayscale photo
```python
from homomorphic.photo import photo_filter, read_gray, write_gray

photo = read_gray("examples/pic1.png")           # float64 (n, m), zeros included
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0)  # pad="reflect" by default
write_gray("out.png", f.to_uint8(f.apply(photo)))
```
### Color photo

Three processing modes (`mode`):

| Mode | What is filtered | Notes |
|---|---|---|
| `"rgb"` (default) | each channel R, G, B independently | only way to change **color temperature** (per-channel gains) |
| `"ycbcr"` | luma `Y` only (ITU-R BT.601) | `Cb/Cr` preserved **exactly**; MPFR or float64 (`use_float64=True`); stretch by luma `output="percentile_ycbcr"` |
| `"rct"` | `Y''` only (ISO/IEC 21122) | **fully reversible** (round-trip 0 LSB); luma weights (0.25/0.50/0.25) differ from BT.601; MPFR or float64 (`use_float64=True`) |

#### Per-channel RGB

```python
from homomorphic.photo import photo_filter, read_rgb, write_rgb
from homomorphic.color_filter import color_homomorphic_filter

photo = read_rgb("examples/pic3_small.png")  # float64 (n, m, 3 or 4), RGB or RGBA; alpha preserved

# Gains: scalar or one value per channel (R, G, B)
f = color_homomorphic_filter(lf_gain=(0.99, 1.0, 1.01), hf_gain=1.0, pad="reflect")
write_rgb("out.png", photo_filter.to_uint8(f.apply(photo)))
```

Per-channel `lf_gain` modulates illumination (the color of the light), while `hf_gain` modulates reflectance (fine detail), in accordance with the model `I = E·R`: in the logarithmic domain, low frequencies correspond to `E` and high frequencies to `R`.

Colder: `(0.99, 1.0, 1.01)`. Warmer: `(1.01, 1.0, 0.99)`.  
`make_colder(image, strength=0.01)` / `make_warmer(image, strength=0.01)` — wrappers with `strength >= 0` check.

Channels are processed sequentially or in parallel (pool of three processes):

```python
f.apply(photo, parallel=True)    # parallel only
f.apply(photo, parallel=False)   # sequential only
f.apply(photo)                   # None — auto from 128×128 px per channel
```

Results are **bit-identical**. By default the output uses the fast path
(`exp2` in float64 with an exact mpfr fallback); `use_mpfr=True` keeps the
whole channel pipeline in MPFR — the same path as in `"ycbcr"`/`"rct"`
with `use_float64=False`.
For a fast float64 pipeline of the whole filter see `use_float64=True` below.

### White balance (`processing.py`)

Functions `white_balance`, `white_balance_gains`
adjust low-frequency gains using a ROI of neutral material
(white paper, gray card) or the whole frame (automatic mode).

```python
import numpy as np
from homomorphic.processing import white_balance, white_balance_gains, gray_world
from homomorphic.photo import read_rgb, photo_filter

photo = read_rgb("examples/pic3_small.png")

# WB by known ROI: white sheet = brightest 60% of the frame
gray = photo.mean(axis=2)
mask = gray >= np.percentile(gray, 40)
out = white_balance(photo, mask=mask, d0=30.0)

# Auto-WB: no scene knowledge, same information volume as gray-world
out_auto = white_balance(photo, mask=None, d0=30.0)

# Gains only (no filter pass)
gains = white_balance_gains(photo, mask)
```

**The `mask` parameter — ROI of neutral material:**

| `mask` | Behavior | When to use |
|---|---|---|
| `None` | Whole frame (auto-mode) | Arbitrary photo, no scene knowledge |
| `bool(n, m)` | Specified pixels are treated as neutral | White sheet / gray card in the photo |

### Illumination replacement (`make_E`)

`make_E` substitutes a target low-frequency map (illumination `E`) while
keeping the details (`R`): `I' = E_target · R`. Per-channel (RGB).

```python
from homomorphic.processing import make_E
from homomorphic.photo import read_rgb, photo_filter

photo = read_rgb("examples/pic3_small.png")

# Illumination of point (x, y) spread over the whole frame
out = make_E(photo, mode="pixel", x=452, y=484)

# Neutral white light: reference (brightness mask) -> white_level
out = make_E(photo, mode="neutral", white_level=245.0)

# Same in the fast float64 path and/or via DCT
out = make_E(photo, mode="neutral", use_float64=True, transform="dct")
```

| Mode | `E_target` | Result |
|---|---|---|
| `"pixel"` | `E[y, x]` per channel | light of point `(x, y)` over the frame |
| `"neutral"` | light colour — WB by reference, level → `white_level` | white light: neutral reference, R colour kept |

Parameters: `mask` (white reference ROI; `None` — brightness percentile
mask `mask_percentile`, default 60), `white_level` (default 245), filters
`lf_filter`/`hf_filter` (default Gaussian `lp_gaussian`/`hp_gaussian`),
`d0`, `order`, `pad`, `window`. Returns `int64` not limited to 0..255 —
use `photo_filter.to_uint8` before saving.

E and R maps are separated by a **single forward FFT per channel**:
LPF and HPF of the same family complement each other to unity
(HP = 1 − LP), so the second map is obtained by subtraction in the
log2 domain (`homomorphic_filter.split`).


#### Luma modes: YCbCr and RCT

In these modes, gains must be **scalar** (applied to the luma channel only):

```python
from homomorphic.photo import photo_filter, read_rgb, write_rgb
from homomorphic.color_filter import color_homomorphic_filter

photo = read_rgb("examples/pic3_small.png")

# BT.601: filter Y, Cb/Cr preserved exactly
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="ycbcr",
                             pad="reflect")
out = f.apply(photo)
write_rgb("out.png", photo_filter.to_uint8(out, output="percentile_ycbcr"))

# RCT: filter Y'', Cr''/Cb'' preserved, transformation reversible
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="rct",
                             pad="reflect")
write_rgb("out.png", photo_filter.to_uint8(f.apply(photo),
                                           output="percentile_ycbcr"))
```

### Conversion to N-bit integer (`to_uint8`, `to_uint10`, `to_uint12`, `to_uint16`)

The result of `apply` is not bounded to `0..255`, so conversion is required before saving:

| Output mode | What it does |
|---|---|
| `"percentile"` (default) | Linear stretch of percentiles to the upper bound |
| `"percentile_ycbcr"` | Stretch by luma Y (for `"ycbcr"`/`"rct"` modes) |
| `"no"` | Clipping only (filter already performs rounding) |
| `"gamma"` | Gamma correction after normalization to `[0, 1]` |
| `"srgb"` | Exact IEC 61966-2-1 transfer function (linear toe + power 2.4) |

```python
photo_filter.to_uint8(filtered)                                    # percentile stretch
photo_filter.to_uint8(filtered, output="no")                       # keep values as-is
photo_filter.to_uint8(filtered, output="gamma", gamma=1.8, low=0.5, high=99.5)
photo_filter.to_uint8(filtered, output="srgb")                     # standard sRGB tone curve
```

Output modes differ only in the upper bound `0..2^bits-1`; the formulas are shared. An unknown mode, or a parameter belonging to another mode, raises `ValueError` with a list of available options.

For a color frame, percentiles are computed jointly across all channels.

#### Color at 10/12/16 bits

Color frames are written at high bit depths the same way as grayscale:

```python
from homomorphic.color_filter import color_homomorphic_filter
from homomorphic.photo import photo_filter, read_rgb, write_rgb

photo = read_rgb("examples/pic3_small.png")            # 8 bits
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0,
                             mode="ycbcr", pad="reflect")
u12 = photo_filter.to_uint12(f.apply(photo), output="percentile_ycbcr")
write_rgb("out12.png", u12, bits=12)                   # 16-bit PNG

back = read_rgb("out12.png", bits=12)                  # values 0..4095
```

PNG has no native 10/12-bit mode: values are stored in the high bits of a
16-bit container (as in `write_gray`), and `read_rgb(..., bits=...)` removes
the shift. Pillow neither writes 16-bit RGB nor reads it exactly (only the
high 8 bits), so the container is implemented in `photo.py`; high bit depths
are available for PNG only. Alpha is kept in its source scale; when changing
the alpha bit depth, pass the multiplier via `alpha_scale` to `to_uintN`
(e.g. `257` for 8 → 16 bits).

Files are annotated with ancillary chunks per the W3C PNG 3rd Edition
(2025 W3C Recommendation, §11.3.2): `sBIT` records the number of significant
bits, so any third-party decoder can recover the 10/12-bit values with a
right shift (§13.12); `gAMA 45455` specifies the transfer characteristic,
and color types additionally get `sRGB` (perceptual rendering intent).
On read, the CRC32 of every chunk is verified (§5.5), IHDR dimensions and
the pixel limit (`MAX_PIXELS`, decompression-bomb guard, §13.3) are checked.
Reading 8-bit files applies EXIF orientation (CIPA DC-008, tag 274), so
phone photos no longer come in rotated.

The output mode `output="srgb"` implements the exact piecewise IEC
61966-2-1 transfer function (linear toe segment + power 2.4) instead of
the plain 2.2 gamma approximation.

### Denoising (bilateral filter and adaptive median AMF)

Two methods are available (`denoise_method`):

- `"bilateral"` (default) — bilateral filter (Tomasi & Manduchi, 1998):
  a neighbor's weight is the product of a distance-based Gaussian
  (`sigma_space`) and an intensity-based Gaussian (`sigma_range`). Good for
  Gaussian noise, preserves edges;
- `"adaptive_median"` — adaptive median filter AMF (Hwang & Haddad, 1995)
  for impulse “salt and pepper” noise: the window starts at 3×3 and grows up
  to `(2·max_radius+1)²` (`max_radius` defaults to 3) until the median lies
  strictly inside the window range (level A); then a pixel outside the range
  is replaced by the median, while a pixel inside is kept (level B). On a
  perfectly flat region with only one impulse polarity the median lies on the
  window boundary, and the classical AMF keeps the pixel unchanged. A color
  frame is filtered component-wise; for RGBA the alpha channel is unchanged.

Both methods are computed in float64 — MPFR is redundant here. Disabled by
default (`DENOISE_DEFAULT = False`).

The methods can be **combined**: `denoise_method` accepts the string
`"bilateral+adaptive_median"` (joined by `+`) or a tuple/list of names,
e.g. `("adaptive_median", "bilateral")`. Methods are applied in order (the
order affects the result), duplicates are removed; parameters of both
methods are passed in one call (`radius`, `sigma_space`, `sigma_range`,
`max_radius`), while keys foreign to the selected set raise `ValueError`.
The combination works at all positions (`before`, `after`,
`before_and_after`) and in color luma modes (`ycbcr`, `rct`).

**Three ways to connect the filter.**

**1. Standalone function after output:**

```python
from homomorphic.photo import (photo_filter, denoise, adaptive_median,
                               read_gray, write_gray)

out = photo_filter.to_uint8(filtered)
write_gray("out.png", denoise(out, True))                          # bilateral
write_gray("out.png", denoise(out, True, radius=3, sigma_range=25.0))
write_gray("out.png", denoise(out, True, method="adaptive_median",
                              max_radius=3))
write_gray("out.png", denoise(out, True,
                              method="bilateral+adaptive_median",
                              radius=3, sigma_range=25.0, max_radius=3))
write_gray("out.png", adaptive_median(out, max_radius=3))          # directly
```

**2. Via `process()` — choose method and position relative to the
homomorphic filter:**

```python
from homomorphic.photo import photo_filter, read_gray, write_gray

photo = read_gray("examples/pic1.png")
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0,
                 denoise=True, filter_place="before",
                 denoise_method="adaptive_median", denoise_max_radius=3)
write_gray("out.png", f.process(photo))
write_gray("out12.png", f.process(photo, bits=12))  # sigma_range scales
```

`filter_place` accepts four values:

| Position | What it does |
|---|---|
| `"off"` | denoising is not applied |
| `"before"` | **before** the homomorphic filter, in the input scale |
| `"after"` (default) | **after** output, in the `0..2^bits−1` scale |
| `"before_and_after"` | on both sides |

Position and flag can be overridden at call:
`f.process(photo, denoise=True, filter_place="before")`.

**3. In color luma modes** — denoise is available in `"ycbcr"` and `"rct"`,
where only luma is filtered (in `"rgb"` — `ValueError`, because
per-channel filtering destroys the boundaries that the bilateral weight
protects):

```python
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="ycbcr",
                             denoise=True, filter_place="before",
                             denoise_method="adaptive_median",
                             denoise_max_radius=3)
out = f.apply(photo)
write_rgb("out.png", photo_filter.to_uint8(out, output="percentile_ycbcr"))
```

**Parameters:** for bilateral, `radius` is the half-window size, the frame is
processed with a `(2·radius+1)²` window; `sigma_space` — in pixels;
`sigma_range` — in output scale counts (15 for 8-bit, ~3850 for 16). For
adaptive_median, `max_radius` is the maximum half-window size (3 → windows
3×3, 5×5, 7×7).

### Debugging
`apply_info` prints every pipeline stage line by line:
```python
homomorphic_filter("lp_gaussian", "hp_gaussian", 0.5, 2.0).apply_info(i)
```

## Filters, Padding, Windows

Filter types (`filtration.py`): `lp_butterworth`/`hp_butterworth`,
`lp_chebyshev1`/`hp_chebyshev1`, `lp_gaussian`/`hp_gaussian`, `allpass`.
The LPF/HPF pair must be consistent: `HP = 1 − LP` from the same family.

Details: cutoff frequency `d0`, order `order`, Chebyshev passband ripple
`ripple`, padding methods (`pad="zero"|"reflect"`), windows (`hann`/`tukey`) —
see `homomorphic.filtration`; MIN_VALUE and the compensation of non-positive
pixels — see `homomorphic.filter`.

### Transform basis: FFT and DCT (`transform`)

All entry points (`homomorphic_filter`, `photo_filter`,
`color_homomorphic_filter`, `shift_temperature`, `white_balance`, `make_E`,
CLI `--transform`) accept the `transform` parameter:

- `transform="fft"` (default) — FFT, backward compatible;
- `transform="dct"` — orthonormal DCT-II (forward) and DCT-III (inverse,
  matrix `Cᵀ`), separable 2D: rows, then columns;
  `C[k, j] = c[k]·cos(π·k·(2j+1)/(2N))`, `c[0] = sqrt(1/N)`,
  `c[k>0] = sqrt(2/N)`, `CᵀC = CCᵀ = I` (Ahmed–Natarajan–Rao, 1974).

In the MPFR path, power-of-two lengths use Makhoul's scheme via an FFT of
length `2N` (Makhoul, 1980) with 256-bit cosines and scales; other lengths
use the naive cosine matrix `O(N²)`. With `use_float64=True` Makhoul's scheme
runs via `np.fft.fft` of length `2N` for any size. float64 and MPFR results
agree.

DCT frequency grid: `du = u/2`, `dv = v/2`, `D = 0.5·sqrt(u² + v²)` — a
DCT-II index corresponds to half an FFT bin. `d0` stays in FFT bins, so
`d0 = min(n, m)/4` gives the same physical cutoff as for the FFT.

DCT is not a convolution: multiplying the DCT spectrum by the frequency
response is not a linear convolution, so `fft` and `dct` results need not
coincide (two bases are compared). `pad` is not needed for DCT correctness:
DCT-II implicitly extends the frame evenly-symmetrically about half-sample
points; `pad="reflect"`/`"zero"` are still available and pad the frame to a
power of two.

```python
from homomorphic.filter import homomorphic_filter

f = homomorphic_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0,
                       use_float64=True, transform="dct")
out = f.apply(photo, pad="reflect")
e_map, r_map = f.split(photo, pad="reflect")   # split inherits the basis
```

### Fast float64 pipeline (`use_float64=True`)

By default the whole pipeline runs in MPFR 256-bit. For previews, large
frames and parameter search there is `use_float64=True`:

```python
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0, use_float64=True)
out = f.apply(photo)            # numpy FFT, log2/exp2 in float64
```

- `pad=None` is supported only with `use_float64=True`;
- supported in `homomorphic_filter`, `photo_filter`,
  `color_homomorphic_filter` (all modes: `"rgb"`, `"ycbcr"`, `"rct"`),
  `shift_temperature`, `white_balance`, `make_E`;
- in `"ycbcr"`/`"rct"` with `use_float64=True` the color conversion also
  runs in float64 (the result matches the MPFR path);
- `use_float64=True` accepts only numpy input (not an mpfr matrix) and is
  incompatible with `use_mpfr=True` in `color_homomorphic_filter.apply`;
- `white_balance(uniform<1)` and `make_E` process the three channels in
  parallel with a process pool on large frames (threshold `1 500 000`
  pixels for float64, `16 384` for MPFR; falls back to sequential
  computation if the pool is unavailable); the result is bit-identical to
  the sequential run;
- float64 (~1e-15) is enough for 8- or 12-bit output.

**Padding (`pad`):**

| Where | Default | `pad=None` in MPFR |
|---|---|---|
| `homomorphic_filter`, `color_homomorphic_filter` | `None` | non-power-of-two size — direct O(n²) DFT (or naive DCT with `transform="dct"`) and `UserWarning` |
| `photo_filter`, `make_E`, `shift_temperature`, `white_balance` | `"reflect"` | — |
| any filter with `use_float64=True` | — | fast for any size, no warning |

`pad="zero"` in the log domain means brightness 1 (`MIN_VALUE`), not black;
use `pad="reflect"` for illumination replacement (`make_E`).

`pad="reflect"` pads the frame with a mirror with edge repetition up to
the nearest power of two `N ≥ n` (both rows and columns). If `n` is
already a power of two, no padding is applied (`N = n`), and the FFT is
cyclic over the frame. When `N < 2n`, the mirror is truncated, and a
brightness jump remains at the seam `N−1 → 0`.

## Matrix Types
- `E` (illumination): `const`, `sawtooth`, `triangular`, `exponential`, `slow_changes`
- `R` (reflectance): `chess`, `const`, `random`, `black_square`, `white_square`, `snowman`, `cat`
- `I` (intensity) is obtained from `E` and `R` as `I = E·R`

## Examples

| Script | Input → Output | What it demonstrates |
| --- | --- | --- |
| `examples/bw_image.py` | `pic1.png` → `pic1_processed.png` | Grayscale photo, `lf_gain=0.75`, `hf_gain=2.0`, default stretch |
| `examples/color_image.py` | `pic3_small.png` → `pic3_small_cold.png` | Color, cooler illumination: `lf_gain=(0.99, 1.0, 1.01)` |
| `examples/color_image_ycbcr.py` | `pic3_small.png` → `pic3_small_ycbcr.png` | Color, luma-only Y (BT.601), stretch `percentile_ycbcr` |
| `examples/color_change_lum.py` | `pic4.jpg` → `pic4_neutral.png` | Illumination replacement with neutral white light (`make_E(mode="neutral")`), `use_float64=True`, `percentile` stretch |

Processing schematics — dashed insets are the optional denoise: before the
filter in the input scale, or after output in the `0..2^bits−1` scale:
![Grayscale photo](docs/photo_schema_bw_en.png)

![Color photo](docs/photo_schema_color_en.png)

In `bw_image.py` and `color_image.py` it is off (`DENOISE = False`),
in `color_image_ycbcr.py` it is on.

## Documentation

- [docs/console.md](docs/console.md) — command line: flags, modes,
  examples, exit codes (Russian and English in one file);
- [docs/INSTALL.md](docs/INSTALL.md) — installation and system dependencies;
- schematics in the `docs/` directory are generated from `docs/*.py`.
  Module structure and dependencies:

![Architecture](docs/architecture_en.png)

## Tests

```bash
pip install -e ".[test]"            # pytest and flake8 (extras "test")
python -m pytest tests/ -q          # 272 tests
python tests/test_all.py            # same without pytest (stdlib only)
```

If `pytest` is missing (`No module named pytest`), install the extras
`pip install -e ".[test]"` (or `pip install pytest`), or run
`python tests/test_all.py`. On Linux/macOS without an activated venv use
`python3` and `python3 -m pytest`.

Details — see [docs/INSTALL.md](docs/INSTALL.md).

Tests verify the invariants of the `I = E·R` model: unity-gain transparency,
FFT-to-DFT consistency, DCT consistency with the definition and Makhoul's
scheme, orthonormality and Parseval, attribute recovery from frames,
correctness of padding and windows, and photo processing. Synthetic test
scenes are in `tests/synthetic_images.py`.

## References

References are given in their original language.

1. Гонсалес Р. Цифровая обработка изображений / Р. Гонсалес, Р. Вудс. М.:
   Техносфера, 2012. 1104 с;
2. Cooley J.W. An Algorithm for the Machine Calculation of Complex Fourier
   Series / J.W. Cooley, J.W. Tukey // Mathematics of Computation. 1965,
   Vol. 19, No. 90. P. 297–301.
3. Stockham T.G. Image Processing in the Context of a Visual Model //
   Proceedings of the IEEE. 1972, Vol. 60, No. 7. P. 828–842.
4. IEEE Std 754-2019. IEEE Standard for Floating-Point Arithmetic.
   New York: IEEE, 2019. 84 p.
5. Homomorphic filter // GitHub. URL:
   https://github.com/glasgio/homomorphic-filter (accessed: 17.10.2026).
6. Андонов В.Г. Влияние резкости изображения на оптимальный градиент
   кривой тоновоспроизведения в кино и телевидении / В.Г. Андонов,
   М.В. Антипин, К.Ф. Гласман.
7. Красильников Н.Н. Цифровая обработка 2D- и 3D-изображений: учеб.
   пособие. СПб.: БХВ-Петербург, 2011. 608 с.
8. Сергиенко А.Б. Цифровая обработка сигналов: учеб. пособие. 3-е изд.
   СПб.: БХВ-Петербург, 2011. 756 с.
9. Oppenheim A.V. Nonlinear Filtering of Multiplied and Convolved Signals /
   A.V. Oppenheim, R.W. Schafer, T.G. Stockham // Proceedings of the IEEE.
   1968, Vol. 56, No. 8. P. 1264–1291.
 10. Tomasi C. Bilateral Filtering for Gray and Color Images / C. Tomasi,
     R. Manduchi // Proceedings of the IEEE International Conference on
     Computer Vision. 1998. P. 839–846.
 11. W3C. Portable Network Graphics (PNG) Specification, Third Edition.
     W3C Recommendation, 24 June 2025.
     https://www.w3.org/TR/2025/REC-png-3-20250624/.
 12. IEC 61966-2-1:1999. Multimedia systems and equipment — Colour
     measurement and management — Part 2-1: Colour management — Default RGB
     colour space — sRGB.
 13. CIPA DC-008-2012. Exchangeable image file format for digital still
     cameras: Exif Version 2.3. Camera & Imaging Products Association, 2012.
 14. Hwang H., Haddad R.A. Adaptive Median Filters: New Algorithms and
     Results // IEEE Transactions on Image Processing. 1995. Vol. 4,
     No. 4. P. 499–502. DOI: 10.1109/83.370679.
 15. Ahmed N., Natarajan T., Rao K.R. Discrete Cosine Transform // IEEE
     Transactions on Computers. 1974. Vol. C-23, No. 1. P. 90–93.
     DOI: 10.1109/T-C.1974.223784.
 16. Makhoul J. A Fast Cosine Transform in One and Two Dimensions // IEEE
     Transactions on Acoustics, Speech, and Signal Processing. 1980.
     Vol. 28, No. 1. P. 27–34. DOI: 10.1109/TASSP.1980.1163351.

## Acknowledgments
I thank Konstantin Frantsevich Glassman for consultations on homomorphic filtering and image processing.
I thank glasgio for providing https://github.com/glasgio/homomorphic-filter as a validation reference.

## License
MIT

## Contact
matmansky@yandex.ru (Vladimir Yakovlev)