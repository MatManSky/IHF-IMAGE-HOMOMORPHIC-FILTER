# Командная строка пакета `homomorphic` / Command line (`homomorphic`)

**Русский** / [English](#command-line-homomorphic)

Инструкция по работе с консольной утилитой пакета (CLI): запуск,
флаги, режимы, коды возврата и примеры.

---

## Запуск

После `pip install -e .` (или `pip install homomorphic`) доступна
команда `homomorphic`; без установки — `python -m homomorphic` (то же
самое):

```bash
homomorphic --version
python -m homomorphic --version
```

Пути в примерах ниже — относительно корня репозитория
(`examples/pic1.png`, `examples/pic3_small.png`) или ваши собственные.
На Linux/macOS при неактивированном окружении используйте `python3`.

Справка по всем флагам: `homomorphic --help`.

## Что подаётся на вход и куда пишется результат

Вход — файл изображения или папка:

- файл: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`;
- папка: обход рекурсивно, обрабатываются все изображения с этими
  расширениями, остальные файлы пропускаются.

По умолчанию результат пишется рядом со входом с суффиксом
`_processed`:

```bash
homomorphic examples/pic1.png                    # examples/pic1_processed.png
homomorphic examples/ -o out/ --use-float64      # папка -> out/ (структура сохраняется)
homomorphic examples/pic1.png -o result.png      # файл -> result.png
homomorphic examples/pic1.png -o out_dir/        # файл -> out_dir/pic1_processed.png
```

- Если `-o` — существующая папка (или путь оканчивается на `/` или
  `\`), результат кладётся в неё.
- Для папки без `-o` создаётся `<папка>_processed` рядом с исходной.
- Если выходной файл совпадает со входным, это ошибка обработки.

Тип кадра (оттенки серого или цвет) определяется автоматически по
файлу; для цветного кадра автоматически выбирается режим `rgb`.

## Режимы обработки (`--mode`)

| Режим | Для какого кадра | Что делает |
|---|---|---|
| `bw` | в оттенках серого | поканально (один канал) |
| `rgb` | цветной | каналы R, G, B независимо; только здесь меняется цветовая температура (усиления по каналам) |
| `ycbcr` | цветной | фильтруется только яркость `Y` (ITU-R BT.601), `Cb/Cr` сохраняются точно |
| `rct` | цветной | фильтруется только `Y''` (RCT, JPEG XS), хроматика сохраняется точно, преобразование обратимо |

По умолчанию: `bw` для кадра в оттенках серого, `rgb` для цветного.
Несовместимый режим (например, `--mode bw` для цветного кадра) — ошибка
аргументов (код 2). В `ycbcr`/`rct` усиления `--lf`/`--hf` задаются
числом (скаляр, применяется к яркости).

## Параметры гомоморфного фильтра

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--lf` | `0.75` | усиление НЧ (освещённость): `< 1` ослабляет свет |
| `--hf` | `2.0` | усиление ВЧ (детали): `> 1` подчёркивает детали |
| `--d0` | `auto` | частота среза: `auto` (= `min(n, m)/4`) или число пикселов |
| `--order` | `2` | порядок фильтра (целое >= 1) |
| `--filter` | `butterworth` | семейство АЧХ: `butterworth` \| `gaussian` \| `chebyshev1` |
| `--ripple` | `1.0` | неравномерность Чебышёва в полосе пропускания, дБ (для `chebyshev1`) |
| `--pad` | `reflect` | дополнение до степени двойки: `zero` \| `reflect` |
| `--window` | нет | окно перед БПФ: `hann` \| `tukey` |
| `--transform` | `fft` | базис частотного преобразования: `fft` (БПФ) \| `dct` (ортонормированное ДКП-II; `d0` остаётся в бинах БПФ) |

Примечания:

- `--filter` задаёт пару ФНЧ/ФВЧ одной семьи (`lp_<имя>`/`hp_<имя>`);
  `gaussian` — самый гладкий спад без пульсаций, `chebyshev1`
  использует `--ripple`.
- `--pad reflect` — зеркальное дополнение (рекомендуется для замена
  освещения); `--pad zero` — нули в лог-области (яркость 1), а не
  чёрный.
- `--transform dct` заменяет БПФ ортонормированным ДКП-II (обратное —
  ДКП-III). ДКП — не свёрточное преобразование; дополнение `--pad`
  применяется к кадру до преобразования.
- В `--d0` число задаётся в пикселах: для `auto` берётся
  `min(n, m)/4` дополненного кадра.

## Тракт точности (`--use-float64`)

| Режим | Арифметика | Скорость | Когда использовать |
|---|---|---|---|
| без флага | MPFR 256 бит (`gmpy2`), БПФ radix-2 | медленнее, на больших кадрах — минуты | эталонные расчёты, научные задачи |
| `--use-float64` | float64 (`numpy`), БПФ `np.fft` (pocketfft) любых размеров | быстро (секунды) | обычная работа с фотографиями |

Результаты float64- и MPFR-трактов на тестовых кадрах совпадают;
`--use-float64` не принимает mpfr-вход (в CLI вход всегда обычный
кадр). Для больших кадров (> 1 Мп) MPFR может занять минуты —
`--info` печатает предупреждение и оценку времени.

## Вывод: разрядность и растяжка

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--bits` | `8` | разрядность вывода: `8` \| `10` \| `12` \| `16` |
| `--output` | `percentile` | растяжка диапазона: `percentile` \| `percentile_ycbcr` \| `srgb` \| `gamma` \| `no` (`none`) |
| `--gamma` | `2.2` | гамма для `--output gamma` |
| `--low`, `--high` | `0.5`, `99.5` | перцентили-отсечки растяжки (0..100, `low < high`) |

- `percentile` — линейная растяжка по перцентилям (по умолчанию).
- `percentile_ycbcr` — растяжка только по яркости `Y`; по умолчанию
  выбирается для `ycbcr`/`rct`, чтобы не сдвигать цвет.
- `no` (`none`) — только обрезка к диапазону шкалы, без растяжки.
- `srgb` — точный перенос sRGB (IEC 61966-2-1).
- `gamma` — гамма-коррекция после нормировки.
- `10/12/16` бит для цветного кадра пишутся только в PNG (10 и 12 бит
  кладутся старшими битами 16-битного контейнера); для других
  контейнеров — ошибка.
- Альфа-канал (RGBA) не фильтруется и при смене разрядности
  пересчитывается в шкалу вывода.

## Шумоподавление

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--denoise` | выкл. | включить шумоподавление |
| `--place` | `after` | позиция: `off` \| `before` \| `after` \| `before_and_after` |
| `--denoise-method` | `bilateral` | метод: `bilateral` \| `adaptive_median` \| комбинация через `+` (`bilateral+adaptive_median`) |
| `--denoise-max-radius` | `3` | максимальный полуразмер окна AMF (окно до `7x7`) |

- `bilateral` — билатеральный фильтр (сохраняет края);
  `adaptive_median` — адаптивный медианный фильтр (AMF, Hwang &
  Haddad, 1995) против импульсного шума «соль и перец».
- Комбинация `bilateral+adaptive_median` применяет методы в указанном
  порядке; `--denoise-max-radius` относится только к AMF.
- `--place before` — до гомоморфного фильтра (в шкале входа),
  `after` — после вывода (в шкале `0..2^bits−1`), `before_and_after` —
  с обеих сторон. В цвете шумоподавление идёт по яркости (в `ycbcr` и
  `rct`) или по кадрам до/после фильтра (в `rgb`).

## Цветные возможности

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--wb` | выкл. | баланс белого (только цветной кадр, режим `rgb`): усиления НЧ по ROI всего кадра + фильтр |
| `--parallel` | выкл. | параллельная обработка каналов пулом процессов (цвет, `rgb`) |

`--wb` использует `processing.white_balance` с `mask=None` (весь кадр
как ROI). `--parallel` ускоряет поканальную обработку на больших
кадрах; при недоступности пула происходит откат на последовательный
расчёт.

## Размер кадра

| Флаг | Что делает |
|---|---|
| `--resize W` | изменить ширину до `W` px пропорционально (Lanczos) |
| `--downscale K` | уменьшить кадр в `K` раз |

`--resize` и `--downscale` взаимоисключающие.

## Сведения о кадре (`--info`)

```bash
homomorphic examples/pic1.png --info
homomorphic examples/ --info
```

Печатает размер, число каналов, тип кадра, разрядность входа,
`min/max/mean`, средние по каналам, гистограмму (10 интервалов), размер
после дополнения, оценку времени для MPFR и float64, тракт, базис и
предупреждения (большой кадр, цвет > 8 бит). Фильтр не запускается.
Оценка времени — грубая (зависит от ПК).

## Примеры

```bash
# Оттенки серого, быстрый float64-тракт
homomorphic examples/pic1.png --use-float64

# Оттенки серого, MPFR 256 бит, свои параметры
homomorphic examples/pic1.png --lf 0.75 --hf 2.0 --d0 30

# ДКП вместо БПФ
homomorphic examples/pic1.png --transform dct --use-float64

# Цвет: только яркость (YCbCr), растяжка по яркости
homomorphic examples/pic3_small.png --mode ycbcr --use-float64

# Цвет: RCT
homomorphic examples/pic3_small.png --mode rct --output percentile_ycbcr

# Цвет: баланс белого
homomorphic examples/pic3_small.png --wb --use-float64

# Папка: рекурсивно, с шумоподавлением
homomorphic examples/ -o out/ --use-float64 --denoise

# Шумоподавление до и после, комбинация методов
homomorphic examples/pic1.png --use-float64 --denoise \
    --place before_and_after --denoise-method bilateral+adaptive_median

# Вывод 16 бит (цвет — только PNG)
homomorphic examples/pic3_small.png --bits 16 --use-float64 -o out16.png

# Гамма-растяжка с отсечками
homomorphic examples/pic1.png --output gamma --gamma 1.8 --low 1 --high 99

# Уменьшить кадр и посмотреть сведения
homomorphic examples/pic4.jpg --info
homomorphic examples/pic4.jpg --downscale 2 --use-float64
```

## Коды возврата и ошибки

| Код | Значение |
|---|---|
| `0` | успех |
| `1` | ошибка обработки: путь не найден, нет изображений в папке, битый файл, ошибка чтения/записи, несовместимый с кадром режим в папке |
| `2` | ошибка аргументов: неизвестный флаг, неверное значение, несовместимый режим для файла, нет входа |

- Для одного файла несовместимые аргументы (например, `--mode rgb`
  для кадра в оттенках серого) дают код `2`.
- В папке битый файл или несовместимый режим не останавливают обход:
  остальные файлы обрабатываются, в конце печатается сводка
  `Готово: обработано N, ошибок M, всего K`, код возврата `1`.
- Сообщения об ошибках пишутся в `stderr`.
- В Windows консоль переключается в UTF-8 автоматически.

## Ограничения

- В CLI `--pad` доступны только `zero` и `reflect` (без `pad=None`).
- `--bits 10/12/16` для цветного кадра пишутся только в PNG.
- `--wb` только для цветного кадра в режиме `rgb`.
- `--mode bw` только для кадра в оттенках серого; `rgb`/`ycbcr`/`rct`
  — только для цветного.
- `--info` не запускает фильтр и не создаёт файлов.

---

## Command line (`homomorphic`)

How to use the package console utility (CLI): running, all flags, modes,
exit codes and examples.

### Running

After `pip install -e .` (or `pip install homomorphic`) the
`homomorphic` command is available; without installation use
`python -m homomorphic` (the same):

```bash
homomorphic --version
python -m homomorphic --version
```

Paths in the examples below are relative to the repository root
(`examples/pic1.png`, `examples/pic3_small.png`) or your own paths.
On Linux/macOS without an activated environment use `python3`.

Full flag reference: `homomorphic --help`.

### Input and output

Input is an image file or a folder:

- file: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`;
- folder: recursive walk, all images with these extensions are
  processed, other files are skipped.

By default the result is written next to the input with the
`_processed` suffix:

```bash
homomorphic examples/pic1.png                    # examples/pic1_processed.png
homomorphic examples/ -o out/ --use-float64      # folder -> out/ (structure kept)
homomorphic examples/pic1.png -o result.png      # file -> result.png
homomorphic examples/pic1.png -o out_dir/        # file -> out_dir/pic1_processed.png
```

- If `-o` is an existing folder (or the path ends with `/` or `\`),
  the result is placed inside it.
- For a folder without `-o`, `<folder>_processed` is created next to
  the source folder.
- If the output file equals the input file, that is a processing error.

The frame type (grayscale or color) is detected automatically; for a
color frame the `rgb` mode is selected automatically.

### Processing modes (`--mode`)

| Mode | Frame type | What it does |
|---|---|---|
| `bw` | grayscale | single channel |
| `rgb` | color | channels R, G, B independently; the only mode that changes color temperature (per-channel gains) |
| `ycbcr` | color | only luma `Y` is filtered (ITU-R BT.601), `Cb/Cr` are preserved exactly |
| `rct` | color | only `Y''` is filtered (RCT, JPEG XS), chroma is preserved exactly, transform is reversible |

Default: `bw` for grayscale frames, `rgb` for color frames. An
incompatible mode (e.g. `--mode bw` for a color frame) is an argument
error (exit code 2). In `ycbcr`/`rct` the `--lf`/`--hf` gains are
scalars (applied to luma).

### Homomorphic filter parameters

| Flag | Default | Meaning |
|---|---|---|
| `--lf` | `0.75` | low-frequency (illumination) gain: `< 1` suppresses light |
| `--hf` | `2.0` | high-frequency (detail) gain: `> 1` emphasizes detail |
| `--d0` | `auto` | cutoff: `auto` (= `min(n, m)/4`) or pixels |
| `--order` | `2` | filter order (integer >= 1) |
| `--filter` | `butterworth` | response family: `butterworth` \| `gaussian` \| `chebyshev1` |
| `--ripple` | `1.0` | Chebyshev ripple in the passband, dB (for `chebyshev1`) |
| `--pad` | `reflect` | power-of-two padding: `zero` \| `reflect` |
| `--window` | none | window before FFT: `hann` \| `tukey` |
| `--transform` | `fft` | frequency basis: `fft` \| `dct` (orthonormal DCT-II; `d0` stays in FFT bins) |

Notes:

- `--filter` selects an LPF/HPF pair of one family (`lp_<name>`/
  `hp_<name>`); `gaussian` is the smoothest roll-off without ripple,
  `chebyshev1` uses `--ripple`.
- `--pad reflect` is mirror padding (recommended for illumination
  replacement); `--pad zero` pads zeros in the log domain (brightness
  1), not black.
- `--transform dct` replaces the FFT with the orthonormal DCT-II (its
  inverse is DCT-III). DCT is non-convolutional; `--pad` is applied to
  the frame before the transform.
- `--d0` is in pixels: `auto` takes `min(n, m)/4` of the padded frame.

### Precision pipeline (`--use-float64`)

| Mode | Arithmetic | Speed | When to use |
|---|---|---|---|
| without the flag | MPFR 256-bit (`gmpy2`), radix-2 FFT | slower, minutes for large frames | reference computations, research |
| `--use-float64` | float64 (`numpy`), `np.fft` (pocketfft) for any size | fast (seconds) | everyday photo processing |

The float64 and MPFR pipelines agree on test frames; `--use-float64`
does not accept an mpfr input (CLI input is always a regular frame).
For large frames (> 1 MP) MPFR may take minutes — `--info` prints a
warning and a time estimate.

### Output: bit depth and stretch

| Flag | Default | Meaning |
|---|---|---|
| `--bits` | `8` | output bit depth: `8` \| `10` \| `12` \| `16` |
| `--output` | `percentile` | range stretch: `percentile` \| `percentile_ycbcr` \| `srgb` \| `gamma` \| `no` (`none`) |
| `--gamma` | `2.2` | gamma for `--output gamma` |
| `--low`, `--high` | `0.5`, `99.5` | percentile cutoffs (0..100, `low < high`) |

- `percentile` — linear percentile stretch (default).
- `percentile_ycbcr` — stretch by luma `Y` only; selected by default
  for `ycbcr`/`rct` so that color is not shifted.
- `no` (`none`) — clip to the scale range only, no stretch.
- `srgb` — exact sRGB OETF (IEC 61966-2-1).
- `gamma` — gamma correction after normalization.
- `10/12/16` bits for a color frame are written to PNG only (10 and 12
  bits are stored in the high bits of a 16-bit container); other
  containers give an error.
- The alpha channel (RGBA) is not filtered and is rescaled to the output
  bit depth when the depth changes.

### Denoising

| Flag | Default | Meaning |
|---|---|---|
| `--denoise` | off | enable denoising |
| `--place` | `after` | position: `off` \| `before` \| `after` \| `before_and_after` |
| `--denoise-method` | `bilateral` | method: `bilateral` \| `adaptive_median` \| combination via `+` (`bilateral+adaptive_median`) |
| `--denoise-max-radius` | `3` | max AMF window half-size (window up to `7x7`) |

- `bilateral` — edge-preserving bilateral filter; `adaptive_median` —
  adaptive median filter (AMF, Hwang & Haddad, 1995) for salt-and-pepper
  noise.
- `bilateral+adaptive_median` applies the methods in the given order;
  `--denoise-max-radius` applies to AMF only.
- `--place before` — before the homomorphic filter (input scale),
  `after` — after output conversion (scale `0..2^bits−1`),
  `before_and_after` — on both sides. In color, denoising runs on luma
  (`ycbcr`, `rct`) or on frames before/after filtering (`rgb`).

### Color options

| Flag | Default | Meaning |
|---|---|---|
| `--wb` | off | white balance (color frames, `rgb` mode only): per-channel LPF gains by whole-frame ROI + filter |
| `--parallel` | off | parallel channel processing via a process pool (color, `rgb`) |

`--wb` uses `processing.white_balance` with `mask=None` (whole frame as
ROI). `--parallel` speeds up per-channel processing on large frames;
if the pool is unavailable it falls back to sequential processing.

### Frame size

| Flag | Meaning |
|---|---|
| `--resize W` | resize width to `W` px proportionally (Lanczos) |
| `--downscale K` | downscale the frame by `K` times |

`--resize` and `--downscale` are mutually exclusive.

### Frame info (`--info`)

```bash
homomorphic examples/pic1.png --info
homomorphic examples/ --info
```

Prints size, channels, frame type, input bit depth, `min/max/mean`,
channel means, a 10-bin histogram, padded size, time estimates for MPFR
and float64, pipeline, basis and warnings (large frame, color > 8 bit).
The filter is not run. The time estimate is rough (depends on the PC).

### Examples

```bash
# Grayscale, fast float64 pipeline
homomorphic examples/pic1.png --use-float64

# Grayscale, MPFR 256-bit, custom parameters
homomorphic examples/pic1.png --lf 0.75 --hf 2.0 --d0 30

# DCT instead of FFT
homomorphic examples/pic1.png --transform dct --use-float64

# Color: luma only (YCbCr), stretch by luma
homomorphic examples/pic3_small.png --mode ycbcr --use-float64

# Color: RCT
homomorphic examples/pic3_small.png --mode rct --output percentile_ycbcr

# Color: white balance
homomorphic examples/pic3_small.png --wb --use-float64

# Folder: recursive, with denoising
homomorphic examples/ -o out/ --use-float64 --denoise

# Denoising before and after, combined methods
homomorphic examples/pic1.png --use-float64 --denoise \
    --place before_and_after --denoise-method bilateral+adaptive_median

# 16-bit output (color: PNG only)
homomorphic examples/pic3_small.png --bits 16 --use-float64 -o out16.png

# Gamma stretch with cutoffs
homomorphic examples/pic1.png --output gamma --gamma 1.8 --low 1 --high 99

# Downscale and inspect
homomorphic examples/pic4.jpg --info
homomorphic examples/pic4.jpg --downscale 2 --use-float64
```

### Exit codes and errors

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | processing error: path not found, no images in the folder, broken file, read/write error, mode incompatible with a frame inside a folder |
| `2` | argument error: unknown flag, bad value, mode incompatible with the file, no input |

- For a single file, incompatible arguments (e.g. `--mode rgb` for a
  grayscale frame) give code `2`.
- In a folder, a broken file or an incompatible mode does not stop the
  walk: the other files are processed, a summary
  `Готово: обработано N, ошибок M, всего K` is printed, and the exit
  code is `1`.
- Error messages go to `stderr`.
- On Windows the console is switched to UTF-8 automatically.

### Limitations

- In CLI, `--pad` supports only `zero` and `reflect` (no `pad=None`).
- `--bits 10/12/16` for color frames are written to PNG only.
- `--wb` is available for color frames in `rgb` mode only.
- `--mode bw` is for grayscale frames only; `rgb`/`ycbcr`/`rct` are for
  color frames only.
- `--info` does not run the filter and does not create files.
