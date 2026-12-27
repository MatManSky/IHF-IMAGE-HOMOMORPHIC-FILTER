# IHF-IMAGE-HOMOMORPHIC-FILTER

[![PyPI](https://img.shields.io/pypi/v/homomorphic.svg)](https://pypi.org/project/homomorphic/)
[![Python](https://img.shields.io/pypi/pyversions/homomorphic.svg)](https://pypi.org/project/homomorphic/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Русский** / [English](README_EN.md)

## Гомоморфная фильтрация изображений в арифметике произвольной точности

**Версия:** `python -c "import homomorphic; print(homomorphic.__version__)"`

**Установка:** `pip install homomorphic` — из PyPI; `pip install -e .` (подробнее — [docs/INSTALL.md](docs/INSTALL.md))

**Базовая модель:** `I = E·R` → `log₂` → F → разделение спектра на НЧ и ВЧ → обработка частей → соединение → F^-1 → `exp₂` → округление.

![Стадии гомоморфного фильтра](docs/homomorphic_schema.png)

## Установка

```bash
python -m venv .venv                  # Windows (PowerShell)
python3 -m venv .venv                 # Linux / macOS

.venv\Scripts\Activate.ps1            # активация: Windows (PowerShell)
source .venv/bin/activate             # активация: Linux / macOS

pip install -r requirements.txt
```

Команды запуска и тестов ниже предполагают активированное окружение
(в котором `python` работает на всех ОС). Подробности и системные
зависимости (`libgmp`, `libmpfr`, `libmpc`) — в
[docs/INSTALL.md](docs/INSTALL.md).

Запуск:

```bash
pip install -e ".[test]"            # pytest и flake8 для запуска тестов
python -m pytest tests -q           # 272 теста
python tests/test_all.py            # то же без pytest
python examples/bw_image.py         # Фотография в оттенках серого
python examples/color_image_ycbcr.py # цветная фотография (по яркости)
python examples/color_image.py      # цветная фотография (по цвету)
python examples/color_change_lum.py # освещение -> нейтральный белый свет
```

Если `pytest` не установлен (`No module named pytest`), выполните
`pip install -e ".[test]"` (или `pip install pytest`) либо запустите
`python tests/test_all.py` — тесты работают и без pytest.

## Командная строка

После `pip install -e .` доступна команда `homomorphic` (или без установки —
`python -m homomorphic`):

```bash
homomorphic examples/pic1.png --use-float64                    # оттенки серого, float64
homomorphic examples/pic3_small.png --mode ycbcr --use-float64 # цвет, только яркость Y
```

Полная инструкция по консоли: [docs/console.md](docs/console.md) (русский и
английский в одном файле).

## Использование

### Матрица синтетического изображения

```python
from homomorphic.image import create_image
from homomorphic.filter import homomorphic_filter

# E — освещённость (int 1..255), R — коэффициент отражения (float (R_MIN, 1]), I = E*R
e, r, i = create_image("const", "chess", 64, 64)

# Ослабление НЧ и усиление ВЧ
f = homomorphic_filter(lf_gain=0.5, hf_gain=2.0)
filtered = f.apply(i)
```

### Фотография в оттенках серого

```python
from homomorphic.photo import photo_filter, read_gray, write_gray

photo = read_gray("examples/pic1.png")               # float64 (n, m), вкл. нули
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0) # pad="reflect" по умолчанию
write_gray("out.png", f.to_uint8(f.apply(photo)))
```

### Цветная фотография

Три режима обработки (`mode`):

| Режим | Что фильтруется | Особенности |
|---|---|---|
| `"rgb"` (по умолчанию) | каждый канал R, G, B независимо | единственный способ менять **цветовую температуру** (усиления по каналам) |
| `"ycbcr"` | только яркость `Y` (ITU-R BT.601) | `Cb/Cr` сохраняется **точно**; MPFR или float64 (`use_float64=True`); растяжка по яркости `output="percentile_ycbcr"` |
| `"rct"` | только псевдояркость `Y''` (ISO/IEC 21122) | **полностью обратим** (round-trip 0 LSB); веса яркости (0.25/0.50/0.25) отличаются от BT.601; MPFR или float64 (`use_float64=True`) |

#### Поканальный RGB

```python
from homomorphic.photo import photo_filter, read_rgb, write_rgb
from homomorphic.color_filter import color_homomorphic_filter

photo = read_rgb("examples/pic3_small.png")  # float64 (n, m, 3 или 4), RGB или RGBA

# Усиления можно задавать по каналам: скаляр или (R, G, B)
f = color_homomorphic_filter(lf_gain=(0.99, 1.0, 1.01), hf_gain=1.0, pad="reflect")
write_rgb("out.png", photo_filter.to_uint8(f.apply(photo)))
```

`lf_gain` по каналам меняет **освещённость** (цвет света), `hf_gain` —
**коэффициент отражения** (детали), согласно модели `I = E·R`:
в логарифмах низкие частоты — это `E`, высокие — `R`.  

«Холоднее» (colder): `(0.99, 1.0, 1.01)`.  
«Теплее» (warmer): `(1.01, 1.0, 0.99)`.  
`make_colder(image, strength=0.01)` / `make_warmer(image, strength=0.01)` — обёртки с проверкой `strength >= 0`.

Каналы считаются последовательно или параллельно (пул из трёх процессов):

```python
f.apply(photo, parallel=True)    # только параллельно
f.apply(photo, parallel=False)   # только последовательно
f.apply(photo)                   # None — автоматически от 128×128 px на канал
```

Результаты **побитово совпадают**. По умолчанию выход считается быстрым
путём (`exp2` в float64 с точным mpfr fallback); `use_mpfr=True` держит
весь тракт канала в MPFR — тот же путь, что в `"ycbcr"`/`"rct"` при
`use_float64=False`.
Для быстрого тракта всего фильтра в float64 см. `use_float64=True` ниже.

### Баланс белого (`processing.py`)

Функции `white_balance`, `white_balance_gains`
подбирают усиления НЧ по ROI нейтрального материала
(белый лист, серая карта) или по всему кадру (автоматический режим).

```python
import numpy as np
from homomorphic.processing import white_balance, white_balance_gains, gray_world
from homomorphic.photo import read_rgb, photo_filter

photo = read_rgb("examples/pic3_small.png")

# WB по известному ROI: белый лист = brightest 60% кадра
gray = photo.mean(axis=2)
mask = gray >= np.percentile(gray, 40)
out = white_balance(photo, mask=mask, d0=30.0)

# Авто-WB: без знания сцены, тот же объём информации, что у gray-world
out_auto = white_balance(photo, mask=None, d0=30.0)

# Только усиления (без прогона фильтра)
gains = white_balance_gains(photo, mask)
```

**Параметр `mask` — ROI нейтрального материала:**

| `mask` | Поведение | Когда использовать |
|---|---|---|
| `None` | Весь кадр (авто-режим) | Произвольное фото, без знания сцены |
| `bool(n, m)` | Указанные пикселы считаются нейтральными | Белый лист / серая карта на фото |

### Замена освещённости (`make_E`)

Функция `make_E` подставляет целевую НЧ-карту (освещённость `E`),
сохраняя детали (`R`): `I' = E_target · R`. Работает поканально (RGB).

```python
from homomorphic.processing import make_E
from homomorphic.photo import read_rgb, photo_filter

photo = read_rgb("examples/pic3_small.png")

# Освещение точки (x, y) на весь кадр
out = make_E(photo, mode="pixel", x=452, y=484)

# Нейтральный белый свет: эталон (маска яркости) -> white_level
out = make_E(photo, mode="neutral", white_level=245.0)

# То же в быстром float64-тракте и/или через ДКП
out = make_E(photo, mode="neutral", use_float64=True, transform="dct")
```

| Режим | `E_target` | Результат |
|---|---|---|
| `"pixel"` | `E[y, x]` по каналам | свет точки `(x, y)` на весь кадр |
| `"neutral"` | цвет света — WB по эталону, уровень → `white_level` | белый свет: эталон нейтрален, цвет R сохраняется |

Параметры: `mask` (ROI белого эталона; `None` — маска по перцентилю
яркости `mask_percentile`, по умолчанию 60), `white_level` (по умолчанию
245), фильтры `lf_filter`/`hf_filter` (по умолчанию гауссовские
`lp_gaussian`/`hp_gaussian`), `d0`, `order`, `pad`, `window`.
Возвращает `int64` без ограничения 0..255 — перед записью нужен
`photo_filter.to_uint8`.

Карты E и R разделяются **одним прямым БПФ на канал**: ФНЧ и ФВЧ одной
семьи дополняют друг друга до единицы (HP = 1 − LP), поэтому вторая
карта получается вычитанием в области log2 (`homomorphic_filter.split`).


#### Обработка по яркости: YCbCr и RCT

В этих режимах усиления обязаны быть **скалярами** (применяются к каналу
яркости).

```python
from homomorphic.photo import photo_filter, read_rgb, write_rgb
from homomorphic.color_filter import color_homomorphic_filter

photo = read_rgb("examples/pic3_small.png")

# BT.601: фильтруется Y, Cb/Cr сохраняются точно
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="ycbcr",
                             pad="reflect")
out = f.apply(photo)
write_rgb("out.png", photo_filter.to_uint8(out, output="percentile_ycbcr"))

# RCT: фильтруется Y'', Cr''/Cb'' сохраняются, преобразование обратимо точно
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="rct",
                             pad="reflect")
write_rgb("out.png", photo_filter.to_uint8(f.apply(photo),
                                           output="percentile_ycbcr"))
```

### Перевод в N бит (`to_uint8`, `to_uint10`, `to_uint12`, `to_uint16`)

Результат `apply` не ограничен диапазоном 0..255, поэтому перед записью нужен перевод:

| `Режим` | Что делает |
|---|---|
| `"percentile"` (по умолчанию) | линейная растяжка по перцентилям |
| `"percentile_ycbcr"` | растяжка по яркости Y (для режимов `"ycbcr"`/`"rct"`) |
| `"no"` | только обрезка к диапазону |
| `"gamma"` | гамма-коррекция после нормировки к [0, 1] |
| `"srgb"` | точная передаточная функция IEC 61966-2-1 (линейный сегмент в тенях + степень 2.4) |



```python
photo_filter.to_uint8(filtered)                 # растяжка по перцентилям
photo_filter.to_uint8(filtered, output="no")    # сохранить значения как есть
photo_filter.to_uint8(filtered, output="gamma", gamma=1.8, low=0.5, high=99.5)
photo_filter.to_uint8(filtered, output="percentile_ycbcr")  # по яркости Y
photo_filter.to_uint8(filtered, output="srgb")  # стандартная тоновая кривая sRGB
```

Режимы вывода отличаются только верхней границей `0..2^bits-1`, формулы общие.
Неизвестный режим или параметр, не относящийся к выбранному режиму — `ValueError`
со списком доступных.

#### Цвет в 10/12/16 бит

Цветной кадр пишется в высоких разрядностях так же, как серый:

```python
from homomorphic.color_filter import color_homomorphic_filter
from homomorphic.photo import photo_filter, read_rgb, write_rgb

photo = read_rgb("examples/pic3_small.png")            # 8 бит
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0,
                             mode="ycbcr", pad="reflect")
u12 = photo_filter.to_uint12(f.apply(photo), output="percentile_ycbcr")
write_rgb("out12.png", u12, bits=12)                   # 16-битный PNG

back = read_rgb("out12.png", bits=12)                  # значения 0..4095
```

PNG не имеет 10/12-битного режима: значения кладутся старшими битами
16-битного контейнера (как в `write_gray`), `read_rgb(..., bits=...)` снимает
сдвиг. Pillow 16-битный RGB не пишет и читает только старшие 8 бит, поэтому
запись и чтение контейнера реализованы в `photo.py`; высокие разрядности
доступны только для PNG. Альфа сохраняется в исходной шкале; при смене
разрядности альфы её множитель задаёт `alpha_scale` у `to_uintN`
(например, `257` для 8 → 16 бит).

Файл сопровождается служебными чанками по W3C PNG 3rd Edition
(Recommendation 2025, §11.3.2): `sBIT` указывает число значащих битов,
так что любой сторонний декодер восстановит 10/12-битные значения
сдвигом (§13.12); `gAMA 45455` задаёт передаточную характеристику,
а для цветовых типов добавляется `sRGB` (rendering intent — perceptual).
При чтении проверяется CRC32 каждого чанка (§5.5), размеры IHDR и лимит
пикселей (`MAX_PIXELS`, защита от decompression bomb, §13.3). При чтении
8-битных файлов применяется EXIF orientation (CIPA DC-008, тег 274) —
кадры с телефонов не приходят повёрнутыми.

Для вывода доступен режим `output="srgb"` — точная кусочно-линейная
передаточная функция IEC 61966-2-1 (линейный сегмент в тенях + степень
2.4) вместо приближения «гамма 2.2».

### Шумоподавление (билатеральный фильтр и адаптивный медианный AMF)

Доступны два метода (`denoise_method`):

- `"bilateral"` (по умолчанию) — билатеральный фильтр (Tomasi & Manduchi,
  1998): вес соседа — произведение гаусса по расстоянию (`sigma_space`) и
  гаусса по разности яркостей (`sigma_range`). Хорошо подавляет гауссов шум
  и сохраняет края;
- `"adaptive_median"` — адаптивный медианный фильтр AMF (Hwang & Haddad,
  1995) для импульсного шума «соль и перец»: окно начинается с 3×3 и растёт
  до `(2·max_radius+1)²` (`max_radius` по умолчанию 3), пока медиана не
  окажется строго внутри диапазона окна (уровень A); затем пиксель вне
  диапазона заменяется медианой, а пиксель внутри сохраняется (уровень B).
  На полностью однородной области с импульсами только одного типа медиана
  лежит на границе окна, и классический AMF оставляет пиксель как есть.
  Цветной кадр фильтруется покомпонентно, для RGBA альфа не меняется.

Оба метода считаются в float64 — MPFR на этом шаге избыточен. По умолчанию
шумоподавление **выключено** (`DENOISE_DEFAULT = False`).

Методы можно включать **одновременно**: `denoise_method` принимает строку
`"bilateral+adaptive_median"` (через `+`) или кортеж/список имён, например
`("adaptive_median", "bilateral")`. Методы применяются по порядку (он влияет
на результат), повторы убираются; параметры обоих методов передаются в
одном вызове (`radius`, `sigma_space`, `sigma_range`, `max_radius`), а
чужие для выбранного набора ключи дают `ValueError`. Комбинация работает
на всех позициях (`before`, `after`, `before_and_after`) и в цветовых
Y-режимах (`ycbcr`, `rct`).

Подключить фильтр можно тремя способами.

**1. Отдельной функцией после вывода** — обрабатывается готовый кадр:

```python
from homomorphic.photo import (photo_filter, denoise, adaptive_median,
                               read_gray, write_gray)

out = photo_filter.to_uint8(filtered)
write_gray("out.png", denoise(out, True))                  # bilateral
write_gray("out.png", denoise(out, True, radius=3, sigma_range=25.0))
write_gray("out.png", denoise(out, True, method="adaptive_median",
                              max_radius=3))
write_gray("out.png", denoise(out, True,
                              method="bilateral+adaptive_median",
                              radius=3, sigma_range=25.0, max_radius=3))
write_gray("out.png", adaptive_median(out, max_radius=3))  # напрямую
```

**2. Через `process()` — с выбором метода и позиции относительно
гомоморфного фильтра:**

```python
from homomorphic.photo import photo_filter, read_gray, write_gray

photo = read_gray("examples/pic1.png")
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0,
                 denoise=True, filter_place="before",
                 denoise_method="adaptive_median", denoise_max_radius=3)
write_gray("out.png", f.process(photo))                    # bits=8 по умолчанию
write_gray("out12.png", f.process(photo, bits=12))         # sigma_range масштабируется
```

`filter_place` принимает четыре значения:

| Позиция | Что делает |
|---|---|
| `"off"` | шумоподавление не применяется |
| `"before"` | **до** гомоморфного фильтра, в шкале входа |
| `"after"` (по умолчанию) | **после** вывода, в шкале `0..2^bits−1` |
| `"before_and_after"` | с обеих сторон |

Позиция и флаг переопределяются на вызове:
`f.process(photo, denoise=True, filter_place="before")`.

**3. В цветных Y-режимах** — denoise доступен в `"ycbcr"` и `"rct"`,
где фильтруется одна яркость (в `"rgb"` — `ValueError`, так как
поканальная фильтрация разрушает границы, которые защищает билатеральный
вес):

```python
f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, mode="ycbcr",
                             denoise=True, filter_place="before",
                             denoise_method="adaptive_median",
                             denoise_max_radius=3)
out = f.apply(photo)
write_rgb("out.png", photo_filter.to_uint8(out, output="percentile_ycbcr"))
```

**Параметры:** у bilateral `radius` — полуразмер окна, кадр обрабатывается
окном `(2·radius+1)²`; `sigma_space` — в пикселах; `sigma_range` — в
отсчётах шкалы вывода (15 для 8 бит, ~3850 для 16). У adaptive_median
`max_radius` — максимальный полуразмер окна (3 → окна 3×3, 5×5, 7×7).

### Отладка

`apply_info` печатает все стадии обработки построчно:

```python
homomorphic_filter("lp_gaussian", "hp_gaussian", 0.5, 2.0).apply_info(i)
```

## Фильтры, дополнение, окна

Типы фильтров (`filtration.py`): `lp_butterworth`/`hp_butterworth`,
`lp_chebyshev1`/`hp_chebyshev1`, `lp_gaussian`/`hp_gaussian`, `allpass`.
Пара ФНЧ/ФВЧ обязана быть согласованной: `HP = 1 − LP` одной семьи.

Детали: частота среза `d0`, порядок `order`, неравномерность АЧХ Чебышёва
`ripple`, методы дополнения (`pad="zero"|"reflect"`), окна (`hann`/`tukey`) —
в `homomorphic.filtration`; MIN_VALUE и компенсация неположительных пикселов —
в `homomorphic.filter`.

### Базис преобразования: БПФ и ДКП (`transform`)

Все точки входа (`homomorphic_filter`, `photo_filter`,
`color_homomorphic_filter`, `shift_temperature`, `white_balance`, `make_E`,
CLI `--transform`) принимают параметр `transform`:

- `transform="fft"` (по умолчанию) — БПФ, обратная совместимость;
- `transform="dct"` — ортонормированное ДКП-II (прямое) и ДКП-III
  (обратное, матрица `Cᵀ`), двумерно сепарабельно: строки, затем столбцы;
  `C[k, j] = c[k]·cos(π·k·(2j+1)/(2N))`, `c[0] = sqrt(1/N)`,
  `c[k>0] = sqrt(2/N)`, `CᵀC = CCᵀ = I` (Ahmed–Natarajan–Rao, 1974).

В MPFR-тракте для длины-степени двойки ДКП считается схемой Махоула через
БПФ длины `2N` (Makhoul, 1980) с косинусами и масштабами в 256-битной
точности; для остальных длин — наивная матрица косинусов `O(N²)`.
В `use_float64=True` схема Махоула идёт через `np.fft.fft` длины `2N` для
любых размеров. Результаты float64 и MPFR совпадают.

Частотная сетка ДКП: `du = u/2`, `dv = v/2`, `D = 0.5·sqrt(u² + v²)` —
индекс ДКП-II соответствует половине бина БПФ. `d0` остаётся в бинах БПФ,
поэтому `d0 = min(n, m)/4` даёт тот же физический срез, что и для БПФ.

ДКП не является свёрткой: умножение ДКП-спектра на АЧХ — не линейная
свёртка, поэтому результаты `fft` и `dct` не обязаны совпадать (сравнение
базисов). `pad` для корректности ДКП не нужен: ДКП-II неявно продолжает
кадр чётно-симметрично относительно полуцелой точки; `pad="reflect"`/
`"zero"` доступны и дополняют кадр до степени двойки.

```python
from homomorphic.filter import homomorphic_filter

f = homomorphic_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0,
                       use_float64=True, transform="dct")
out = f.apply(photo, pad="reflect")
e_map, r_map = f.split(photo, pad="reflect")   # split наследует базис
```

### Быстрый тракт float64 (`use_float64=True`)

По умолчанию весь тракт считается в MPFR 256 бит. Для более быстрых
расчётов можно применять `use_float64=True`:

```python
f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30.0, use_float64=True)
out = f.apply(photo)            # БПФ numpy, log2/exp2 в float64
```

- `pad=None` поддерживается только при `use_float64=True`;
- поддержано в `homomorphic_filter`, `photo_filter`,
  `color_homomorphic_filter` (все режимы: `"rgb"`, `"ycbcr"`, `"rct"`),
  `shift_temperature`, `white_balance`, `make_E`;
- в `"ycbcr"`/`"rct"` при `use_float64=True` преобразование цвета тоже
  считается в float64 (результат совпадает с MPFR-трактом);
- `use_float64=True` принимает только numpy-вход (не mpfr-матрицу) и
  несовместим с `use_mpfr=True` в `color_homomorphic_filter.apply`;
- `white_balance(uniform<1)` и `make_E` считают три канала параллельно
  пулом процессов на больших кадрах (порог `1 500 000` пикселов для
  float64, `16 384` для MPFR; при недоступности пула — последовательный
  расчёт); результат побитово совпадает с последовательным расчётом;

**Дополнение (`pad`):**

| Где | По умолчанию | `pad=None` в MPFR |
|---|---|---|
| `homomorphic_filter`, `color_homomorphic_filter` | `None` | на не-степени двойки — прямое ДПФ (или наивное ДКП при `transform="dct"`) O(n²) и `UserWarning` |
| `photo_filter`, `make_E`, `shift_temperature`, `white_balance` | `"reflect"` | — |
| любой фильтр с `use_float64=True` | — | быстро для любых размеров, без предупреждения |

`pad="zero"` в лог-области — это яркость 1 (`MIN_VALUE`), а не чёрный;
для замены освещения (`make_E`) используйте `pad="reflect"`.

`pad="reflect"` дополняет кадр зеркалом с повтором края до ближайшей
степени двойки `N ≥ n` (и по строкам, и по столбцам). Если `n` уже
степень двойки, дополнения не будет (`N = n`). При `N < 2n` зеркальное
дополнение обрывается, и на стыке `N−1 → 0` остаётся скачок яркости.

## Типы матриц

- **E** (освещённость): `const`, `sawtooth`, `triangular`,
  `exponential`, `slow_changes`
- **R** (коэффициент отражения): `chess`, `const`, `random`, `black_square`,
  `white_square`, `snowman`, `cat`
- **I** (интенсивность) получается из **E** и **R**: `I = E·R`

## Примеры

| Скрипт | Вход → выход | Что показывает |
|---|---|---|
| `examples/bw_image.py` | `pic1.png` → `pic1_processed.png` | фото в оттенках серого, `lf_gain=0.75`, `hf_gain=2.0`, растяжка по умолчанию |
| `examples/color_image.py` | `pic3_small.png` → `pic3_small_cold.png` | цвет, освещение холоднее: `lf_gain=(0.99, 1.0, 1.01)` |
| `examples/color_image_ycbcr.py` | `pic3_small.png` → `pic3_small_ycbcr.png` | цвет, только яркость Y (BT.601), растяжка `percentile_ycbcr` |
| `examples/color_change_lum.py` | `pic4.jpg` → `pic4_neutral.png` | замена освещения на нейтральный белый свет (`make_E(mode="neutral")`), `use_float64=True`, растяжка `percentile` |

Схемы обработки (пунктирные врезки — опциональный denoise: до фильтра в
шкале входа или после вывода в шкале `0..2^bits−1`):

![Фото в оттенках серого](docs/photo_schema_bw.png)

![Цветное фото](docs/photo_schema_color.png)

В `bw_image.py` и `color_image.py` он выключен (`DENOISE = False`),
в `color_image_ycbcr.py` — включён.

## Документация

- [docs/console.md](docs/console.md) — командная строка: флаги, режимы,
  примеры, коды возврата (русский и английский в одном файле);
- [docs/INSTALL.md](docs/INSTALL.md) — установка и системные зависимости;
- схемы в каталоге `docs/` генерируются из `docs/*.py`. Структура модулей
  и зависимости:

![Архитектура](docs/architecture.png)

## Тесты

```bash
pip install -e ".[test]"            # pytest и flake8 (extras "test")
python -m pytest tests/ -q          # 272 теста
python tests/test_all.py            # то же без pytest (только stdlib)
```

Если `pytest` не установлен (`No module named pytest`), установите extras
`pip install -e ".[test]"` (или `pip install pytest`), либо запустите
`python tests/test_all.py`. На Linux/macOS без активации venv используйте
`python3` и `python3 -m pytest`.

Подробности — в [docs/INSTALL.md](docs/INSTALL.md).

Тесты проверяют инварианты модели `I = E·R`: прозрачность единичного
усиления, согласованность БПФ с наивным ДПФ, согласованность ДКП с
определением и схемой Махоула, ортонормальность и Парсеваль, восстановление
атрибутов из кадра, корректность дополнения и окон, работу с фото.
Синтетические сцены для тестов — в `tests/synthetic_images.py`.

## Ссылки

1. Гонсалес Р. Цифровая обработка изображений / Р. Гонсалес, Р. Вудс. М.:
   Техносфера, 2012. 1104 с.
2. Cooley J.W. An Algorithm for the Machine Calculation of Complex Fourier
   Series / J.W. Cooley, J.W. Tukey // Mathematics of Computation. 1965,
   Vol. 19, No. 90. P. 297–301.
3. Stockham T.G. Image Processing in the Context of a Visual Model //
   Proceedings of the IEEE. 1972, Vol. 60, No. 7. P. 828–842.
4. IEEE Std 754-2019. IEEE Standard for Floating-Point Arithmetic.
   New York: IEEE, 2019. 84 p.
5. Homomorphic filter // GitHub. URL:
   https://github.com/glasgio/homomorphic-filter (дата обращения: 17.10.2026).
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

## Благодарности

Благодарю Константина Францевича Глассмана за консультации по гомоморфной
фильтрации и обработке изображений.
Благодарю glasgio за возможность использовать в качестве валидации результатов
https://github.com/glasgio/homomorphic-filter

## Лицензия

MIT

## Контакты

matmansky@yandex.ru (Владимир Яковлев)
