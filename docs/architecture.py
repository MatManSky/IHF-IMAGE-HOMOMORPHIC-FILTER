"""
Архитектура программного комплекса: модули и зависимости между ними.

Раскладка вычисляется по метрикам шрифтов, а не задана координатами:
ширина блока — по самой длинной строке, высота ряда — по самому высокому
блоку ряда, положение тела — по высоте заголовка. Правка текстов
не требует расчёта геометрии: блок вырастет сам, а все
ряды останутся выровнены по левому и правому краю.

Запуск:
    python docs/architecture.py            # пишет docs/architecture.png
    python docs/architecture.py --en       # + docs/architecture_en.png
    python docs/architecture.py --show     # и открывает окно просмотра
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

_OUT_EN = Path(__file__).with_name("architecture_en.png")
OUT_PATH = Path(__file__).with_name("architecture.png")

LANGS = {
    "ru": {
        "title": "IHF — архитектура программного комплекса "
                 "гомоморфной фильтрации",
        "tests": ("tests/test_all.py",
                  "270 тестов инвариантов;\nsynthetic_images.py —\n"
                  "сцены для тестов"),
        "cli": ("cli.py + __main__.py",
                "homomorphic ... | python -m homomorphic\n"
                "флаги: --lf/--hf/--d0/--order/--filter/--mode\n"
                "--bits/--output/--denoise/--place/--denoise-method\n"
                "--denoise-max-radius/--pad/--window/--transform/--wb\n"
                "--parallel/--use-float64/--resize/--downscale/--info\n"
                "--version; коды 0/1/2; папка рекурсивно"),
        "processing": ("processing.py", "temperature_gains (R, G, B)\n"
                                        "shift_temperature, balance,\n"
                                        "make_colder, make_warmer,\n"
                                        "white_balance, gray_world, gains,\n"
                                        "make_E — замена освещённости E"),
        "bw_example": ("examples/bw_image.py",
                       "в оттенках серого: pic1.png →\n"
                       "pic1_processed.png"),
        "color_example": ("examples/color_image*.py",
                          "цвет: pic3_small → _cold\n"
                          "ycbcr: → _ycbcr\n"
                          "(mode=rgb | ycbcr)\n"
                          "белый свет: pic4 → _neutral"),
        "image": ("image.py", "create_image() (E, R, I = E·R)\n"
                              "набор типов E и R"),
        "color_filter": ("color_filter.py", "color_homomorphic_filter\n"
                         "(n, m, 3): mode = rgb | ycbcr | rct\n"
                         "use_float64 — везде; ycbcr/rct — MPFR|float64\n"
                         "усиления: rgb — по каналам, ycbcr/rct — скаляр"),
        "photo": ("photo.py", "read_gray/write_gray, read_rgb/write_rgb\n"
                              "photo_filter (pad='reflect', use_float64)\n"
                              "to_uint8/10/12/16: no | percentile\n"
                              "| percentile_ycbcr | gamma\n"
                              "bilateral, adaptive_median, denoise\n"
                              "до и/или после (выкл)"),
        "filter_core": ("filter.py — ядро гомоморфной фильтрации "
                        "(MPFR 256 бит / float64)",
                        "homomorphic_filter: apply(image, pad, window), "
                        "apply_info(...),\n"
                        "split(...) — карты E/R за один БПФ (ФВЧ = 1 − ФНЧ, "
                        "R вычитанием в log2)\n"
                        "стадии — как в photo_shema.py: вход → log2 → "
                        "окно + дополнение → прямое БПФ\n"
                        "(Кули-Тьюки) или ДКП-II (transform=\"dct\", Махоул) "
                        "→ аффинная АЧХ c0 + c1·ФНЧ (ФВЧ = 1 − ФНЧ)\n"
                        "→ обратное БПФ/ДКП → анти-дополнение → exp2 → "
                        "округление → выход int64\n"
                        "pad = zero | reflect, окна hann | tukey "
                        "(делятся после ОБПФ);\n"
                        "as_float=True — выход без округления, mpfr-вход "
                        "не покидает MPFR до exp2;\n"
                        "MIN_VALUE = 1 поднимает неположительную яркость, "
                        "обнуляется на выходе;\n"
                        "use_float64=True — быстрый тракт\n"
                        "pad=None в float64 — любые размеры, "
                        "в MPFR — предупреждение"),
        "filtration": ("filtration.py — функции частотной области "
                       "(MPFR и float64)",
                       "get_filter: lp/hp Баттерворт · Чебышёв-1 · "
                       "Гаусс · allpass "
                       "(ФВЧ = 1 − ФНЧ)\n"
                       "get_window: hann · tukey; частотная сетка D(u, v): "
                       "fft (min) | dct (u/2); d0 = None → min(n, m)/4\n"
                       "use_float64=True — векторная float64-версия "
                       "(numpy)\n"
                       "filter вызывает get_filter/get_window; "
                       "color_filter, photo, "
                       "processing берут имена и параметры по умолчанию"),
        "libs": ("Внешние библиотеки",
                 "numpy — матрицы на входе и выходе и БПФ np.fft "
                 "(float64-тракт); gmpy2 (mpfr/mpc) — "
                 "арифметика (filter, filtration)\n"
                 "Pillow — чтение и запись фото (photo) · matplotlib — только "
                 "схемы docs/"),
        "legend": "Стрелка — зависимость: от модуля к тому, кто его "
                  "вызывает\nПунктир — вне релиза (внешние библиотеки)",
    },
    "en": {
        "title": "IHF — software architecture for "
                 "homomorphic image filtering",
        "tests": ("tests/test_all.py",
                  "270 invariant tests;\nsynthetic_images.py —\n"
                  "scene generators"),
        "cli": ("cli.py + __main__.py",
                "homomorphic ... | python -m homomorphic\n"
                "flags: --lf/--hf/--d0/--order/--filter/--mode\n"
                "--bits/--output/--denoise/--place/--denoise-method\n"
                "--denoise-max-radius/--pad/--window/--transform/--wb\n"
                "--parallel/--use-float64/--resize/--downscale/--info\n"
                "--version; exit 0/1/2; folder recursive"),
        "processing": ("processing.py", "temperature_gains (R, G, B)\n"
                                        "shift_temperature, balance,\n"
                                        "make_colder, make_warmer,\n"
                                        "white_balance, gray_world, gains,\n"
                                        "make_E — illumination swap"),
        "bw_example": ("examples/bw_image.py",
                       "grayscale: pic1.png →\n"
                       "pic1_processed.png"),
        "color_example": ("examples/color_image*.py",
                          "color: pic3_small → _cold\n"
                          "ycbcr: → _ycbcr\n"
                          "(mode=rgb | ycbcr)\n"
                          "white light: pic4 → _neutral"),
        "image": ("image.py", "create_image() (E, R, I = E·R)\n"
                              "E and R types set"),
        "color_filter": ("color_filter.py", "color_homomorphic_filter\n"
                         "(n, m, 3): mode = rgb | ycbcr | rct\n"
                         "use_float64 — all modes (ycbcr/rct — MPFR|float64)\n"
                         "gains: rgb — per channel, ycbcr/rct — scalar"),
        "photo": ("photo.py", "read_gray/write_gray, read_rgb/write_rgb\n"
                              "photo_filter (pad='reflect', use_float64)\n"
                              "to_uint8/10/12/16: no | percentile\n"
                              "| percentile_ycbcr | gamma\n"
                              "bilateral, adaptive_median, denoise\n"
                              "before/after (off)"),
        "filter_core": ("filter.py — homomorphic filtering core "
                        "(MPFR 256 bit / float64)",
                        "homomorphic_filter: apply(image, pad, window), "
                        "apply_info(...),\n"
                        "split(...) — E/R maps in one FFT (HPF = 1 − LPF, "
                        "R by subtraction in log2)\n"
                        "stages — as in photo_shema.py: input → log2 → "
                        "window + padding → direct DFT\n"
                        "(Cooley-Tukey) or DCT-II (transform=\"dct\", "
                        "Makhoul) → affine AFC c0 + c1·LPF (HPF = 1 − LPF)\n"
                        "→ inverse DFT/DCT → anti-padding → exp2 → round "
                        "→ output int64\n"
                        "pad = zero | reflect, windows hann | tukey "
                        "(divided after IDFT);\n"
                        "as_float=True — output without rounding, mpfr input "
                        "stays in MPFR up to exp2;\n"
                        "MIN_VALUE = 1 lifts non-positive brightness, "
                        "zeroed at output;\n"
                        "use_float64=True — fast path\n"
                        "pad=None in float64 — any size, in MPFR — warning"),
        "filtration": ("filtration.py — frequency-domain functions "
                       "(MPFR and float64)",
                       "get_filter: lp/hp Butterworth · Chebyshev-1 · "
                       "Gaussian · allpass "
                       "(HPF = 1 − LPF)\n"
                       "get_window: hann · tukey; frequency grid D(u, v): "
                       "fft (min) | dct (u/2); d0 = None → min(n, m)/4\n"
                       "use_float64=True — vectorised float64 version "
                       "(numpy)\n"
                       "filter calls get_filter/get_window; "
                       "color_filter, photo, "
                       "processing pick names and defaults"),
        "libs": ("External libraries",
                 "numpy — input/output matrices and np.fft (float64 path); "
                 "gmpy2 (mpfr/mpc) — arithmetic (filter, filtration)\n"
                 "Pillow — photo read/write (photo) · matplotlib — "
                 "docs/ schemes only"),
        "legend": "Arrow — dependency: from a module to the one that calls "
                  "it\nDashed — excluded from release (external libraries)",
    },
}

BLACK = "black"
WHITE = "white"
GRAY = "#555555"
SHADOW = "#00000018"

TITLE_FS = 10.5
BODY_FS = 8.5
LINES = 1.42         # межстрочный интервал
HEAD_FS = {"filter_core": 12, "filtration": 11, "libs": 10}

# Геометрия (в единицах оси)
UNIT = 0.845         # дюймов на единицу оси — задаёт относительный кегль
MARGIN = 1.0         # поле схемы слева и справа
SIDE = 0.25          # внутренний боковой отступ блока
PAD = 0.17           # внутренний вертикальный отступ блока
GAP_TB = 0.10        # зазор между заголовком и телом блока
GAP_X = 0.30         # минимальный зазор между блоками в ряду
GAP_Y = 0.60         # базовый зазор между рядами (коридор для стрелок)
# Зазоры рядов снизу вверх (ROWS): libs→filtration расширен под двухстрочную
# подпись, остальные сжаты до базы или чуть меньше — там идёт по одной
# вертикальной стрелке.
GAPS_Y = [0.78, GAP_Y, 0.50, 0.54, 0.54]
HEAD_AREA = 0.76     # место под заголовок схемы и коридор над верхним рядом
FOOT_AREA = 0.10     # поле снизу (легенда перенесена в зазор рядов)

# Стартовые границы осей для снятия метрик: масштаб = UNIT дюймов на
# единицу, поэтому измеренные размеры остаются верными после того, как
# figsize будет пересчитан под фактический размер схемы.
PROBE_X = 13.1 / UNIT
PROBE_Y = 11.5 / UNIT

# Ряды снизу вверх; блоки ряда выровнены по высоте и растянуты на всю ширину
ROWS = [
    ("libs", ("libs",), True),
    ("filtration", ("filtration",), False),
    ("core", ("filter_core",), False),
    ("middle", ("tests", "color_filter", "photo"), False),
    ("top", ("image", "processing", "bw_example", "color_example"), False),
    ("cli", ("cli",), False),
]

# Прямые зависимости: (источник, цель) — стрелка по общему x, направление
# выбирается автоматически: src ниже dst — вверх, src выше dst — вниз.
VLINKS = [
    ("image", "tests"),
    ("color_filter", "processing"),
    ("photo", "bw_example"),
    ("photo", "color_example"),
    ("filter_core", "color_filter"),
    ("filter_core", "photo"),
    ("libs", "filtration"),
    ("filtration", "filter_core"),
    ("processing", "cli"),
]
# Горизонтальные зависимости: стрелка между блоками одного ряда
HLINKS = [
    ("color_filter", "tests"),
]


def _measure(ax, rend, text, fs, bold):
    """Размер текста в единицах оси (ширина, высота)"""
    t = ax.text(0, 0, text, fontsize=fs, linespacing=LINES, ha="center",
                va="center", fontweight="bold" if bold else "normal")
    bb = t.get_window_extent(renderer=rend)
    t.remove()
    (x0, y0), (x1, y1) = ax.transData.inverted().transform(
        [(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x1 - x0, y1 - y0


def _metrics(ax, rend, lang):
    """Минимальные ширина и высота каждого блока по метрикам шрифта"""
    out = {}
    for key, val in LANGS[lang].items():
        if key in ("title", "legend"):
            continue
        head, body = val
        hfs = HEAD_FS.get(key, TITLE_FS)
        hw, hh = _measure(ax, rend, head, hfs, True)
        bw, bh = _measure(ax, rend, body, BODY_FS, False)
        out[key] = {
            "w": max(hw, bw) + 2 * SIDE,
            "h": 2 * PAD + hh + GAP_TB + bh,
            "head_h": hh,
            "body_h": bh,
        }
    return out


def _layout(ax, rend, lang):
    """Координаты блоков: все ряды выровнены по левому и правому краю"""
    met = _metrics(ax, rend, lang)
    # рабочая ширина — по самому плотному ряду
    xw = max(sum(met[k]["w"] for k in keys) + GAP_X * (len(keys) - 1)
             for _, keys, _ in ROWS)

    total_h = sum(max(met[k]["h"] for k in keys) for _, keys, _ in ROWS)
    ylim = FOOT_AREA + total_h + sum(GAPS_Y) + HEAD_AREA

    boxes, y, bands = {}, FOOT_AREA, {}
    for i, (name, keys, _) in enumerate(ROWS):
        h_row = max(met[k]["h"] for k in keys)
        n = len(keys)
        tot = sum(met[k]["w"] for k in keys)
        # Ряд заполняет всю рабочую ширину: одиночный блок растягивается
        # в полосу, многосоставный — равномерными зазорами
        slack = (xw - tot) / (n - 1) if n > 1 else 0.0
        x = MARGIN
        for k in keys:
            w = xw if n == 1 else met[k]["w"]
            h = met[k]["h"]
            cy = y + h_row / 2          # полоса ряда, блок по её центру
            boxes[k] = {"x": x + w / 2, "y": cy, "w": w, "h": h,
                        "head_h": met[k]["head_h"],
                        "body_h": met[k]["body_h"]}
            x += w + slack
        bands[name] = (y, y + h_row)
        # после последнего ряда зазор не нужен
        y += h_row + (GAPS_Y[i] if i < len(GAPS_Y) else 0.0)
    return boxes, 2 * MARGIN + xw, ylim, bands


def _box(ax, spec, head, body, fs, dashed=False):
    """Скруглённый блок с мягкой тенью; тело позиционируется по метрикам"""
    x, y, w, h = spec["x"], spec["y"], spec["w"], spec["h"]
    ls = (0, (5, 3)) if dashed else "solid"
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.06, y - h / 2 - 0.06), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=SHADOW, ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=WHITE, ec=BLACK, lw=1.5, linestyle=ls,
                                zorder=3))
    # заголовок прижат к верху, тело — к низу; между ними GAP_TB
    ax.text(x, y + h / 2 - PAD - spec["head_h"] / 2, head, ha="center",
            va="center", fontsize=fs, fontweight="bold", zorder=4,
            color=BLACK)
    ax.text(x, y - h / 2 + PAD + spec["body_h"] / 2, body, ha="center",
            va="center", fontsize=BODY_FS, linespacing=LINES, zorder=4,
            color=BLACK)


def _arrow(ax, x1, y1, x2, y2, lw=1.6, dashed=False, z=4):
    """Стрелка поверх блоков"""
    ls = (0, (5, 3)) if dashed else "solid"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, color=BLACK, lw=lw,
                                 linestyle=ls, zorder=z))


def _route(ax, pts, lw=1.6):
    """Ломаная зависимость: линия под блоками, наконечник над ними"""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=BLACK, lw=lw, solid_joinstyle="miter", zorder=1)
    _arrow(ax, *pts[-2], *pts[-1], lw=lw)


def _span(a, b):
    """Общий x двух блоков (для вертикальной стрелки)"""
    lo, hi = max(a["x"] - a["w"] / 2, b["x"] - b["w"] / 2), \
        min(a["x"] + a["w"] / 2, b["x"] + b["w"] / 2)
    return (lo + hi) / 2 if hi > lo else None


def _vlink(ax, boxes, src, dst, lw=1.6):
    """Стрелка зависимости по общему x; направление — от src к dst"""
    x = _span(boxes[src], boxes[dst])
    if x is None:
        return False
    a, b = boxes[src], boxes[dst]
    if a["y"] <= b["y"]:
        _arrow(ax, x, a["y"] + a["h"] / 2, x, b["y"] - b["h"] / 2, lw=lw)
    else:
        _arrow(ax, x, a["y"] - a["h"] / 2, x, b["y"] + b["h"] / 2, lw=lw)
    return True


def _hlink(ax, boxes, src, dst, lw=1.6):
    """Стрелка зависимости между блоками одного ряда."""
    a, b = boxes[src], boxes[dst]
    y = (a["y"] + b["y"]) / 2
    if a["x"] < b["x"]:
        _arrow(ax, a["x"] + a["w"] / 2, y, b["x"] - b["w"] / 2, y, lw=lw)
    else:
        _arrow(ax, a["x"] - a["w"] / 2, y, b["x"] + b["w"] / 2, y, lw=lw)


def _render(lang, fig, ax):
    L = LANGS[lang]
    ax.set_xlim(0, PROBE_X)
    ax.set_ylim(0, PROBE_Y)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes, xlim, ylim, bands = _layout(ax, rend, lang)

    fig.set_size_inches(xlim * UNIT, ylim * UNIT, forward=True)
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    cx = xlim / 2

    ax.text(cx, ylim - 0.28, L["title"], ha="center", va="center",
            fontsize=14, fontweight="bold", color=BLACK)

    for _, keys, dashed in ROWS:
        for k in keys:
            head, body = L[k]
            _box(ax, boxes[k], head, body, HEAD_FS.get(k, TITLE_FS), dashed)

    def top(k, x):
        return (x, boxes[k]["y"] + boxes[k]["h"] / 2)

    def bottom(k, x):
        return (x, boxes[k]["y"] - boxes[k]["h"] / 2)

    for src, dst in VLINKS:
        _vlink(ax, boxes, src, dst)

    for src, dst in HLINKS:
        _hlink(ax, boxes, src, dst)

    # processing -> color_example
    p, c = boxes["processing"], boxes["color_example"]
    lane = bands["top"][1] + 0.22
    x_up = p["x"] + p["w"] * 0.3
    _route(ax, [top("processing", x_up), (x_up, lane), (c["x"], lane),
                top("color_example", c["x"])])

    # filter_core -> bw_example
    slit = ((boxes["color_filter"]["x"] + boxes["color_filter"]["w"] / 2
             + boxes["photo"]["x"] - boxes["photo"]["w"] / 2) / 2)
    lane = (bands["core"][1] + bands["middle"][0]) / 2
    _route(ax, [top("filter_core", slit), (slit, lane),
                bottom("bw_example", slit)])

    # cli -> color_filter и cli -> photo
    lane_cli = (bands["middle"][1] + bands["top"][0]) / 2
    slit_cf = ((boxes["processing"]["x"] + boxes["processing"]["w"] / 2
                + boxes["bw_example"]["x"]
                - boxes["bw_example"]["w"] / 2) / 2)
    cf = boxes["color_filter"]
    _route(ax, [bottom("cli", slit_cf), (slit_cf, lane_cli),
                (cf["x"], lane_cli), top("color_filter", cf["x"])])
    slit_ph = ((boxes["bw_example"]["x"] + boxes["bw_example"]["w"] / 2
                + boxes["color_example"]["x"]
                - boxes["color_example"]["w"] / 2) / 2)
    ph = boxes["photo"]
    _route(ax, [bottom("cli", slit_ph), (slit_ph, lane_cli),
                (ph["x"], lane_cli), top("photo", ph["x"])])

    # Подпись — в зазоре между filtration и libs
    ax.text(MARGIN, (bands["libs"][1] + bands["filtration"][0]) / 2,
            L["legend"], ha="left", va="center", fontsize=8.5, linespacing=1.4,
            color=GRAY)
    return boxes


def main():
    outs = {"ru": OUT_PATH}
    if "--en" in sys.argv:
        outs["en"] = _OUT_EN

    for lang, path in outs.items():
        fig, ax = plt.subplots(figsize=(13.1, 11.5))
        _render(lang, fig, ax)
        fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.04,
                    facecolor="white", edgecolor="none")
        sz = path.stat().st_size / 1000
        print(f"Записан {path.name}: {sz:.0f} КБ")

    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
