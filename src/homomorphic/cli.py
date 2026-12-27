"""
Командная строка пакета homomorphic.

Запуск (пути ниже — относительно корня репозитория; укажите свой путь
к изображению, если запускаете из другой папки):
    python -m homomorphic examples/pic1.png
    homomorphic examples/pic1.png -o out.png --lf 0.75 --hf 2.0 --d0 30
    homomorphic examples/ -o processed/ --use-float64 --denoise

Примеры:
    # изображение в оттенках серого: быстрый float64-тракт, срез 30 px
    homomorphic examples/pic1.png --lf 0.75 --hf 2.0 --d0 30 --use-float64

    # цвет: только яркость (YCbCr), растяжка по яркости
    homomorphic examples/pic3_small.png --mode ycbcr --use-float64 \
-o examples/pic3_small_ycbcr.png

    # то же через ДКП (DCT-II) вместо БПФ
    homomorphic examples/pic1.png --transform dct --use-float64

    # оценка кадра без запуска фильтра
    homomorphic examples/pic1.png --info

    # папка: рекурсивно, суффикс _processed
    homomorphic examples/ --use-float64 --denoise

Коды возврата: 0 — успех, 1 — ошибка обработки, 2 — ошибка аргументов.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ._version import __version__
from .color_filter import color_homomorphic_filter
from .photo import (
    MAX_UINT, photo_filter, read_gray, read_rgb, write_gray, write_rgb,
    denoise, normalize_denoise_methods, DENOISE_PLACES, DENOISE_RADIUS,
    DENOISE_SIGMA_SPACE, DENOISE_SIGMA_RANGE, AMF_RADIUS_DEFAULT,
)
from .processing import white_balance

# Расширения, которые CLI обходит в папке
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# Режимы Pillow, которые считаются изображением в оттенках серого
_GRAY_MODES = ("1", "L", "I", "I;16", "I;16B", "I;16L", "F")

# Ориентировочные коэффициенты оценки времени (с/пиксель дополненного
# кадра, 1 канал); порядок величины зависит от ПК и версии numpy
_TIME_K_F64 = 1.2e-7
_TIME_K_MPFR = 1.5e-5

# Порог предупреждения о большом кадре, пикселов
_BIG_PIXELS = 1_000_000


def setup_console() -> None:
    """
    Переключить консоль Windows в UTF-8 и потоки на encoding="utf-8".

    Общая для CLI и тестов: ничего не делает, если потоки не поддерживают
    reconfigure (например, StringIO в тестах), и не падает без консоли
    Windows.
    """
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except (AttributeError, OSError):
            pass
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


class _ArgError(ValueError):
    # Ошибка аргументов CLI (код возврата 2)
    pass


def _next_power_of_two(size: int) -> int:
    # Ближайшая степень двойки >= size (как в filter.py)
    return 1 << (size - 1).bit_length()


def _is_gray_file(path: Path) -> bool:
    # Файл в оттенках серого? По режиму Pillow; палитра — если R=G=B
    with Image.open(path) as picture:
        if picture.mode in _GRAY_MODES:
            return True
        if picture.mode == "P":
            rgb = np.asarray(picture.convert("RGB"))
            return bool(
                np.array_equal(rgb[..., 0], rgb[..., 1])
                and np.array_equal(rgb[..., 1], rgb[..., 2])
            )
    return False


def _read_native(path: Path, gray: bool) -> tuple:
    # Прочитать кадр в его родной разрядности (8 или 16 бит); --bits
    # задаёт разрядность вывода, а не чтения
    if gray:
        with Image.open(path) as picture:
            is_16 = picture.mode in ("I;16", "I;16B", "I;16L")
        bits = 16 if is_16 else 8
        return read_gray(path, bits=bits), bits
    try:
        return read_rgb(path, bits=16), 16
    except ValueError:
        # не 16-битный цветной PNG (JPEG, 8-битный PNG, TIFF) — 8 бит
        return read_rgb(path, bits=8), 8


def _resize_width(values: np.ndarray, width: int) -> np.ndarray:
    # Изменить ширину с сохранением пропорций (Lanczos, float32)
    if width < 1:
        raise ValueError(f"ширина {width}: ожидается >= 1")
    height_old, width_old = values.shape[:2]
    if width == width_old:
        return values
    height = max(1, int(round(height_old * width / width_old)))
    resample = Image.Resampling.LANCZOS
    if values.ndim == 2:
        # float32 2D -> Pillow сам выбирает режим "F"
        picture = Image.fromarray(values.astype(np.float32))
        return np.asarray(picture.resize((width, height), resample),
                          dtype=np.float64)
    planes = []
    for k in range(values.shape[2]):
        picture = Image.fromarray(values[..., k].astype(np.float32))
        planes.append(np.asarray(picture.resize((width, height), resample),
                                 dtype=np.float64))
    return np.stack(planes, axis=2)


def _padded_size(rows: int, cols: int, pad: str) -> tuple:
    # Размер кадра после дополнения до степени двойки
    if pad is None:
        return rows, cols
    return _next_power_of_two(rows), _next_power_of_two(cols)


def _estimate_time(rows: int, cols: int, use_float64: bool,
                   channels: int = 1) -> float:
    # Грубая оценка времени одного прохода фильтра, с
    factor = _TIME_K_F64 if use_float64 else _TIME_K_MPFR
    return factor * rows * cols * channels


def _fmt_time(seconds: float) -> str:
    # Человекочитаемое время
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} мкс"
    if seconds < 1.0:
        return f"{seconds * 1e3:.0f} мс"
    if seconds < 60.0:
        return f"{seconds:.1f} с"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f} мин"
    return f"{seconds / 3600.0:.1f} ч"


def _histogram(values: np.ndarray, bins: int = 10) -> list:
    # Короткая текстовая гистограмма: интервал, счёт, полоска
    flat = np.asarray(values, dtype=np.float64).ravel()
    low, high = float(flat.min()), float(flat.max())
    if high <= low:
        return [f"все значения = {low:.1f}"]
    counts, edges = np.histogram(flat, bins=bins, range=(low, high))
    peak = int(counts.max())
    lines = []
    for count, left, right in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * int(round(20 * count / peak)) if peak else ""
        lines.append(f"{left:8.1f}..{right:8.1f} {count:8d} {bar}")
    return lines


def _to_uint(values: np.ndarray, bits: int, output: str,
             params: dict, alpha_scale: float = 1.0) -> np.ndarray:
    # Перевод результата в bits бит (photo_filter.to_uint8/10/12/16);
    # alpha_scale пересчитывает шкалу альфы при смене разрядности
    call_params = dict(params)
    if alpha_scale != 1.0:
        call_params["alpha_scale"] = alpha_scale
    if bits == 8:
        return photo_filter.to_uint8(values, output=output, **call_params)
    if bits == 10:
        return photo_filter.to_uint10(values, output=output, **call_params)
    if bits == 12:
        return photo_filter.to_uint12(values, output=output, **call_params)
    return photo_filter.to_uint16(values, output=output, **call_params)


def _output_params(args, output: str) -> dict:
    # Параметры растяжки: gamma только для output="gamma", low/high — если
    # заданы (остальные режимы сами отклонят лишние параметры)
    params = {}
    if output == "gamma" and args.gamma is not None:
        params["gamma"] = args.gamma
    if args.low is not None:
        params["low"] = args.low
    if args.high is not None:
        params["high"] = args.high
    return params


def _denoise_kwargs(args, bits: int = 8) -> dict:
    # Параметры выбранных методов шумоподавления (sigma_range — шкала 8 бит)
    methods = normalize_denoise_methods(args.denoise_method)
    kwargs = {}
    if "bilateral" in methods:
        sigma_range = DENOISE_SIGMA_RANGE
        if bits != 8:
            sigma_range *= MAX_UINT[bits] / MAX_UINT[8]
        kwargs.update(
            radius=DENOISE_RADIUS,
            sigma_space=DENOISE_SIGMA_SPACE,
            sigma_range=sigma_range,
        )
    if "adaptive_median" in methods:
        kwargs["max_radius"] = args.denoise_max_radius
    return kwargs


def _resolve_mode(args, gray: bool) -> str:
    # Режим обработки: авто (bw для оттенков серого, rgb для цвета) или явный
    mode = args.mode
    if mode is None:
        mode = "bw" if gray else "rgb"
    if gray and mode != "bw":
        raise _ArgError(
            f"вход в оттенках серого: режим '{mode}' не применим "
            f"(используйте bw)")
    if not gray and mode == "bw":
        raise _ArgError(
            "вход цветной: режим bw не применим (rgb|ycbcr|rct)")
    if args.wb and (gray or mode != "rgb"):
        raise _ArgError("--wb доступен только для цветного кадра в rgb")
    return mode


def _resolve_output(args, mode: str) -> str:
    # Режим растяжки по умолчанию: percentile_ycbcr для Y-режимов
    if args.output is not None:
        return args.output
    if mode in ("ycbcr", "rct"):
        return "percentile_ycbcr"
    return "percentile"


def _list_images(folder: Path) -> list:
    # Все изображения папки рекурсивно, в отсортированном порядке
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _destination(path: Path, source: Path, args, out_dir) -> Path:
    # Куда записать результат: файл, папка или суффикс _processed
    suffix = "_processed"
    name = path.stem + suffix + path.suffix
    if out_dir is not None:
        if source.is_dir():
            rel = path.relative_to(source)
            return out_dir / rel.parent / name
        return out_dir / name
    if args.out is not None:
        return Path(args.out)
    return path.with_name(name)


def _process_file(path: Path, dst: Path, args, mode: str, output: str,
                  out_params: dict) -> float:
    # Прочитать, отфильтровать и записать один файл; вернуть время, с
    gray = mode == "bw"
    image, input_bits = _read_native(path, gray)
    if args.resize is not None:
        image = _resize_width(image, args.resize)
    elif args.downscale is not None:
        width = max(1, int(round(image.shape[1] / args.downscale)))
        image = _resize_width(image, width)
    # Альфа-канал при смене разрядности (8 <-> 16 бит) пересчитывается
    # в шкалу вывода; без альфы множитель не нужен
    alpha_scale = 1.0
    if not gray and args.bits != input_bits:
        alpha_scale = MAX_UINT[args.bits] / MAX_UINT[input_bits]

    dst.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if gray:
        # Шумоподавление вручную, как у цвета: sigma_range задан в
        # шкале 8 бит и масштабируется под входную/выходную разрядность
        if args.denoise and args.place in ("before", "before_and_after"):
            image = denoise(image, enabled=True, method=args.denoise_method,
                            **_denoise_kwargs(args, input_bits))
        core = photo_filter(
            args.lf_filter, args.hf_filter, args.lf, args.hf,
            args.d0, args.order, pad=args.pad, window=args.window,
            denoise=False, filter_place=args.place,
            use_float64=args.use_float64, ripple=args.ripple,
            denoise_method=args.denoise_method,
            denoise_max_radius=args.denoise_max_radius,
            transform=args.transform,
        )
        result = core.process(
            image, bits=args.bits, output=output,
            filter_place=args.place, denoise=False, **out_params,
        )
        if args.denoise and args.place in ("after", "before_and_after"):
            result = denoise(result, enabled=True,
                             method=args.denoise_method,
                             **_denoise_kwargs(args, args.bits))
        write_gray(dst, result, bits=args.bits)
    elif args.wb:
        result = _process_wb(image, args, output, out_params,
                             input_bits, alpha_scale)
        write_rgb(dst, result, bits=args.bits)
    elif mode in ("ycbcr", "rct"):
        core = color_homomorphic_filter(
            lf_filter=args.lf_filter, hf_filter=args.hf_filter,
            lf_gain=args.lf, hf_gain=args.hf, d0=args.d0, order=args.order,
            pad=args.pad, window=args.window, mode=mode,
            denoise=args.denoise, filter_place=args.place,
            use_float64=args.use_float64, ripple=args.ripple,
            denoise_method=args.denoise_method,
            denoise_max_radius=args.denoise_max_radius,
            transform=args.transform,
        )
        filtered = core.apply(image)
        result = _to_uint(filtered, args.bits, output, out_params,
                          alpha_scale)
        write_rgb(dst, result, bits=args.bits)
    else:
        result = _process_rgb(image, args, output, out_params,
                              input_bits, alpha_scale)
        write_rgb(dst, result, bits=args.bits)
    return time.perf_counter() - start


def _process_rgb(image: np.ndarray, args, output: str, out_params: dict,
                 input_bits: int = 8, alpha_scale: float = 1.0) -> np.ndarray:
    # RGB-режим: шумоподавление ставится до/после (вручную),
    # гомоморфный фильтр — поканальный float64/MPFR
    if args.denoise and args.place in ("before", "before_and_after"):
        image = denoise(image, enabled=True, method=args.denoise_method,
                        **_denoise_kwargs(args, input_bits))
    core = color_homomorphic_filter(
        lf_filter=args.lf_filter, hf_filter=args.hf_filter,
        lf_gain=args.lf, hf_gain=args.hf, d0=args.d0, order=args.order,
        pad=args.pad, window=args.window, mode="rgb", denoise=False,
        use_float64=args.use_float64, ripple=args.ripple,
        transform=args.transform,
    )
    parallel = True if args.parallel else None
    filtered = core.apply(image, parallel=parallel)
    result = _to_uint(filtered, args.bits, output, out_params, alpha_scale)
    if args.denoise and args.place in ("after", "before_and_after"):
        result = denoise(result, enabled=True, method=args.denoise_method,
                         **_denoise_kwargs(args, args.bits))
    return result


def _process_wb(image: np.ndarray, args, output: str, out_params: dict,
                input_bits: int = 8, alpha_scale: float = 1.0) -> np.ndarray:
    # Баланс белого: усиления НЧ по ROI всего кадра + фильтр
    if args.denoise and args.place in ("before", "before_and_after"):
        image = denoise(image, enabled=True, method=args.denoise_method,
                        **_denoise_kwargs(args, input_bits))
    filtered = white_balance(
        image, mask=None, uniform=1.0, hf_gain=args.hf,
        lf_filter=args.lf_filter, hf_filter=args.hf_filter,
        d0=args.d0, order=args.order, pad=args.pad, window=args.window,
        use_float64=args.use_float64, ripple=args.ripple,
        transform=args.transform,
    )
    result = _to_uint(filtered, args.bits, output, out_params, alpha_scale)
    if args.denoise and args.place in ("after", "before_and_after"):
        result = denoise(result, enabled=True, method=args.denoise_method,
                         **_denoise_kwargs(args, args.bits))
    return result


def _run_process(source: Path, args) -> int:
    # Обработать файл или папку; вернуть код возврата
    if source.is_file():
        files = [source]
        out_dir = None
        if args.out is not None:
            candidate = Path(args.out)
            if candidate.is_dir() or str(args.out).endswith(("/", "\\")):
                out_dir = candidate
    elif source.is_dir():
        files = _list_images(source)
        if not files:
            print(f"Ошибка: в папке нет изображений: {source}",
                  file=sys.stderr)
            return 1
        if args.out is not None:
            out_dir = Path(args.out)
        else:
            out_dir = source.parent / (source.name + "_processed")
        if out_dir.exists() and not out_dir.is_dir():
            raise _ArgError(
                f"--out: {out_dir} существует и не является папкой")
    else:
        print(f"Ошибка: путь не найден: {source}", file=sys.stderr)
        return 1

    failed = 0
    done = 0
    total = len(files)
    is_folder = source.is_dir()
    for index, path in enumerate(files, 1):
        try:
            gray = _is_gray_file(path)
            mode = _resolve_mode(args, gray)
            output = _resolve_output(args, mode)
            out_params = _output_params(args, output)
            dst = _destination(path, source, args, out_dir)
            if dst.resolve() == path.resolve():
                raise ValueError("выходной файл совпадает со входным")
            elapsed = _process_file(path, dst, args, mode, output,
                                    out_params)
            done += 1
            prefix = f"[{index}/{total}] " if is_folder else ""
            tract = "float64" if args.use_float64 else "MPFR 256 бит"
            print(f"{prefix}{path.name} -> {dst} "
                  f"({mode}, {tract}, {_fmt_time(elapsed)})")
        except _ArgError:
            if not is_folder:
                raise
            failed += 1
            print(f"Ошибка {path.name}: аргументы не подходят к файлу",
                  file=sys.stderr)
        except Exception as exc:
            failed += 1
            print(f"Ошибка {path.name}: {exc}", file=sys.stderr)
    if is_folder:
        print(f"Готово: обработано {done}, ошибок {failed}, всего {total}")
    return 1 if failed else 0


def _print_info(path: Path, args) -> None:
    # Напечатать сведения о кадре и оценку времени (фильтр не запускается)
    gray = _is_gray_file(path)
    mode = _resolve_mode(args, gray)
    values, input_bits = _read_native(path, gray)
    height, width = values.shape[:2]
    channels = 1 if gray else values.shape[2]
    kind = "в оттенках серого" if gray else ("RGBA" if channels == 4
                                              else "RGB")
    print(f"{path}:")
    print(f"  размер: {width} x {height} px "
          f"({width * height / 1e6:.2f} Мп), каналов: {channels} ({kind})")
    print(f"  вход: {input_bits} бит, "
          f"min = {float(values.min()):.1f}, "
          f"max = {float(values.max()):.1f}, "
          f"mean = {float(values.mean()):.2f}")
    if not gray:
        means = [float(values[..., k].mean())
                 for k in range(min(3, channels))]
        print("  средние по каналам: "
              + ", ".join(f"{v:.1f}" for v in means))
    sample = values if gray else values[..., :3].mean(axis=2)
    print("  гистограмма (10 интервалов):")
    for line in _histogram(sample, bins=10):
        print("    " + line)
    rows, cols = _padded_size(height, width, args.pad)
    work_channels = 1 if mode in ("bw", "ycbcr", "rct") else 3
    estimate_mpfr = _estimate_time(rows, cols, False, work_channels)
    estimate_f64 = _estimate_time(rows, cols, True, work_channels)
    print(f"  дополнение pad={args.pad}: {cols} x {rows} px")
    print(f"  оценка времени: MPFR 256 бит ≈ {_fmt_time(estimate_mpfr)}, "
          f"float64 ≈ {_fmt_time(estimate_f64)}")
    if width * height > _BIG_PIXELS:
        print("  внимание: кадр больше 1 Мп — MPFR может занять минуты; "
              "добавьте --use-float64")
    if args.use_float64:
        print("  тракт: float64 (use_float64=True)")
    print(f"  базис: {args.transform}")
    if not gray and args.bits > 8:
        print(f"  внимание: {args.bits}-битный цвет пишется только в PNG")
    print("  фильтр не запускался (--info)")


def _run_info(source: Path, args) -> int:
    # --info для файла или папки
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = _list_images(source)
        if not files:
            print(f"Ошибка: в папке нет изображений: {source}",
                  file=sys.stderr)
            return 1
    else:
        print(f"Ошибка: путь не найден: {source}", file=sys.stderr)
        return 1
    is_folder = source.is_dir()
    failed = 0
    for path in files:
        try:
            _print_info(path, args)
        except _ArgError:
            if not is_folder:
                raise
            failed += 1
            print(f"Ошибка {path.name}: аргументы не подходят к файлу",
                  file=sys.stderr)
        except Exception as exc:
            failed += 1
            print(f"Ошибка {path.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


def _validate(args) -> None:
    # Проверить и нормализовать аргументы (до чтения файлов)
    if args.resize is not None and args.resize < 1:
        raise _ArgError("--resize: ширина должна быть >= 1")
    if args.downscale is not None and (
            not math.isfinite(args.downscale) or args.downscale <= 0):
        raise _ArgError("--downscale: коэффициент должен быть > 0")
    if args.order < 1:
        raise _ArgError("--order: ожидается целое >= 1")
    if not math.isfinite(args.ripple) or args.ripple < 0:
        raise _ArgError("--ripple: ожидается >= 0")
    if args.denoise_max_radius < 1:
        raise _ArgError("--denoise-max-radius: ожидается целое >= 1")
    if args.gamma is not None and (
            not math.isfinite(args.gamma) or args.gamma <= 0):
        raise _ArgError("--gamma: ожидается > 0")
    for name, value in (("--lf", args.lf), ("--hf", args.hf)):
        if not math.isfinite(value):
            raise _ArgError(f"{name}: ожидается конечное число")
    for name, value in (("--low", args.low), ("--high", args.high)):
        if value is not None and not 0.0 <= value <= 100.0:
            raise _ArgError(f"{name}: перцентиль должен быть в 0..100")
    if (args.low is not None and args.high is not None
            and args.low >= args.high):
        raise _ArgError("--low: должен быть меньше --high")
    try:
        args.denoise_method = "+".join(
            normalize_denoise_methods(args.denoise_method))
    except ValueError as exc:
        raise _ArgError(f"--denoise-method: {exc}")
    raw_d0 = str(args.d0).strip().lower()
    if raw_d0 == "auto":
        args.d0 = None
    else:
        try:
            value = float(raw_d0)
        except ValueError:
            raise _ArgError(
                f"--d0: ожидается 'auto' или число, получено '{args.d0}'")
        if not math.isfinite(value) or value <= 0:
            raise _ArgError("--d0: частота среза должна быть > 0")
        args.d0 = value
    if args.output == "none":
        args.output = "no"
    args.lf_filter = f"lp_{args.filter_name}"
    args.hf_filter = f"hp_{args.filter_name}"


def _build_parser() -> argparse.ArgumentParser:
    # Парсер аргументов командной строки
    parser = argparse.ArgumentParser(
        prog="homomorphic",
        description="Гомоморфная фильтрация изображений (IHF): "
                    "изображения в оттенках серого и цветные "
                    "(RGB/YCbCr/RCT), MPFR 256 бит или "
                    "быстрый float64-тракт.",
        epilog="Примеры (пути — относительно корня репозитория; укажите\n"
               "свой путь к изображению, если запускаете из другой папки):\n"
               "  homomorphic examples/pic1.png --use-float64 "
               "--lf 0.75 --hf 2.0\n"
               "  homomorphic examples/pic3_small.png --mode ycbcr "
               "--use-float64\n"
               "  homomorphic examples/pic1.png --transform dct "
               "--use-float64\n"
               "  homomorphic examples/ -o out/ --use-float64 "
               "--denoise\n"
               "  homomorphic examples/pic1.png --info\n"
               "Коды возврата: 0 — успех, 1 — ошибка обработки, "
               "2 — ошибка аргументов.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?",
                        help="входной файл или папка с изображениями")
    parser.add_argument("-o", "--out", default=None,
                        help="выходной файл или папка (по умолчанию "
                             "суффикс _processed рядом со входом)")
    parser.add_argument("--lf", type=float, default=0.75,
                        help="усиление НЧ (освещённость), по умолчанию 0.75")
    parser.add_argument("--hf", type=float, default=2.0,
                        help="усиление ВЧ (детали), по умолчанию 2.0")
    parser.add_argument("--d0", default="auto",
                        help="частота среза: auto (min(n,m)/4) или число px")
    parser.add_argument("--order", type=int, default=2,
                        help="порядок фильтра, по умолчанию 2")
    parser.add_argument("--ripple", type=float, default=1.0,
                        help="неравномерность Чебышёва, дБ (по умолчанию 1)")
    parser.add_argument("--filter", dest="filter_name", default="butterworth",
                        choices=("butterworth", "gaussian", "chebyshev1"),
                        help="семейство ФНЧ/ФВЧ (по умолчанию butterworth)")
    parser.add_argument("--mode", default=None,
                        choices=("bw", "rgb", "ycbcr", "rct"),
                        help="режим: bw для оттенков серого, "
                             "rgb|ycbcr|rct для цвета; "
                             "по умолчанию — по типу кадра")
    parser.add_argument("--bits", type=int, default=8,
                        choices=(8, 10, 12, 16),
                        help="разрядность вывода (по умолчанию 8)")
    parser.add_argument("--output", default=None,
                        choices=("srgb", "percentile", "percentile_ycbcr",
                                 "gamma", "no", "none"),
                        help="растяжка диапазона (none = no); по умолчанию "
                             "percentile, для ycbcr/rct — percentile_ycbcr")
    parser.add_argument("--gamma", type=float, default=None,
                        help="гамма для --output gamma (по умолчанию 2.2)")
    parser.add_argument("--low", type=float, default=None,
                        help="нижняя перцентиль-отсечка растяжки")
    parser.add_argument("--high", type=float, default=None,
                        help="верхняя перцентиль-отсечка растяжки")
    parser.add_argument("--denoise", action="store_true",
                        help="включить шумоподавление (bilateral или "
                             "adaptive_median)")
    parser.add_argument("--denoise-method", dest="denoise_method",
                        default="bilateral",
                        help="метод(ы) шумоподавления: bilateral (по "
                             "умолчанию), adaptive_median (AMF для шума "
                             "«соль и перец») или оба через '+', "
                             "например bilateral+adaptive_median")
    parser.add_argument("--denoise-max-radius", type=int,
                        default=AMF_RADIUS_DEFAULT, metavar="R",
                        help="максимальный полуразмер окна AMF "
                             "(по умолчанию 3, окно до 7x7)")
    parser.add_argument("--place", default="after", choices=DENOISE_PLACES,
                        help="позиция denoise: off|before|after|"
                             "before_and_after (по умолчанию after)")
    parser.add_argument("--pad", default="reflect",
                        choices=("zero", "reflect"),
                        help="дополнение до степени двойки "
                             "(по умолчанию reflect)")
    parser.add_argument("--window", default=None, choices=("hann", "tukey"),
                        help="окно перед БПФ (по умолчанию нет)")
    parser.add_argument("--transform", default="fft",
                        choices=("fft", "dct"),
                        help="базис частотного преобразования: fft "
                             "(БПФ, по умолчанию) или dct (ортонормированное "
                             "ДКП-II; d0 остаётся в бинах БПФ)")
    parser.add_argument("--wb", action="store_true",
                        help="баланс белого (только цвет, режим rgb)")
    parser.add_argument("--parallel", action="store_true",
                        help="параллельная обработка каналов (цвет, rgb)")
    parser.add_argument("--use-float64", action="store_true",
                        help="быстрый float64-тракт (БПФ numpy, "
                             "log2/exp2 в float64)")
    resize_group = parser.add_mutually_exclusive_group()
    resize_group.add_argument("--resize", type=int, default=None,
                              metavar="W",
                              help="изменить ширину до W px "
                                   "(пропорционально)")
    resize_group.add_argument("--downscale", type=float, default=None,
                              metavar="K",
                              help="уменьшить кадр в K раз")
    parser.add_argument("--info", action="store_true",
                        help="показать сведения о кадре и оценку времени "
                             "без запуска фильтра")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    return parser


def main(argv=None) -> int:
    # Точка входа CLI: 0 — успех, 1 — ошибка обработки, 2 — аргументы
    setup_console()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.input is None:
        parser.error("нужен входной файл или папка")
    try:
        _validate(args)
    except _ArgError as exc:
        parser.error(str(exc))
    source = Path(args.input)
    try:
        if args.info:
            return _run_info(source, args)
        return _run_process(source, args)
    except _ArgError as exc:
        parser.error(str(exc))
        return 2
