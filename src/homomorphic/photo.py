"""
Модуль для обработки фотографий

     1. читает и записывает файл с фотографией в формате PNG/JPEG — read_gray,
        write_gray — кадр в оттенках серого; read_rgb, write_rgb — цветной;
        оба принимают bits=8/10/12/16. 10/12-битного режима у PNG нет, поэтому
        такие значения кладутся старшими битами 16-битного контейнера.
        При чтении применяется EXIF orientation (CIPA DC-008, тег 274):
        фотоаппараты хранят кадр повёрнутым, а ориентацию пишут в метаданные.
    2. возвращает пикселы как есть, включая нули: обработку
       неположительных яркостей (подъём до MIN_VALUE перед log2 и
       обнуление на выходе) выполняет сам гомоморфный фильтр;
    3. exp2 после усиления ВЧ даёт значения далеко за 255, а в файл нужен
       фиксированный диапазон — to_uint8, to_uint10, to_uint12, to_uint16
       переводят значения в 0..2^bits-1 способом _output_types (по умолчанию
       линейная растяжка; есть точный sRGB-перенос IEC 61966-2-1);
    4. по желанию убирает шум готового кадра — denoise (билатерный фильтр
       или адаптивный медианный фильтр), выключен по умолчанию;
    5. метод process() объединяет всю обработку (вход → apply → to_uintN)
       с гибким размещением denoise: off/before/after/before_and_after,
       чтобы можно было сравнивать влияние фильтра до и после
       гомоморфного преобразования.

Кадр дополняется до степени двойки (pad="reflect" по умолчанию), так как
это нужно для БПФ по методу Кули-Тьюки.

Ссылки:
 1. W3C. Portable Network Graphics (PNG) Specification, Third Edition.
    W3C Recommendation, 24 June 2025.
    https://www.w3.org/TR/2025/REC-png-3-20250624/;
 2. IEC 61966-2-1:1999. Multimedia systems and equipment — Colour
    measurement and management — Part 2-1: Colour management — Default
    RGB colour space — sRGB;
 3. CIPA DC-008-2012. Exchangeable image file format for digital still
    cameras: Exif Version 2.3. Camera & Imaging Products Association,
    2012;
 4. IEEE Std 754-2019. IEEE Standard for Floating-Point Arithmetic.
    New York: IEEE, 2019;
 5. Tomasi C., Manduchi R. Bilateral Filtering for Gray and Color
    Images // Proc. IEEE Intl. Conf. on Computer Vision. 1998.
    P. 839–846;
 6. Muratbekova M. et al. Color Models in Image Processing: A Review
    and Experimental Comparison. arXiv:2510.00584, 2025;
 7. Hwang H., Haddad R.A. Adaptive Median Filters: New Algorithms and
    Results // IEEE Transactions on Image Processing. 1995. Vol. 4,
    No. 4. P. 499–502. DOI: 10.1109/83.370679.
"""

import inspect
import struct
import zlib

import numpy as np
from PIL import Image, ImageOps

from . import filtration
from .color_filter import (CHANNELS, rgb_to_ycbcr, ycbcr_to_rgb)
from .filter import homomorphic_filter


# Границы растяжки диапазона
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5

GAMMA_DEFAULT = 2.2

# Разрядность вывода: bits -> верх диапазона 0..MAX_UINT[bits].
# 10- и 12-битного PNG нет, поэтому dtype для таких — uint16.
# 16-битные TIFF и JPEG 2000 поддерживаются.
MAX_UINT = {8: 255, 10: 1023, 12: 4095, 16: 65535}
BITS_DEFAULT = 8

# Лимит пикселей при чтении 16-битного PNG.
# PNG spec §13.3; Pillow MAX_IMAGE_PIXELS по умолчанию ≈ 89 Мп.
# 2^28 ≈ 268 Мп (16K×16K) — с запасом для научных изображений.
MAX_PIXELS = 2**28

# PNG ancillary chunks для корректной цветовой интерпретации:
# sRGB — W3C PNG 3rd ed. §11.3.2.5 (rendering intent 0 = perceptual,
# для фотографий); gAMA 45455 — рекомендуется spec для совместимости
_SRGB_RENDERING_INTENT = bytes([0])  # 0 = perceptual
_GAMA_CHUNK = struct.pack(">I", 45455)


def read_gray(path, bits: int = BITS_DEFAULT) -> np.ndarray:
    # Прочитать изображение как одноканальную матрицу float64 формы (n, m)
    if bits not in MAX_UINT:
        raise ValueError(
            f"Неизвестная разрядность: {bits}. Доступные: {sorted(MAX_UINT)}."
        )
    with Image.open(path) as picture:
        # EXIF orientation (CIPA DC-008): фотоаппараты/телефоны хранят
        # кадр повёрнутым, а ориентацию пишут в тег 274. Применяем её,
        # иначе фильтр обработает повёрнутый кадр и сохранит без тега.
        container = picture.format
        picture = ImageOps.exif_transpose(picture)
        if picture.mode in ("I;16", "I;16B", "I;16L"):
            values = np.asarray(picture, dtype=np.uint16)
            if container == "PNG" and bits < 16:
                values = values >> (16 - bits)
            values = values.astype(np.float64)
        else:
            values = np.asarray(picture.convert("L"), dtype=np.float64)
    return values


SHIFT_TO_TOP = (".PNG",)


def write_gray(path, values: np.ndarray, bits: int = BITS_DEFAULT) -> None:
    """
    Записать матрицу яркости в файл.

    Параметры:
        path: путь к файлу (расширение выбирает контейнер)
        values: результат to_uint8 (uint8) или to_uint10/to_uint12/to_uint16
        bits: разрядность значений values — 8, 10, 12 или 16
    """
    if bits not in MAX_UINT:
        raise ValueError(
            f"Неизвестная разрядность: {bits}. Доступные: {sorted(MAX_UINT)}."
        )
    if bits == 8:
        values = np.asarray(values)
        if values.dtype != np.uint8:
            raise ValueError(
                f"Кадр записывается в 8 бит, передан dtype {values.dtype}: "
                f"нужен photo_filter.to_uint8"
            )
        Image.fromarray(values, mode="L").save(path)
        return
    if str(path).upper().endswith(SHIFT_TO_TOP):
        _png_write_16(path, values, bits)
        return
    values = np.clip(np.asarray(values), 0, MAX_UINT[bits]).astype(np.uint16)
    Image.fromarray(values).save(path)


# Режимы с альфа-каналом
_ALPHA_MODES = ("RGBA", "RGBa", "LA", "La", "PA")

# PNG: сигнатура и соответствие «число каналов -> тип цвета» Truecolour.
# Цветной PNG высоких разрядностей бывает только 16-битным (8 или 16 в
# спецификации), 10/12 бит кладутся старшими битами контейнера.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_COLOR_TYPE = {CHANNELS: 2, CHANNELS + 1: 6}
_PNG_CHANNELS = {2: CHANNELS, 6: CHANNELS + 1}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    # Собрать чанк PNG: длина (4), тег (4), данные, CRC32 тега и данных
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def _png_write_16(path, values: np.ndarray, bits: int) -> None:
    """
    Записать кадр в 16-битный PNG: (n, m) — Greyscale, (n, m, 3) —
    Truecolour, (n, m, 4) — Truecolour+Alpha. 10/12 бит кладутся
    старшими битами 16-битного контейнера.

    Служебные чанки (W3C PNG 3rd ed. §11.3.2):
        sBIT — число значащих битов; по §13.12 любой декодер восстановит
               исходные 10/12-битные значения сдвигом вправо;
        gAMA 45455 — степенная передаточная характеристика sRGB;
        sRGB (rendering intent 0 = perceptual) — для цветовых типов,
               spec рекомендует писать его вместе с gAMA.

    IDAT сжимается построчно через compressobj: в памяти не удерживается
    одновременно весь несжатый поток и сжатые данные (spec §12.10).
    """
    arr = np.clip(np.asarray(values), 0, MAX_UINT[bits]).astype(np.uint16)
    if bits < 16:
        arr = arr << (16 - bits)
    if arr.ndim == 2:
        height, width = arr.shape
        channels, color_type = 1, 0
    else:
        height, width, channels = arr.shape
        color_type = _PNG_COLOR_TYPE[channels]
    compressor = zlib.compressobj(6)
    parts = []
    for y in range(height):
        line = np.empty(1 + width * channels * 2, dtype=np.uint8)
        line[0] = 0                      # фильтр None
        line[1:] = arr[y].astype(">u2").view(np.uint8).reshape(-1)
        parts.append(compressor.compress(line.tobytes()))
    parts.append(compressor.flush())
    chunks = [PNG_SIGNATURE,
              _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16,
                                              color_type, 0, 0, 0))]
    if color_type in (2, 6):
        chunks.append(_png_chunk(b"sRGB", _SRGB_RENDERING_INTENT))
    chunks.append(_png_chunk(b"gAMA", _GAMA_CHUNK))
    chunks.append(_png_chunk(b"sBIT", bytes([bits] * channels)))
    chunks.append(_png_chunk(b"IDAT", b"".join(parts)))
    chunks.append(_png_chunk(b"IEND", b""))
    with open(path, "wb") as handle:
        handle.write(b"".join(chunks))


def _png_chunks(data: bytes):
    # Перебрать чанки PNG: (тег, данные); сигнатура уже проверена
    pos = len(PNG_SIGNATURE)
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        end = pos + 12 + length
        if end > len(data):
            raise ValueError("PNG повреждён: чанк выходит за конец файла")
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        stored_crc = struct.unpack(">I", data[pos + 8 + length:
                                              pos + 12 + length])[0]
        computed_crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        if stored_crc != computed_crc:
            tag_ascii = tag.decode("ascii", errors="replace")
            raise ValueError(
                f"PNG повреждён: CRC чанка «{tag_ascii}» не совпадает")
        yield tag, payload
        pos = end


def _png_unfilter(raw: bytes, height: int, width: int,
                  channels: int) -> np.ndarray:
    """
    Отменить построчные PNG-фильтры (типы 0-4), вернуть байты (h, stride).
    """
    stride = width * channels * 2
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise ValueError(
            f"PNG повреждён: распаковано {len(raw)} байт, "
            f"ожидалось {expected}")
    lines = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride + 1)
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int64)
    bpp = channels * 2
    for y in range(height):
        filt = int(lines[y, 0])
        line = lines[y, 1:].astype(np.int64)
        if filt == 0:                      # None
            cur = line
        elif filt == 1:                    # Sub
            cur = line.copy()
            for start in range(bpp):
                cur[start::bpp] = np.cumsum(cur[start::bpp]) & 0xFF
        elif filt == 2:                    # Up
            cur = (line + prev) & 0xFF
        elif filt in (3, 4):               # Average / Paeth
            cur = line.copy()
            for start in range(bpp):
                col = cur[start::bpp].tolist()
                up = prev[start::bpp].tolist()
                left = upleft = 0
                if filt == 3:
                    for j, raw in enumerate(col):
                        left = (raw + ((left + up[j]) >> 1)) & 0xFF
                        col[j] = left
                else:
                    for j, raw in enumerate(col):
                        up_j = up[j]
                        p = left + up_j - upleft
                        pa = abs(p - left)
                        pb = abs(p - up_j)
                        pc = abs(p - upleft)
                        if pa <= pb and pa <= pc:
                            pred = left
                        elif pb <= pc:
                            pred = up_j
                        else:
                            pred = upleft
                        left = (raw + pred) & 0xFF
                        col[j] = left
                        upleft = up_j
                cur[start::bpp] = col
        else:
            raise ValueError(f"PNG: неизвестный тип фильтра {filt}")
        out[y] = cur.astype(np.uint8)
        prev = out[y].astype(np.int64)
    return out


def _png_read_color16(path, bits: int) -> np.ndarray:
    """
    Прочитать 16-битный цветной PNG (Truecolour / Truecolour+Alpha) точно.

    Pillow отдаёт 16-битный RGB как 8-битный (старшие байты), поэтому
    контейнер разбирается здесь: IHDR, IDAT, снятие фильтров, отсчёты
    big-endian. При bits < 16 значения сдвигаются вправо на ``16 - bits``
    — обратно к записи через _png_write_color16.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path}: не PNG-файл")
    header = None
    idat = []
    for tag, payload in _png_chunks(data):
        if tag == b"IHDR":
            if len(payload) != 13:
                raise ValueError(f"{path}: IHDR неверной длины")
            header = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat.append(payload)
        elif tag == b"IEND":
            break
    if header is None:
        raise ValueError(f"{path}: в PNG нет IHDR")
    width, height, depth, color_type, _, _, interlace = header
    # Декодер должен защищаться от огромных размеров до распаковки IDAT
    if width == 0 or height == 0:
        raise ValueError(
            f"{path}: размер {width}×{height} недопустим (нули запрещены)")
    if width * height > MAX_PIXELS:
        raise ValueError(
            f"{path}: {width}×{height} = {width * height} пикселов "
            f"превышает лимит {MAX_PIXELS}")
    if depth != 16:
        raise ValueError(
            f"{path}: bit depth {depth}, ожидается 16 "
            f"(10/12 бит хранятся в 16-битном контейнере)")
    if color_type not in _PNG_CHANNELS:
        raise ValueError(
            f"{path}: color type {color_type}, ожидается 2 (RGB) "
            f"или 6 (RGBA)")
    if interlace != 0:
        raise ValueError(f"{path}: Adam7 interlace не поддерживается")
    channels = _PNG_CHANNELS[color_type]
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error as exc:
        raise ValueError(f"{path}: IDAT не распаковывается ({exc})") from exc
    unfiltered = _png_unfilter(raw, height, width, channels)
    values = unfiltered.view(">u2").reshape(height, width, channels)
    if bits < 16:
        values = values >> (16 - bits)
    return values.astype(np.float64)


def read_rgb(path, bits: int = BITS_DEFAULT) -> np.ndarray:
    """
    Прочитать цветной кадр float64: (n, m, 3) или (n, m, 4).

    Источник с альфой (RGBA, LA, PA, палитра с прозрачностью) приводится
    к RGBA — альфа сохраняется четвёртым каналом и не меняется.

    Параметры:
        path: путь к файлу
        bits: разрядность значений — 8 (по умолчанию) или 10/12/16 для
              16-битного PNG: 10/12 бит снимаются сдвигом с верхних битов,
              как их кладёт write_rgb. 8-битные файлы читаются как есть
              (0..255) при любой разрядности; для 10/12/16 требуется
              цветной 16-битный PNG, иначе ValueError.

    Исключения:
        ValueError: bits вне 8/10/12/16 или файл не 16-битный цветной PNG
    """
    if bits not in MAX_UINT:
        raise ValueError(
            f"Неизвестная разрядность: {bits}. Доступные: {sorted(MAX_UINT)}."
        )
    if bits > 8:
        with open(path, "rb") as handle:
            signature = handle.read(len(PNG_SIGNATURE))
        if signature != PNG_SIGNATURE:
            raise ValueError(
                f"{path}: {bits}-битный цвет читается только из PNG "
                f"(в других контейнерах Pillow отдаёт 8 бит на канал)")
        values = _png_read_color16(path, bits)
    else:
        with Image.open(path) as picture:
            picture = ImageOps.exif_transpose(picture)
            has_alpha = (
                picture.mode in _ALPHA_MODES or "transparency" in picture.info
            )
            mode = "RGBA" if has_alpha else "RGB"
            values = np.asarray(picture.convert(mode), dtype=np.float64)
    return values


def write_rgb(path, values: np.ndarray,
              bits: int = BITS_DEFAULT) -> None:
    """
    Записать цветной кадр: (n, m, 3) как RGB, (n, m, 4) как RGBA.

    Альфа-канал без изменений — прозрачность сохраняется. Контейнер
    должен поддерживать альфу: PNG и TIFF — да, JPEG — нет.

    Параметры:
        path: путь к файлу (10/12/16 бит пишутся только в .png)
        values: кадр после to_uintN: uint8 для bits=8, uint16 для bits>8
        bits: разрядность значений — 8, 10, 12 или 16.

    Исключения:
        ValueError: неверная форма, bits вне 8/10/12/16, dtype не uint8
                    при bits=8 или bits>8 вне PNG
    """
    if bits not in MAX_UINT:
        raise ValueError(
            f"Неизвестная разрядность: {bits}. Доступные: {sorted(MAX_UINT)}."
        )
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[2] not in (CHANNELS, CHANNELS + 1):
        raise ValueError(
            f"Ожидается кадр (n, m, {CHANNELS}) или "
            f"(n, m, {CHANNELS + 1}), получена форма {values.shape}"
        )
    if bits == 8:
        if values.dtype != np.uint8:
            raise ValueError(
                f"Цветной кадр записывается в 8 бит,"
                f"передан dtype {values.dtype}: "
                f"нужен photo_filter.to_uint8"
            )
        mode = "RGBA" if values.shape[2] == CHANNELS + 1 else "RGB"
        Image.fromarray(values, mode=mode).save(path)
        return
    if not str(path).upper().endswith(SHIFT_TO_TOP):
        raise ValueError(
            f"{path}: {bits}-битный цвет пишется только в PNG "
            f"(Pillow не умеет 16-битный RGB других контейнеров)"
        )
    _png_write_16(path, values, bits)


def _limits(values: np.ndarray, low: float,
            high: float) -> tuple[float, float]:
    # Границы диапазона: low/high — перцентили; None — min/max
    # (выбросы не отсекаются).
    if low is None and high is None:
        return values.min(), values.max()
    if low is None:
        low = 0.0
    if high is None:
        high = 100.0
    return np.percentile(values, [low, high])


def _no_stretch(values: np.ndarray, maximum: float) -> np.ndarray:
    # Без изменений
    return values


def _percentile_stretch(values: np.ndarray, maximum: float,
                        low: float = LOW_PERCENTILE,
                        high: float = HIGH_PERCENTILE) -> np.ndarray:
    # Линейная растяжка отсечек low/high до 0..maximum
    lo, hi = _limits(values, low, high)
    if hi <= lo:
        return values
    return (values - lo) * (maximum / (hi - lo))


def _percentile_ycbcr_stretch(values: np.ndarray, maximum: float,
                              low: float = LOW_PERCENTILE,
                              high: float = HIGH_PERCENTILE) -> np.ndarray:
    # Перцентильная растяжка только по яркости (Y)
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 3:
        return _percentile_stretch(source, maximum, low, high)
    ycc = rgb_to_ycbcr(source)
    lo, hi = _limits(ycc[..., 0], low, high)
    if hi <= lo:
        return source
    ycc[..., 0] = (ycc[..., 0] - lo) * (maximum / (hi - lo))
    return ycbcr_to_rgb(ycc)


def _gamma_stretch(values: np.ndarray, maximum: float,
                   gamma: float = GAMMA_DEFAULT,
                   low: float = None, high: float = None) -> np.ndarray:
    # Гамма-коррекция после нормировки
    lo, hi = _limits(values, low, high)
    if hi <= lo:
        return values
    normalized = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return maximum * np.power(normalized, 1.0 / gamma)


def _srgb_stretch(values: np.ndarray, maximum: float,
                  low: float = None, high: float = None) -> np.ndarray:
    # Перенос в sRGB по IEC 61966-2-1: кусочно-линейная функция
    # (линейный сегмент в тенях + степень 2.4), а не чистая гамма 2.2
    lo, hi = _limits(values, low, high)
    if hi <= lo:
        return values
    normalized = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    srgb = np.where(
        normalized <= 0.0031308,
        12.92 * normalized,
        1.055 * np.power(normalized, 1.0 / 2.4) - 0.055,
    )
    return maximum * srgb


_output_types = {
    "no": _no_stretch,
    "percentile": _percentile_stretch,
    "percentile_ycbcr": _percentile_ycbcr_stretch,
    "gamma": _gamma_stretch,
    "srgb": _srgb_stretch,
}

OUTPUT_DEFAULT = "percentile"


def _to_uint(values: np.ndarray, bits: int, output: str,
             alpha_scale: float = 1.0, **params) -> np.ndarray:
    # Общий перевод результата фильтра в bits бит (0..MAX_UINT[bits]).
    # Растяжка считается по цветовым каналам; alpha_scale пересчитывает
    # разрядность альфа-канала (например, 257 для 8 -> 16 бит)
    source = np.asarray(values)
    alpha = None
    if source.ndim == 3 and source.shape[2] == CHANNELS + 1:
        alpha = source[..., CHANNELS]
        source = source[..., :CHANNELS]
    if bits not in MAX_UINT:
        raise ValueError(
            f"Неизвестная разрядность: {bits}. Доступные: {sorted(MAX_UINT)}."
        )
    if output not in _output_types:
        raise ValueError(
            f"Неизвестный режим вывода: '{output}'. "
            f"Доступные: {sorted(_output_types)}."
        )
    policy_of = _output_types[output]
    declared = [name for name in inspect.signature(policy_of).parameters
                if name not in ("values", "maximum")]
    unknown = sorted(set(params) - set(declared))
    if unknown:
        raise ValueError(
            f"Режим '{output}' не принимает параметры: {unknown}. "
            f"Доступны: {sorted(declared)}."
        )
    maximum = float(MAX_UINT[bits])
    scaled = policy_of(np.asarray(source, dtype=np.float64), maximum,
                       **params)
    # IEEE 754: NaN/Inf не должны попадать в astype (поведение
    # неопределено). NaN -> 0, +Inf -> максимум шкалы, -Inf -> 0.
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=maximum, neginf=0.0)
    clipped = np.clip(np.floor(scaled + 0.5), 0, maximum)
    result = clipped.astype(np.uint8 if bits == 8 else np.uint16)
    if alpha is not None:
        alpha = np.nan_to_num(np.asarray(alpha, dtype=np.float64) *
                              alpha_scale, nan=0.0, posinf=maximum,
                              neginf=0.0)
        alpha = np.clip(np.floor(alpha + 0.5), 0, maximum)
        result = np.concatenate(
            [result, alpha.astype(result.dtype)[..., np.newaxis]], axis=2)
    return result


# Шумоподавление: билатерный фильтр или адаптивный медианный

DENOISE_DEFAULT = False  # выключено
DENOISE_RADIUS = 2          # окно (2*radius + 1)^2 = 5x5
DENOISE_SIGMA_SPACE = 1.0   # спад веса с расстоянием, пиксели
DENOISE_SIGMA_RANGE = 15.0  # спад веса с разностью яркости, отсчёты шкалы

# Адаптивный медианный фильтр: максимальный полуразмер окна (S_max = 7)
AMF_RADIUS_DEFAULT = 3

# Методы шумоподавления, их параметры и допустимые позиции.
# Методы можно комбинировать через "+" (порядок важен) или кортежем.
DENOISE_METHODS = ("bilateral", "adaptive_median")
DENOISE_METHOD_DEFAULT = "bilateral"
DENOISE_METHOD_PARAMS = {
    "bilateral": ("radius", "sigma_space", "sigma_range"),
    "adaptive_median": ("max_radius",),
}
DENOISE_PLACES = ("off", "before", "after", "before_and_after")
DENOISE_PLACE_DEFAULT = "after"


def normalize_denoise_methods(method) -> tuple:
    """
    Нормализовать метод(ы) шумоподавления в кортеж.

    method: "bilateral", "adaptive_median", "bilateral+adaptive_median"
            (строка через "+") или последовательность имён методов;
            порядок сохраняется, повторы убираются.

    Исключения:
        ValueError: если имя метода неизвестно или список пуст
    """
    if isinstance(method, str):
        parts = [part.strip() for part in method.split("+")]
    else:
        try:
            parts = [str(part).strip() for part in method]
        except TypeError:
            raise ValueError(
                f"Неизвестный метод шумоподавления: {method!r}. "
                f"Доступные: {DENOISE_METHODS} (можно через '+')."
            )
    if not parts or any(part not in DENOISE_METHODS for part in parts):
        raise ValueError(
            f"Неизвестный метод шумоподавления: {method!r}. "
            f"Доступные: {DENOISE_METHODS} (можно через '+')."
        )
    methods = []
    for part in parts:
        if part not in methods:
            methods.append(part)
    return tuple(methods)


class photo_filter:
    """
    Пример использования:
        photo = read_gray("examples/pic1.png")
        f = photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30)
        write_gray("examples/pic1_processed.png", f.to_uint8(f.apply(photo)))

    Шумоподавление встроено в обработку через process(): флаг denoise
    включает выбранный метод или цепочку методов (denoise_method:
    bilateral, adaptive_median или "bilateral+adaptive_median"),
    filter_place задаёт, где именно она стоит — до гомоморфного фильтра
    (before), после него (after) или с обеих сторон (before_and_after).
    """

    def __init__(
        self,
        lf_filter: str = filtration.DEFAULT_LF_FILTER,
        hf_filter: str = filtration.DEFAULT_HF_FILTER,
        lf_gain: float = 1.0,
        hf_gain: float = 1.0,
        d0: float = filtration.D0_DEFAULT,
        order: int = filtration.ORDER_DEFAULT,
        pad: str = "reflect",
        window: str = None,
        denoise: bool = DENOISE_DEFAULT,
        filter_place: str = DENOISE_PLACE_DEFAULT,
        denoise_radius: int = DENOISE_RADIUS,
        denoise_sigma_space: float = DENOISE_SIGMA_SPACE,
        denoise_sigma_range: float = DENOISE_SIGMA_RANGE,
        use_float64: bool = False,
        ripple: float = filtration.RIPPLE_DEFAULT,
        denoise_method: str = DENOISE_METHOD_DEFAULT,
        denoise_max_radius: int = AMF_RADIUS_DEFAULT,
        transform: str = "fft",
    ):
        """
        Параметры шумоподавления:
            denoise: master-переключатель шумоподавления
            filter_place: "off" | "before" | "after" | "before_and_after";
                имеет смысл только при denoise=True
            denoise_method: "bilateral" | "adaptive_median" |
                "bilateral+adaptive_median" (порядок применения — как в
                строке; можно кортежем имён)
            denoise_radius / denoise_sigma_space / denoise_sigma_range:
                параметры bilateral; sigma_range задан в отсчётах шкалы
                8 бит и автоматически масштабируется для вывода другой
                разрядности на выходе из обработки
            denoise_max_radius: максимальный полуразмер окна AMF
                (окна 3x3 ... (2*denoise_max_radius+1)^2)
            use_float64: True — быстрый float64-тракт фильтра
            ripple: неравномерность Чебышёва в полосе, дБ
            transform: "fft" (по умолчанию) — БПФ; "dct" — ДКП-II
        """
        if filter_place not in DENOISE_PLACES:
            raise ValueError(
                f"Неизвестная позиция шумоподавления: '{filter_place}'. "
                f"Доступные: {DENOISE_PLACES}."
            )
        methods = normalize_denoise_methods(denoise_method)
        self._filter = homomorphic_filter(
            lf_filter, hf_filter, lf_gain, hf_gain, d0, order,
            ripple=ripple, use_float64=use_float64, transform=transform,
        )
        self._pad = pad
        self._window = window
        self._denoise = bool(denoise)
        self._filter_place = filter_place
        self._denoise_methods = methods
        self._denoise_method = "+".join(methods)
        self._denoise_params = {}
        if "bilateral" in methods:
            self._denoise_params.update(
                radius=denoise_radius,
                sigma_space=denoise_sigma_space,
                sigma_range=denoise_sigma_range,
            )
        if "adaptive_median" in methods:
            self._denoise_params["max_radius"] = denoise_max_radius

    @property
    def filter_place(self) -> str:
        # Куда встроен denoise (только при denoise=True)
        return self._filter_place

    @property
    def denoise(self) -> bool:
        return self._denoise

    @property
    def denoise_method(self) -> str:
        # Метод(ы) шумоподавления: bilateral, adaptive_median или через "+"
        return self._denoise_method

    def _stage_active(self, stage: str, on: bool = None,
                      place: str = None) -> bool:
        # Активен ли denoise на данном этапе ("before"/"after")
        enabled = self._denoise if on is None else bool(on)
        current = self._filter_place if place is None else place
        if not enabled or current == "off":
            return False
        if stage == "before":
            return current in ("before", "before_and_after")
        return current in ("after", "before_and_after")

    def process(
        self,
        image: np.ndarray,
        bits: int = BITS_DEFAULT,
        output: str = OUTPUT_DEFAULT,
        filter_place: str = None,
        denoise: bool = None,
        **params,
    ) -> np.ndarray:
        """
        Полный цикл: вход -> (denoise before) -> apply -> to_uintN ->
        (denoise after).

        Параметры:
            image: матрица (numpy.ndarray или путь к файлу)
            bits: разрядность вывода — 8, 10, 12 или 16
            output: режим растяжки для to_uintN (см. to_uint8)
            filter_place: переопределить позицию из __init__ для этого вызова
            denoise: переопределить флаг из __init__ для этого вызова
            **params: параметры выбранного режима растяжки (low, high, gamma)

        Возвращает:
            numpy.ndarray: кадр dtype uint8 (bits=8) или uint16 (bits>8)

        Исключения:
            ValueError: при неизвестном filter_place или bits/output
        """
        place = self._filter_place if filter_place is None else filter_place
        if place not in DENOISE_PLACES:
            raise ValueError(
                f"Неизвестная позиция шумоподавления: '{place}'. "
                f"Доступные: {DENOISE_PLACES}."
            )
        on = self._denoise if denoise is None else bool(denoise)

        if not isinstance(image, np.ndarray):
            image = read_gray(image)
        source = np.asarray(image, dtype=np.float64)

        if self._stage_active("before", on, place):
            source = _apply_denoise(source, self._denoise_methods,
                                    self._denoise_params)

        filtered = self.apply(source)
        result = _to_uint(filtered, bits, output, **params)

        if self._stage_active("after", on, place):
            kwargs = dict(self._denoise_params)
            if "bilateral" in self._denoise_methods and bits != 8:
                # sigma_range откалиброван на шкалу 8 бит
                kwargs["sigma_range"] *= MAX_UINT[bits] / MAX_UINT[8]
            result = _apply_denoise(result, self._denoise_methods, kwargs)
        return result

    def apply(self, image: np.ndarray) -> np.ndarray:

        """
        Применить гомоморфный фильтр к фотографии.

        Параметры:
            image: матрица (numpy.ndarray или путь к файлу)

        Возвращает:
            numpy.ndarray: результат (int64) формы входа; диапазон не
                           ограничен 0..255, поэтому нужен to_uint8
        """
        if not isinstance(image, np.ndarray):
            image = read_gray(image)
        image = np.asarray(image, dtype=np.float64)
        return self._filter.apply(image, pad=self._pad, window=self._window)

    @staticmethod
    def to_uint8(values: np.ndarray, output: str = OUTPUT_DEFAULT,
                 **params) -> np.ndarray:
        """
        Перевести результат фильтра в 8 бит (0..255, dtype uint8)

        Параметры:
            values: матрица результата apply (диапазон не ограничен 0..255)
            output: "percentile" — линейная растяжка (по умолчанию),
                    "percentile_ycbcr" — растяжка только по яркости Y,
                    "no" — только обрезка к 0..255,
                    "gamma" — гамма-коррекция после нормировки к [0, 1],
                    "srgb" — точный sRGB OETF (IEC 61966-2-1, кусочно-
                        линейный: линейный сегмент в тенях + степень 2.4).
            **params: параметры выбранного режима:
                    "percentile", "percentile_ycbcr", "srgb": low, high —
                        перцентили-отсечки;
                    "gamma": gamma, low, high.
        """
        return _to_uint(values, 8, output, **params)

    @staticmethod
    def to_uint10(values: np.ndarray, output: str = OUTPUT_DEFAULT,
                  **params) -> np.ndarray:
        # Перевести результат фильтра в 10 бит (0..1023, dtype uint16)
        return _to_uint(values, 10, output, **params)

    @staticmethod
    def to_uint12(values: np.ndarray, output: str = OUTPUT_DEFAULT,
                  **params) -> np.ndarray:
        # Вывод в 12 бит (0..4095, dtype uint16)
        return _to_uint(values, 12, output, **params)

    @staticmethod
    def to_uint16(values: np.ndarray, output: str = OUTPUT_DEFAULT,
                  **params) -> np.ndarray:
        # Вывод в 16 бит (0..65535, dtype uint16)
        return _to_uint(values, 16, output, **params)



def bilateral(
    values: np.ndarray,
    radius: int = DENOISE_RADIUS,
    sigma_space: float = DENOISE_SIGMA_SPACE,
    sigma_range: float = DENOISE_SIGMA_RANGE,
) -> np.ndarray:
    """
    Билатерный фильтр: среднее по окну, где вес соседа — произведение
    гауссова веса по расстоянию (sigma_space) и гауссова веса по разности
    яркостей (sigma_range).

    Считается в float64: это последний шаг перед записью, целая шкала уже
    выбрана, mpfr избыточна.

    Параметры:
        values: готовый кадр (n, m), (n, m, 3) или (n, m, 4) после to_uintN;
                для RGBA альфа-канал не меняется
        radius: полуразмер окна, кадр обрабатывается окном (2*radius + 1)^2
        sigma_space: вес соседа на расстоянии d — гаусс с сигмой в пикселах
        sigma_range: вес соседа с разностью яркости dr — в отсчётах шкалы
                     вывода (15 для 8 бит, ~3850 для 16)
        край кадра дополняется зеркально с повтором края (как pad="reflect")

    Возвращает:
        numpy.ndarray: кадр той же формы и dtype (целой dtype — с округлением
                       к ближайшему и обрезкой диапазона)

    Исключения:
        ValueError: если форма не (n, m), (n, m, 3), (n, m, 4) или параметры
                    невалидны

    Цветной кадр фильтруется одним весом на все каналы: разность яркости —
    сумма квадратов по каналам. Граница, заметная в одном канале, защищает от
    размытия остальные.
    """
    if not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError(f"radius={radius}: ожидается целое число >= 1")
    if sigma_space <= 0 or sigma_range <= 0:
        raise ValueError(
            f"sigma_space={sigma_space}, sigma_range={sigma_range}: "
            f"ожидается оба больше нуля"
        )

    source = np.asarray(values)
    if source.ndim == 3 and source.shape[2] == CHANNELS + 1:
        # Альфа-канал не учитывается: вес считается только по цветовым каналам
        rgb = bilateral(source[..., :CHANNELS], radius=radius,
                        sigma_space=sigma_space, sigma_range=sigma_range)
        return np.concatenate([rgb, source[..., CHANNELS:]], axis=2)
    data = source.astype(np.float64)
    if data.ndim == 2:
        data = data[:, :, None]
    elif data.ndim != 3 or data.shape[2] != CHANNELS:
        raise ValueError(
            f"Ожидается кадр формы (n, m) или (n, m, {CHANNELS}), "
            f"получена форма {source.shape}"
        )

    n, m, channels = data.shape
    padded = np.pad(data, ((radius, radius), (radius, radius), (0, 0)),
                    mode="symmetric")
    total = np.zeros((n, m, channels), dtype=np.float64)
    weight_sum = np.zeros((n, m), dtype=np.float64)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            space = (dy * dy + dx * dx) / (2.0 * sigma_space ** 2)
            window = padded[radius + dy: radius + dy + n,
                            radius + dx: radius + dx + m, :]
            diff = window - data
            # Один вес на все каналы: сумма квадратов разностей по каналам
            range_sq = (diff * diff).sum(axis=2) / (2.0 * sigma_range ** 2)
            weight = np.exp(-(space + range_sq))
            total += window * weight[:, :, None]
            weight_sum += weight

    result = total / weight_sum[:, :, None]
    if source.ndim == 2:
        result = result[:, :, 0]
    if not np.issubdtype(source.dtype, np.integer):
        return result
    limit = np.iinfo(source.dtype)
    result = np.clip(np.floor(result + 0.5), max(limit.min, 0), limit.max)
    return result.astype(source.dtype)


def _adaptive_median_window(padded, margin, radius, row0, row1, width):
    """
    Минимум, максимум и медиана окна (2*radius+1)^2 для полосы строк.

    padded — канал с зеркальным дополнением на margin пикселов,
    row0..row1 — полоса строк исходного канала, width — число столбцов.
    """
    size = 2 * radius + 1
    rows = row1 - row0
    top = row0 + margin - radius
    left = margin - radius
    stack = np.empty((size * size, rows, width), dtype=np.float64)
    k = 0
    for dy in range(size):
        base = top + dy
        for dx in range(size):
            stack[k] = padded[base:base + rows,
                              left + dx:left + dx + width]
            k += 1
    zmin = stack.min(axis=0)
    zmax = stack.max(axis=0)
    mid = size * size // 2
    flat = stack.reshape(size * size, rows * width)
    zmed = np.partition(flat, mid, axis=0)[mid].reshape(rows, width)
    return zmin, zmax, zmed


def _adaptive_median_2d(data: np.ndarray, max_radius: int) -> np.ndarray:
    # На первом радиусе активны почти все пиксели — окна берутся срезами
    # полосами строк; на следующих радиусах активных пикселей обычно
    # единицы, и окна собираются только для них.
    n, m = data.shape
    padded = np.pad(data, max_radius, mode="symmetric")
    result = data.copy()
    unresolved = np.ones((n, m), dtype=bool)
    for radius in range(1, max_radius + 1):
        if not unresolved.any():
            break
        if radius == 1:
            # Полоса строк: стек 9 * rows * m занимает не больше ~32 МБ
            row_bytes = 9 * m * 8
            step = max(1, int(32_000_000 // max(1, row_bytes)))
            for row0 in range(0, n, step):
                row1 = min(n, row0 + step)
                active = unresolved[row0:row1]
                if not active.any():
                    continue
                zmin, zmax, zmed = _adaptive_median_window(
                    padded, max_radius, radius, row0, row1, m)
                z = data[row0:row1]
                # Уровень A: медиана не на границе окна -> уровень B
                stage_a = active & (zmin < zmed) & (zmed < zmax)
                if not stage_a.any():
                    continue
                # Уровень B: z_xy внутри диапазона -> оставить, иначе медиана
                in_range = (zmin < z) & (z < zmax)
                replacement = np.where(in_range, z, zmed)
                result[row0:row1] = np.where(stage_a, replacement,
                                             result[row0:row1])
                unresolved[row0:row1] = active & ~stage_a
            continue
        rows, cols = np.nonzero(unresolved)
        size = 2 * radius + 1
        mid = size * size // 2
        block = max(1, 32_000_000 // (size * size * 8))
        for start in range(0, rows.size, block):
            r = rows[start:start + block]
            c = cols[start:start + block]
            windows = np.empty((size * size, r.size), dtype=np.float64)
            idx = 0
            for dy in range(-radius, radius + 1):
                rr = r + max_radius + dy
                for dx in range(-radius, radius + 1):
                    windows[idx] = padded[rr, c + max_radius + dx]
                    idx += 1
            zmin = windows.min(axis=0)
            zmax = windows.max(axis=0)
            zmed = np.partition(windows, mid, axis=0)[mid]
            z = data[r, c]
            stage_a = (zmin < zmed) & (zmed < zmax)
            in_range = (zmin < z) & (z < zmax)
            replacement = np.where(in_range, z, zmed)
            result[r[stage_a], c[stage_a]] = replacement[stage_a]
            unresolved[r[stage_a], c[stage_a]] = False
    # Неразрешённые пиксели (уровень A не прошёл до S_max) остаются z_xy
    return result


def adaptive_median(
    values: np.ndarray,
    max_radius: int = AMF_RADIUS_DEFAULT,
) -> np.ndarray:
    """
    Адаптивный медианный фильтр (AMF, Hwang & Haddad, 1995) для
    импульсного шума «соль и перец».

    Для каждого пикселя окно начинается с 3x3 и растёт до
    (2*max_radius+1)^2, пока медиана не окажется строго внутри
    диапазона окна (уровень A); затем пиксель вне этого диапазона
    заменяется медианой (уровень B), а пиксель внутри — сохраняется.
    Если на максимальном окне медиана так и лежит на границе (полностью
    однородная область), пиксель остаётся без изменений.

    Считается в float64: это последний шаг перед записью, целая шкала уже
    выбрана, mpfr избыточна.

    Параметры:
        values: готовый кадр (n, m), (n, m, 3) или (n, m, 4) после to_uintN;
                для RGBA альфа-канал не меняется
        max_radius: максимальный полуразмер окна (>= 1); окна 3x3, 5x5, ...
                    вплоть до (2*max_radius+1)^2
        край кадра дополняется зеркально с повтором края (как pad="reflect")

    Возвращает:
        numpy.ndarray: кадр той же формы и dtype (целой dtype — с округлением
                       к ближайшему и обрезкой диапазона)

    Исключения:
        ValueError: если форма не (n, m), (n, m, 3), (n, m, 4) или
                    max_radius не целое >= 1

    Цветной кадр фильтруется покомпонентно: медиана и порядок заданы
    в каждом канале независимо.
    """
    if not isinstance(max_radius, (int, np.integer)) or max_radius < 1:
        raise ValueError(
            f"max_radius={max_radius}: ожидается целое число >= 1")

    source = np.asarray(values)
    if source.ndim == 3 and source.shape[2] == CHANNELS + 1:
        rgb = adaptive_median(source[..., :CHANNELS],
                              max_radius=max_radius)
        return np.concatenate([rgb, source[..., CHANNELS:]], axis=2)
    data = source.astype(np.float64)
    if data.ndim == 2:
        result = _adaptive_median_2d(data, max_radius)
    elif data.ndim == 3 and data.shape[2] == CHANNELS:
        result = np.stack(
            [_adaptive_median_2d(data[:, :, k], max_radius)
             for k in range(CHANNELS)], axis=2)
    else:
        raise ValueError(
            f"Ожидается кадр формы (n, m) или (n, m, {CHANNELS}), "
            f"получена форма {source.shape}"
        )
    if not np.issubdtype(source.dtype, np.integer):
        return result
    limit = np.iinfo(source.dtype)
    result = np.clip(np.floor(result + 0.5), max(limit.min, 0), limit.max)
    return result.astype(source.dtype)


def _apply_denoise(values: np.ndarray, method,
                   params: dict) -> np.ndarray:
    """
    Применить метод(ы) шумоподавления (без проверки enabled).

    method: имя, строка через "+" или последовательность имён;
            порядок применения сохраняется.
    params: параметры методов (radius, sigma_space, sigma_range,
            max_radius); чужие ключи — ValueError.
    """
    methods = normalize_denoise_methods(method)
    allowed = {key for m in methods for key in DENOISE_METHOD_PARAMS[m]}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(
            f"Параметры {sorted(unknown)} не относятся к методам "
            f"{methods}."
        )
    result = values
    for m in methods:
        sub = {key: params[key]
               for key in DENOISE_METHOD_PARAMS[m] if key in params}
        if m == "adaptive_median":
            result = adaptive_median(result, **sub)
        else:
            result = bilateral(result, **sub)
    return result


def denoise(values: np.ndarray, enabled: bool = DENOISE_DEFAULT,
            method: str = DENOISE_METHOD_DEFAULT, **params) -> np.ndarray:
    """
    Шумоподавление; enabled=False — кадр возвращается как есть.
    Идёт ПОСЛЕ to_uint; sigma_range задан в отсчётах шкалы вывода

    Параметры:
        values: кадр после перевода в N бит
        enabled: по умолчанию DENOISE_DEFAULT = False
        method: "bilateral" (по умолчанию), "adaptive_median" или
                "bilateral+adaptive_median" (порядок применения — как в
                строке; можно кортежем имён)
        **params: radius, sigma_space, sigma_range — как у bilateral;
                  max_radius — как у adaptive_median

    Возвращает:
        numpy.ndarray: кадр той же формы и dtype

    Исключения:
        ValueError: если method неизвестен или параметры невалидны
    """
    methods = normalize_denoise_methods(method)
    if not enabled:
        return values
    return _apply_denoise(values, methods, params)
