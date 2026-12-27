"""
Прикладные операции над изображениями.

Температура освещения («холоднее» / «теплее») меняется в гомоморфном
фильтре: усиливается только НЧ по каналам (R, G, B) после разделения
спектра на НЧ и ВЧ и до их сложения:
I = E·R -> log2 -> БПФ -> НЧ·lf_gain + ВЧ·hf_gain -> ОБПФ -> exp2

«Холоднее»: уменьшить R (lf_gain < 1), увеличить B (lf_gain > 1).

Баланс белого: white_balance / white_balance_gains подбирают усиления НЧ
из модели I = E·R. gray_world / gray_world_gains для сравнения.

Замена освещённости по точке или на нейтральный белый: make_E.
"""

import numpy as np
from concurrent.futures.process import BrokenProcessPool

from . import filtration
from .color_filter import (
    CHANNELS, color_homomorphic_filter, _pool, _drop_pool,
)
from .filter import MIN_VALUE, homomorphic_filter, _validate_transform


def temperature_gains(temperature: float) -> tuple:
    # Усиления НЧ по каналам (R, G, B) для сдвига температуры освещения
    if not -1.0 < temperature < 1.0:
        raise ValueError(
            f"temperature={temperature}: ожидается -1 < temperature < 1, "
            f"иначе усиление НЧ станет неположительным"
        )
    return (1.0 - temperature, 1.0, 1.0 + temperature)


def shift_temperature(
    image: np.ndarray,
    temperature: float = 0.01,
    lf_filter: str = filtration.DEFAULT_LF_FILTER,
    hf_filter: str = filtration.DEFAULT_HF_FILTER,
    hf_gain: float = 1.0,
    d0: float = filtration.D0_DEFAULT,
    order: int = filtration.ORDER_DEFAULT,
    pad: str = "reflect",
    window: str = None,
    use_float64: bool = False,
    ripple: float = filtration.RIPPLE_DEFAULT,
    transform: str = "fft",
) -> np.ndarray:
    """
    Сдвинуть температуру освещения цветного изображения.

    Параметры:
        image: цветная матрица (n, m, 3), значения >= 0 (нули
               поднимает и обнуляет на выходе сам гомоморфный фильтр)
        temperature: > 0 — холоднее, < 0 — теплее (|temperature| < 1)
        остальные: как у color_homomorphic_filter (фильтры, hf_gain,
                   d0, order, pad, window, use_float64, ripple,
                   transform)

    Возвращает:
        numpy.ndarray: int64 формы (n, m, 3); диапазон не ограничен 0..255,
        поэтому перед записью нужен photo_filter.to_uint8
    """
    f = color_homomorphic_filter(
        lf_filter, hf_filter, temperature_gains(temperature), hf_gain,
        d0, order, pad, window, use_float64=use_float64,
        ripple=ripple, transform=transform,
    )
    return f.apply(image)


def make_colder(image: np.ndarray, strength: float = 0.01,
                **params) -> np.ndarray:
    # Сделать освещение холоднее (R уменьшить, B увеличить)
    if strength < 0:
        raise ValueError(
            f"strength={strength}: ожидается >= 0; для теплее — make_warmer"
        )
    return shift_temperature(image, strength, **params)


def make_warmer(image: np.ndarray, strength: float = 0.01,
                **params) -> np.ndarray:
    # Сделать освещение теплее (R увеличить, B уменьшить)
    if strength < 0:
        raise ValueError(
            f"strength={strength}: ожидается >= 0; для холоднее — make_colder"
        )
    return shift_temperature(image, -strength, **params)


def _frame_and_roi(image: np.ndarray, mask) -> tuple:
    # Проверить цветной кадр и маску ROI (для АББ); roi=None — весь кадр
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] not in (CHANNELS, CHANNELS + 1):
        raise ValueError(
            f"Ожидается цветной кадр формы (n, m, {CHANNELS}) или "
            f"(n, m, {CHANNELS + 1}), получена форма {values.shape}"
        )
    rgb = values[..., :CHANNELS]
    if mask is None:
        return rgb, None
    roi = np.asarray(mask, dtype=bool)
    if roi.shape != rgb.shape[:2]:
        raise ValueError(
            f"mask: ожидается форма {rgb.shape[:2]}, получена {roi.shape}")
    if not roi.any():
        raise ValueError("mask: маска пуста — оценивать не по чему")
    return rgb, roi


def _roi_gains(values: np.ndarray, roi, name: str) -> tuple:
    # Средние каналов по ROI, приведённые к общему уровню: target / mean_k
    if roi is None:
        means = values.mean(axis=(0, 1))
    else:
        means = values[roi].mean(axis=0)
    if np.any(means <= 0.0):
        raise ValueError(
            f"{name}: канал вырожден по маске, "
            f"means = {np.round(means, 3).tolist()}"
        )
    target = means.mean()
    return tuple(float(target / v) for v in means)


def white_balance_gains(image: np.ndarray, mask=None) -> tuple:
    """
    Подобрать усиления НЧ по каналам для баланса белого.

    На нейтральном материале отражение R одинаково по каналам, поэтому
    требуем равенства средних log2 по каналам:

        L_k = mean(log2 I_k | mask),   lf_gain_k = mean(L) / L_k

    Параметры:
        image: цветной кадр (n, m, 3) или (n, m, 4); альфа не участвует
        mask: bool (n, m) — ROI нейтрального материала; None — весь кадр
              (автоматический режим без знания ROI)

    Возвращает:
        tuple: (lf_gain_R, lf_gain_G, lf_gain_B) для color_homomorphic_filter

    Исключения:
        ValueError: кадр не цветной, маска не совпадает по форме или пуста,
                    либо канал вырожден (L_k = 0)
    """
    rgb, roi = _frame_and_roi(image, mask)
    level = np.log2(np.maximum(rgb, MIN_VALUE))
    return _roi_gains(level, roi, "white_balance")


def white_balance(image: np.ndarray, mask=None, uniform: float = 1.0,
                  hf_gain: float = 1.0, **params) -> np.ndarray:
    """
    Выполнить баланс белого: подобрать усиления и прогнать фильтр.

    Параметры:
        image: цветной кадр (n, m, 3) или (n, m, 4)
        mask: ROI нейтрального материала (см. white_balance_gains)
        uniform: 0 < uniform <= 1 — сжать пространственную неравномерность
                 НЧ-карты (освещённости) в uniform раз вокруг её среднего.
                 uniform=1 — не сжимать. WB-коррекция при этом сохраняется:
                 сжимается только вариация света, а не цвет.
        hf_gain: усиление деталей (1.0 — не трогать)
        **params: как у color_homomorphic_filter (lf_filter, hf_filter,
                  d0, order, pad, window, use_float64, ripple, transform)

    Возвращает:
        numpy.ndarray: int64 формы входа; диапазон не ограничен 0..255,
        поэтому перед записью нужен photo_filter.to_uint8

    Исключения:
        ValueError: при неверном кадре, маске или uniform вне (0, 1]
    """
    if not 0.0 < uniform <= 1.0:
        raise ValueError(
            f"uniform={uniform}: ожидается 0 < uniform <= 1 "
            f"(1 — не сжимать неравномерность света)"
        )
    _validate_transform(params.get("transform", "fft"))
    gains = white_balance_gains(image, mask)
    if uniform == 1.0:
        # Как в ветке uniform<1: по умолчанию зеркальное
        # дополнение, а не pad=None из color_homomorphic_filter
        params.setdefault("pad", "reflect")
        f = color_homomorphic_filter(lf_gain=gains, hf_gain=hf_gain,
                                     **params)
        return f.apply(image)

    # uniform < 1: сжать вариацию НЧ вокруг среднего, сохранив цвет
    allowed = {
        "lf_filter", "hf_filter", "d0", "order", "pad", "window",
        "use_float64", "ripple", "transform",
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise TypeError(
            "white_balance(uniform<1): неподдерживаемые параметры: "
            + ", ".join(unknown)
        )
    values = np.asarray(image, dtype=np.float64)
    rgb, roi = _frame_and_roi(values, mask)
    level = np.log2(np.maximum(rgb, MIN_VALUE))
    means = level.mean(axis=(0, 1)) if roi is None else level[roi].mean(axis=0)
    restore = 2.0 ** ((1.0 - uniform) * float(means.mean()))

    lf_filter = params.get("lf_filter", filtration.DEFAULT_LF_FILTER)
    hf_filter = params.get("hf_filter", filtration.DEFAULT_HF_FILTER)
    d0 = params.get("d0", filtration.D0_DEFAULT)
    order = params.get("order", filtration.ORDER_DEFAULT)
    pad = params.get("pad", "reflect")
    window = params.get("window")
    use_float64 = params.get("use_float64", False)
    ripple = params.get("ripple", filtration.RIPPLE_DEFAULT)
    transform = params.get("transform", "fft")

    jobs = [(rgb[..., k], lf_filter, hf_filter, uniform * gains[k],
             hf_gain, d0, order, pad, window, use_float64, ripple,
             transform)
            for k in range(CHANNELS)]
    out = _map_channels(_apply_channel, jobs, rgb.shape[:2], use_float64)
    out = np.floor(np.stack(out, axis=2) * restore + 0.5).astype(np.int64)
    if values.shape[2] == CHANNELS + 1:
        alpha = np.floor(values[..., CHANNELS] + 0.5).astype(np.int64)
        out = np.concatenate([out, alpha[..., np.newaxis]], axis=2)
    return out


def gray_world_gains(image: np.ndarray, mask=None) -> tuple:
    """
    Усиления gray-world (AWB для тестов)

    Средние каналов приводятся к общему уровню:
        k_k = mean(means) / means_k,   means_k = mean(I_k | mask)
    """
    rgb, roi = _frame_and_roi(image, mask)
    return _roi_gains(rgb, roi, "gray_world")


def gray_world(image: np.ndarray, mask=None) -> np.ndarray:
    """
    Применить баланс белого по gray-world (для тестов).
    """
    values = np.asarray(image, dtype=np.float64)
    rgb, roi = _frame_and_roi(values, mask)
    gains = np.array(_roi_gains(rgb, roi, "gray_world"))
    out = values.copy()
    out[..., :CHANNELS] *= gains
    return out


def balance(values: np.ndarray) -> str:
    # Средние по каналам R, G, B и холодность изображения (B - R)
    means = [float(values[:, :, k].mean()) for k in range(3)]
    return (f"R={means[0]:6.2f} G={means[1]:6.2f} B={means[2]:6.2f}  "
            f"B-R={means[2] - means[0]:+6.2f}")


def _split_channel(job):
    # Карты E/R одного канала (задача для пула процессов)
    (channel, lf_filter, hf_filter, d0, order, pad, window,
     use_float64, ripple, transform) = job
    single = homomorphic_filter(lf_filter, hf_filter, d0=d0, order=order,
                                ripple=ripple, use_float64=use_float64,
                                transform=transform)
    return single.split(channel, pad=pad, window=window)


def _apply_channel(job):
    # Отфильтрованный канал (задача для пула процессов)
    (channel, lf_filter, hf_filter, lf_gain, hf_gain, d0, order, pad,
     window, use_float64, ripple, transform) = job
    single = homomorphic_filter(lf_filter, hf_filter, lf_gain, hf_gain,
                                d0, order, ripple=ripple,
                                use_float64=use_float64,
                                transform=transform)
    return single.apply(channel, pad=pad, window=window, as_float=True)


# Пороги включения пула процессов для 3 каналов (white_balance, make_E):
_PARALLEL_MIN_PIXELS_F64 = 1_500_000 # 1600x1200
_PARALLEL_MIN_PIXELS_MPFR = 16_384 # 128x128


def _map_channels(function, jobs, shape, use_float64: bool = False) -> list:
    # Выполнить задачи по каналам: на больших кадрах пулом процессов,
    # иначе последовательно; при недоступности пула — откат на последовательный
    threshold = (_PARALLEL_MIN_PIXELS_F64 if use_float64
                 else _PARALLEL_MIN_PIXELS_MPFR)
    if shape[0] * shape[1] >= threshold:
        try:
            return list(_pool().map(function, jobs))
        except (BrokenProcessPool, OSError):
            _drop_pool()
    return [function(job) for job in jobs]


def _split_illumination(values: np.ndarray, lf_filter: str, hf_filter: str,
                        d0: float, order: int, pad: str, window: str,
                        use_float64: bool = False,
                        ripple: float = filtration.RIPPLE_DEFAULT,
                        transform: str = "fft"):
    # Карты E (освещённости) и R (коэффициента отражения) по каналам
    jobs = [(values[..., k], lf_filter, hf_filter, d0, order, pad, window,
             use_float64, ripple, transform) for k in range(CHANNELS)]
    results = _map_channels(_split_channel, jobs, values.shape[:2],
                            use_float64)
    e_maps = np.stack([item[0] for item in results], axis=2)
    r_maps = np.stack([item[1] for item in results], axis=2)
    return e_maps, r_maps


def make_E(
    image: np.ndarray,
    mode: str = "neutral",
    x: int = 0,
    y: int = 0,
    white_level: float = 245.0,
    mask: np.ndarray = None,
    mask_percentile: float = 60.0,
    lf_filter: str = "lp_gaussian",
    hf_filter: str = "hp_gaussian",
    d0: float = filtration.D0_DEFAULT,
    order: int = filtration.ORDER_DEFAULT,
    pad: str = "reflect",
    window: str = None,
    use_float64: bool = False,
    ripple: float = filtration.RIPPLE_DEFAULT,
    transform: str = "fft",
) -> np.ndarray:
    """
    Заменить освещённость в кадре E на другую.

    Режимы (mode):
        "pixel"   — освещение по освещённости точки (x, y);
        "neutral" — нейтральный белый свет: цвет освещения выравнивается
                    по белому эталону (WB-усиления НЧ-карты), эталон
                    получает white_level по всем каналам, цвет
                    поверхностей (R) сохраняется.

    Параметры:
        image: цветной кадр (n, m, 3) или (n, m, 4), значения >= 0
               (нули поднимает и обнуляет на выходе фильтр);
               альфа-канал не фильтруется
        mode: "pixel" | "neutral"
        x, y: координаты точки для режима "pixel"
        white_level: целевой уровень белого в режиме "neutral" (0..255]
        mask: bool (n, m) — ROI белого эталона; None — маска по перцентилю
              яркости mask_percentile (светлые поверхности кадра)
        mask_percentile: перцентиль яркости для маски по умолчанию
        lf_filter, hf_filter: пара ФНЧ/ФВЧ одной семьи (по умолчанию
              гауссовские: самый гладкий спад АЧХ)
        d0, order, pad, window: как у homomorphic_filter
        use_float64: True — быстрый float64-тракт (БПФ numpy) для
              разделения E/R; False (по умолчанию) — MPFR
        ripple: неравномерность Чебышёва в полосе, дБ
              (используется фильтрами chebyshev1)
        transform: "fft" (по умолчанию) — БПФ; "dct" — ДКП-II

    Возвращает:
        numpy.ndarray: int64 формы входа; диапазон не ограничен 0..255,
        поэтому перед записью нужен photo_filter.to_uint8

    Исключения:
        ValueError: кадр не цветной, неизвестный mode, точка вне кадра,
                    white_level вне (0, 255], маска не той формы или пуста
    """
    _validate_transform(transform)
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] not in (CHANNELS, CHANNELS + 1):
        raise ValueError(
            f"Ожидается цветной кадр формы (n, m, {CHANNELS}) или "
            f"(n, m, {CHANNELS + 1}), получена форма {values.shape}"
        )
    if mode not in ("pixel", "neutral"):
        raise ValueError(
            f"Неизвестный режим make_E: '{mode}'. Доступные: "
            "'pixel', 'neutral'."
        )
    if not 0.0 < white_level <= 255.0:
        raise ValueError(
            f"white_level={white_level}: ожидается 0 < white_level <= 255"
        )
    rgb = values[..., :CHANNELS]
    n, m = rgb.shape[:2]
    roi = None
    if mode == "pixel":
        if not (0 <= x < m and 0 <= y < n):
            raise ValueError(
                f"точка ({x},{y}) вне кадра {m}x{n}")
    else:
        # Нейтральный свет: маска белого эталона проверяется до фильтра
        if mask is None:
            gray = rgb.mean(axis=2)
            mask = gray >= np.percentile(gray, mask_percentile)
        roi = np.asarray(mask, dtype=bool)
        if roi.shape != (n, m):
            raise ValueError(
                f"mask: ожидается форма {(n, m)}, получена {roi.shape}")
        if not roi.any():
            raise ValueError("mask: маска пуста — калибровать не по чему")

    e_maps, r_maps = _split_illumination(rgb, lf_filter, hf_filter, d0,
                                         order, pad, window, use_float64,
                                         ripple, transform)

    if mode == "pixel":
        e_target = np.array([float(e_maps[y, x, k])
                             for k in range(CHANNELS)])
        out = e_target * r_maps
    else:
        # Нейтральный свет: цвет освещения выравнивается по белому
        # эталону (WB-усиления НЧ-карты, как lf_gain), ВЧ-карта R
        # (цвет поверхностей) сохраняется; уровень эталона -> white_level
        gains = np.array(white_balance_gains(rgb, roi))
        with np.errstate(over="ignore", invalid="ignore"):
            e_wb = e_maps ** gains
        prod = e_wb * r_maps
        level = float(prod[roi].mean())
        if not np.isfinite(level) or level <= 0.0:
            raise ValueError(
                f"эталон вырожден: средний уровень {level}")
        out = prod * (white_level / level)

    out = np.floor(out + 0.5).astype(np.int64)
    if values.shape[2] == CHANNELS + 1:
        alpha = np.floor(values[..., CHANNELS] + 0.5).astype(np.int64)
        out = np.concatenate([out, alpha[..., np.newaxis]], axis=2)
    return out
