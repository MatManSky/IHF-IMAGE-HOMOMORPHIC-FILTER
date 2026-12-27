"""
Гомоморфный фильтр для цветных изображений.

Кадр (n, m, 3) — RGB: три канала фильтруются независимо; (n, m, 4) —
RGBA: четвёртый канал (альфа) проходит без изменений.
Каналы считаются последовательно или параллельно через пул:
parallel=True — только параллельно, parallel=None —
автоматически от порога _PARALLEL_MIN_PIXELS, parallel=False — всегда
последовательно.

Режимы (mode):
    "rgb" (по умолчанию) — поканальная фильтрация, усиления задаются
        по каналам;
    "ycbcr" — кадр переводится в YCbCr (ITU-R BT.601)
        в MPFR (или в float64 при use_float64=True), фильтруется только
        яркость Y, кадр переводится обратно; усиления должны быть
        скалярами;
    "rct" — кадр переводится в обратимое цветовое пространство RCT
        (JPEG XS, ISO/IEC 21122) в MPFR (или в float64 при
        use_float64=True), фильтруется только Y'', Cr''/Cb'' не
        изменяются; усиления должны быть скалярами.
        Y'' = (R+2G+B)/4, Cr'' = R-G, Cb'' = B-G; конверсия обратима
        точно (0 LSB), но веса яркости отличаются от BT.601.

В режимах "ycbcr" и "rct" можно включить билатеральный фильтр на канале
яркости (denoise + filter_place): "before" — до гомоморфного фильтра,
"after" — после, "before_and_after" — с обеих сторон.

Ссылки:
 1. Красильников Н.Н. Цифровая обработка 2D- и 3D-изображений: учеб.
    пособие. СПб.: БХВ-Петербург, 2011. 608 с.
 2. ITU-R BT.601-7. Encoding-Parameter Digital Values of Constant
    Luminance in the Component Digital Television Interface. 2011.
 3. ISO/IEC 21122-1:2022 (опционально).
"""

import multiprocessing
import threading

import numpy as np
import gmpy2
from gmpy2 import mpfr
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from . import filtration
from .filter import homomorphic_filter, _validate_transform

# Число цветовых каналов (RGB); альфа идёт четвёртым каналом
CHANNELS = 3

# Порог автопараллельности: пикселов на канал (128x128 = 2^14)
_PARALLEL_MIN_PIXELS = 16384

# Допустимые режимы обработки цвета
_COLOR_MODES = ("rgb", "ycbcr", "rct")

_POOL = None
_POOL_LOCK = threading.Lock()

# Коэффициенты BT.601
_K_R = mpfr("0.299")
_K_G = mpfr("0.587")
_K_B = mpfr("0.114")
_HALF = mpfr("0.5")
_TWO = mpfr(2)
_OFF = mpfr(128)

# Коэффициенты RCT (JPEG XS): деление на 4 в двоичной арифметике
_FOUR = mpfr(4)


# Преобразование между RGB и YCbCr (ITU-R BT.601)
def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    Преобразовать RGB в YCbCr по ITU-R BT.601 (full range).
    (float64 используется для тестов, есть ещё mpfr)
    Вход: float64 (n, m, 3), значения R, G, B ≥ 0.
    Возвращает: float64 (n, m, 3) — Y, Cb, Cr.
    Y ∈ [0, 255], Cb/Cr ∈ [0, 256], 128 = нейтральный цвет.
    """
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.5 * (b - y) + 128
    cr = 0.5 * (r - y) + 128
    return np.stack([y, cb, cr], axis=2)


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """
    Обратное преобразование YCbCr → RGB по ITU-R BT.601.

    Вход: float64 (n, m, 3) — Y, Cb, Cr.
    Возвращает: float64 (n, m, 3) — R, G, B.
    """
    y, cb, cr = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]
    r = y + 2 * (cr - 128)
    b = y + 2 * (cb - 128)
    g = y - (0.299 * (r - y) + 0.114 * (b - y)) / 0.587
    return np.stack([r, g, b], axis=2)


def _rgb_to_ycbcr(rgb: np.ndarray, use_float64: bool = False):
    # (n, m, 3) float64 -> (n, m) кортежей mpfr (Y, Cb, Cr) или
    # float64-массив (n, m, 3) при use_float64=True.
    if use_float64:
        return rgb_to_ycbcr(np.asarray(rgb, dtype=np.float64))
    out = []
    for row in np.asarray(rgb, dtype=np.float64):
        line = []
        for r, g, b in row:
            mr, mg, mb = mpfr(r), mpfr(g), mpfr(b)
            y = _K_R * mr + _K_G * mg + _K_B * mb
            line.append((y, _HALF * (mb - y) + _OFF,
                         _HALF * (mr - y) + _OFF))
        out.append(line)
    return out


def _y_of_ycbcr(ycbcr, use_float64: bool = False):
    # Матрица яркости из (Y, Cb, Cr) или (Y'', Cr'', Cb'')
    if use_float64:
        return ycbcr[:, :, 0]
    return [[px[0] for px in line] for line in ycbcr]


def _merge_y(ycbcr, y_new, use_float64: bool = False):
    # Заменить Y на отфильтрованный, сохранив Cb/Cr (или Cr''/Cb'')
    if use_float64:
        return np.stack([np.asarray(y_new, dtype=np.float64),
                         ycbcr[:, :, 1], ycbcr[:, :, 2]], axis=2)
    return [[(yv, px[1], px[2]) for px, yv in zip(line, ynew)]
            for line, ynew in zip(ycbcr, y_new)]


def _ycbcr_to_rgb(ycbcr, use_float64: bool = False) -> np.ndarray:
    # (n, m) кортежей mpfr (Y, Cb, Cr) -> int64 (n, m, 3);
    # use_float64=True — numpy float64-тракт.
    if use_float64:
        rgb = ycbcr_to_rgb(ycbcr)
        return np.floor(rgb + 0.5).astype(np.int64)
    floor = gmpy2.floor
    half = _HALF
    out = []
    for line in ycbcr:
        row = []
        for y, cb, cr in line:
            r = y + _TWO * (cr - _OFF)
            b = y + _TWO * (cb - _OFF)
            g = y - (_K_R * (r - y) + _K_B * (b - y)) / _K_G
            row.append((int(floor(r + half)), int(floor(g + half)),
                        int(floor(b + half))))
        out.append(row)
    return np.array(out, dtype=np.int64)


def _rct_forward(rgb: np.ndarray, use_float64: bool = False):
    # (n, m, 3) float64 -> (n, m) кортежей mpfr (Y'', Cr'', Cb'') или
    # float64-массив (n, m, 3) при use_float64=True.
    # Коэффициенты — степени двойки, поэтому точно и обратимо
    if use_float64:
        rgb = np.asarray(rgb, dtype=np.float64)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        y = (r + 2.0 * g + b) / 4.0
        return np.stack([y, r - g, b - g], axis=2)
    out = []
    for row in np.asarray(rgb, dtype=np.float64):
        line = []
        for r, g, b in row:
            mr, mg, mb = mpfr(r), mpfr(g), mpfr(b)
            y = (mr + _TWO * mg + mb) / _FOUR
            line.append((y, mr - mg, mb - mg))
        out.append(line)
    return out


def _rct_inverse(rct, use_float64: bool = False) -> np.ndarray:
    # (n, m) кортежей mpfr (Y'', Cr'', Cb'') -> int64 (n, m, 3);
    # use_float64=True — numpy float64-тракт.
    if use_float64:
        y, cr, cb = rct[:, :, 0], rct[:, :, 1], rct[:, :, 2]
        g = y - (cr + cb) / 4.0
        out = np.stack([cr + g, g, cb + g], axis=2)
        return np.floor(out + 0.5).astype(np.int64)
    floor = gmpy2.floor
    half = _HALF
    out = []
    for line in rct:
        row = []
        for y, cr, cb in line:
            g = y - (cr + cb) / _FOUR
            row.append((int(floor(cr + g + half)), int(floor(g + half)),
                        int(floor(cb + g + half))))
        out.append(row)
    return np.array(out, dtype=np.int64)


def _filter_channel(job) -> np.ndarray:
    # Рабочая функция пула: фильтрация одного канала в дочернем процессе.
    (channel, lf_filter, hf_filter, lf_gain, hf_gain, d0, order,
     pad, window, use_mpfr, use_float64, ripple, transform) = job
    single = homomorphic_filter(lf_filter, hf_filter, lf_gain, hf_gain,
                                d0, order, ripple=ripple,
                                use_float64=use_float64,
                                transform=transform)
    if use_mpfr:
        # mpfr-путь: float64 → mpfr-матрица → log2 → БПФ → exp2(mpfr)
        mpfr_matrix = [[mpfr(v) for v in row]
                       for row in channel.tolist()]
        return single.apply(mpfr_matrix, pad=pad, window=window)
    return single.apply(channel, pad=pad, window=window)


def _pool() -> ProcessPoolExecutor:
    # Общий пул: три процесса, по одному на канал.
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            context = multiprocessing.get_context("spawn")
            _POOL = ProcessPoolExecutor(CHANNELS, mp_context=context)
        return _POOL


def _drop_pool() -> None:
    # Пул сломался: сбросить, следующий вызов создаст новый
    global _POOL
    with _POOL_LOCK:
        _POOL = None


def _channels(name: str, value) -> tuple:
    # Усиления по каналам: скаляр задаётся всем (R, G, B).
    try:
        values = tuple(float(v) for v in value)
    except TypeError:
        return (float(value),) * CHANNELS
    if len(values) != CHANNELS:
        raise ValueError(
            f"{name}: ожидается скаляр или {CHANNELS} значения (R, G, B), "
            f"получено {len(values)}"
        )
    return values


class color_homomorphic_filter:
    """
    Пример использования:
        # RGB-режим (поканальный, по умолчанию):
        f = color_homomorphic_filter(lf_gain=(0.99, 1.0, 1.01), hf_gain=1.0)
        result = f.apply(color_image)  # (n, m, 3); RGBA вернёт (n, m, 4)

        # YCbCr-режим (фильтруется только яркость Y):
        f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0,
                                     mode="ycbcr")
        result = f.apply(color_image)  # (n, m, 3); RGBA вернёт (n, m, 4)

        # RCT-режим (JPEG XS, фильтруется только Y'', обратимо точно):
        f = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0,
                                     mode="rct")
        result = f.apply(color_image)  # (n, m, 3); RGBA вернёт (n, m, 4)
    """

    def __init__(
        self,
        lf_filter: str = filtration.DEFAULT_LF_FILTER,
        hf_filter: str = filtration.DEFAULT_HF_FILTER,
        lf_gain: float = 1.0,
        hf_gain: float = 1.0,
        d0: float = filtration.D0_DEFAULT,
        order: int = filtration.ORDER_DEFAULT,
        pad: str = None,
        window: str = None,
        mode: str = "rgb",
        denoise: bool = False,
        filter_place: str = "after",
        denoise_radius: int = 2,
        denoise_sigma_space: float = 1.0,
        denoise_sigma_range: float = 15.0,
        use_float64: bool = False,
        ripple: float = filtration.RIPPLE_DEFAULT,
        denoise_method: str = "bilateral",
        denoise_max_radius: int = 3,
        transform: str = "fft",
    ):
        """
        Параметры шумоподавления (только для режимов "ycbcr" и "rct"):
            denoise: master-переключатель шумоподавления на яркости
            filter_place: "off" | "before" | "after" | "before_and_after"
            denoise_method: "bilateral" | "adaptive_median" |
                "bilateral+adaptive_median"
            denoise_radius / denoise_sigma_space / denoise_sigma_range:
                параметры bilateral в шкале яркости 0..255
            denoise_max_radius: макс. полуразмер окна адап. мед. фильтра
            use_float64: True — быстрый float64-тракт фильтра (БПФ numpy)
                во всех режимах (в "ycbcr"/"rct" преобразование цвета
                тоже в float64); False — MPFR-тракт
            ripple: неравномерность Чебышёва в полосе, дБ
                (используется фильтрами chebyshev1)
            transform: "fft" (по умолчанию) — БПФ; "dct" — ортонормированное
                ДКП-II (во всех режимах, включая яркость ycbcr/rct)

        Исключения:
            ValueError: если mode неизвестен, усиления не скаляры в
                Y-режиме, filter_place, denoise_method или transform
                неизвестны или denoise=True в "rgb"-режиме
        """
        # photo.py импортирует этот модуль, поэтому импорт внутри метода:
        # так нет циклической зависимости, а константы остаются одни
        from .photo import DENOISE_PLACES, normalize_denoise_methods

        _validate_transform(transform)
        if mode not in _COLOR_MODES:
            raise ValueError(
                f"Неизвестный режим цвета: '{mode}'. "
                f"Доступные: {sorted(_COLOR_MODES)}."
            )
        if filter_place not in DENOISE_PLACES:
            raise ValueError(
                f"Неизвестная позиция шумоподавления: '{filter_place}'. "
                f"Доступные: {DENOISE_PLACES}."
            )
        methods = normalize_denoise_methods(denoise_method)
        if denoise and mode == "rgb":
            raise ValueError(
                "denoise доступен только в режимах 'ycbcr' и 'rct', где "
                "фильтруется одна яркость; в 'rgb'-режиме поканальная "
                "фильтрация разрушает цветовые границы."
            )
        self._lf_filter = lf_filter
        self._hf_filter = hf_filter
        self._lf_gain = _channels("lf_gain", lf_gain)
        self._hf_gain = _channels("hf_gain", hf_gain)
        self._d0 = d0
        self._order = order
        self._pad = pad
        self._window = window
        self._mode = mode
        self._use_float64 = bool(use_float64)
        self._ripple = ripple
        self._transform = transform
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
        # В режимах ycbcr и rct усиления применяются к яркости
        if mode in ("ycbcr", "rct"):
            for name, gains in (("lf_gain", self._lf_gain),
                                ("hf_gain", self._hf_gain)):
                if len(set(gains)) != 1:
                    raise ValueError(
                        f"В {mode}-режиме {name} должен быть скаляром "
                        f"(применяется к каналу яркости), "
                        f"получено {gains}."
                    )
        # Итоговое усиление
        self._filters = {}
        for lf, hf in zip(self._lf_gain, self._hf_gain):
            if (lf, hf) not in self._filters:
                self._filters[(lf, hf)] = homomorphic_filter(
                    lf_filter, hf_filter, lf, hf, d0, order,
                    ripple=ripple, use_float64=use_float64,
                    transform=transform)

    def apply(self, image: np.ndarray,
              parallel: bool = None,
              use_mpfr: bool = False) -> np.ndarray:
        """
        Применить гомоморфный фильтр к цветному изображению.

        Параметры:
            image: входная матрица (numpy.ndarray, shape (n, m, 3) или
                   (n, m, 4); для RGBA фильтруются только цветовые
                   каналы, альфа возвращается без изменений; значения
                   цветовых каналов > 0; dtype — float64 или int64)
            parallel: None — автоматически, True — параллельно,
                      False — последовательно (для ycbcr-режима не
                      используется, всегда один канал)
                   use_mpfr: True — mpfr-тракт для RGB (log2/exp2 над mpfr,
                   round_away на выходе); False — float64-путь
                   (exp2 через _antilogarithm). По умолчанию False.
                   Несовместим с use_float64=True у фильтра.
                   При use_float64=True фильтр считает канал в float64
                   (np.fft.fft2/ifft2, np.log2/exp2) — быстро для любых
                   размеров, включая pad=None.

        Возвращает:
            numpy.ndarray: результат (int64, формы входа); альфа
            приводится к int64 округлением к ближайшему целому

        Исключения:
            ValueError: если форма входной матрицы не (n, m, 3) и не
                        (n, m, 4)
        """
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] not in (CHANNELS,
                                                      CHANNELS + 1):
            raise ValueError(
                f"Ожидается цветное изображение формы (n, m, {CHANNELS}) "
                f"или (n, m, {CHANNELS + 1}), получена форма {image.shape}"
            )
        if use_mpfr and self._use_float64:
            raise ValueError(
                "use_mpfr=True несовместим с use_float64=True у фильтра: "
                "выберите один тракт точности"
            )
        rgb = image[:, :, :CHANNELS]
        if self._mode == "ycbcr":
            result = self._apply_ycbcr(rgb)
        elif self._mode == "rct":
            result = self._apply_rct(rgb)
        else:
            result = self._apply_rgb(rgb, parallel, use_mpfr)
        if image.shape[2] == CHANNELS + 1:
            alpha = image[:, :, CHANNELS].astype(np.float64)
            alpha = np.floor(alpha + 0.5).astype(result.dtype)
            result = np.concatenate(
                [result, alpha[:, :, np.newaxis]], axis=2)
        return result

    def _apply_ycbcr(self, rgb: np.ndarray) -> np.ndarray:
        # Фильтруется только Y, Cb/Cr не изменяются.
        use_float64 = self._use_float64
        ycc = _rgb_to_ycbcr(rgb, use_float64)
        lf, hf = self._lf_gain[0], self._hf_gain[0]
        single = self._filters[(lf, hf)]
        y_mat = _y_of_ycbcr(ycc, use_float64)
        if self._stage_active("before"):
            y_mat = self._denoise_y(y_mat)
        y_new = single.apply(y_mat, pad=self._pad,
                             window=self._window, as_float=True)
        if self._stage_active("after"):
            y_new = self._denoise_y(y_new)
        return _ycbcr_to_rgb(_merge_y(ycc, y_new, use_float64), use_float64)

    def _apply_rct(self, rgb: np.ndarray) -> np.ndarray:
        # Фильтруется только Y'' (RCT), Cr''/Cb'' не изменяются.
        use_float64 = self._use_float64
        rct = _rct_forward(rgb, use_float64)
        lf, hf = self._lf_gain[0], self._hf_gain[0]
        single = self._filters[(lf, hf)]
        y_mat = _y_of_ycbcr(rct, use_float64)
        if self._stage_active("before"):
            y_mat = self._denoise_y(y_mat)
        y_new = single.apply(y_mat, pad=self._pad,
                             window=self._window, as_float=True)
        if self._stage_active("after"):
            y_new = self._denoise_y(y_new)
        return _rct_inverse(_merge_y(rct, y_new, use_float64), use_float64)

    def _stage_active(self, stage: str) -> bool:
        # Активен ли denoise на данном этапе ("before"/"after")
        if not self._denoise or self._filter_place == "off":
            return False
        if stage == "before":
            return self._filter_place in ("before", "before_and_after")
        return self._filter_place in ("after", "before_and_after")

    def _denoise_y(self, y_matrix):
        """
        Шумоподавление матрицы яркости (float64-массив или mpfr-список).

        Для float64-массива (use_float64=True) возвращает float64-массив;
        для mpfr-списка переводит в float64, применяет photo.denoise
        выбранным методом и возвращает mpfr-список той же формы.
        """
        from .photo import denoise

        if isinstance(y_matrix, np.ndarray):
            return denoise(np.asarray(y_matrix, dtype=np.float64),
                           enabled=True, method=self._denoise_methods,
                           **self._denoise_params)
        float_arr = np.array(
            [[float(v) for v in line] for line in y_matrix],
            dtype=np.float64,
        )
        denoised = denoise(float_arr, enabled=True,
                           method=self._denoise_methods,
                           **self._denoise_params)
        return [[mpfr(v) for v in line] for line in denoised]

    def _apply_rgb(self, rgb: np.ndarray,
                   parallel: bool = None,
                   use_mpfr: bool = False) -> np.ndarray:
        # Три цветовых канала: последовательно или пулом процессов
        # use_mpfr=True — mpfr-тракт целиком (log2/exp2 над mpfr,
        # round_away на выходе); use_mpfr=False — float64-путь (exp2
        # через _antilogarithm, float64-арифметика на выходе).
        if parallel is None:
            parallel = rgb.shape[0] * rgb.shape[1] >= _PARALLEL_MIN_PIXELS
        if not parallel:
            if use_mpfr:
                # Последовательный mpfr-путь: каждый канал в mpfr-матрице
                channels = [self._filters[
                    (self._lf_gain[k], self._hf_gain[k])].apply(
                    [[mpfr(v) for v in row]
                     for row in rgb[:, :, k].tolist()],
                    pad=self._pad, window=self._window)
                    for k in range(CHANNELS)]
            else:
                channels = [
                    self._filters[(self._lf_gain[k], self._hf_gain[k])].apply(
                        rgb[:, :, k], pad=self._pad, window=self._window)
                    for k in range(CHANNELS)]
            return self._apply_channels(channels)
        if use_mpfr:
            jobs = [
                (rgb[:, :, k], self._lf_filter, self._hf_filter,
                 self._lf_gain[k], self._hf_gain[k], self._d0, self._order,
                 self._pad, self._window, True, False, self._ripple,
                 self._transform)
                for k in range(CHANNELS)
            ]
        else:
            jobs = [
                (rgb[:, :, k], self._lf_filter, self._hf_filter,
                 self._lf_gain[k], self._hf_gain[k], self._d0, self._order,
                 self._pad, self._window, False, self._use_float64,
                 self._ripple, self._transform)
                for k in range(CHANNELS)
            ]
        try:
            executor = _pool()
            channels = list(executor.map(_filter_channel, jobs))
        except (BrokenProcessPool, OSError):
            # Пул недоступен, считаем последовательно
            _drop_pool()
            return self._apply_rgb(rgb, parallel=False, use_mpfr=use_mpfr)
        return self._apply_channels(channels)

    def _apply_channels(self, channels) -> np.ndarray:
        # Собрать посчитанные каналы в цветной кадр (int64)
        return np.stack(list(channels), axis=2)
