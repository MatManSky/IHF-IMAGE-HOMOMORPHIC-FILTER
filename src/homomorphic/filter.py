"""
Модуль для гомоморфной фильтрации изображений.

По умолчанию обработка ведётся в арифметике произвольной точности (MPFR),
64-битный numpy используется только для входной/выходной матрицы:

    1. Логарифмирование log2 (mpfr)
    2. Двумерное БПФ
    3. Разделение спектра на НЧ и ВЧ, обработка, соединение
    4. Обратное двумерное БПФ
     5. Антилогарифмирование exp2 (mpfr)
     6. Округление к ближайшему целому с допуском погрешности обработки
     7. Компенсация: пикселы, поднятые до MIN_VALUE перед log2,
         обнуляются на выходе

При use_float64=True тракт считается в float64 (numpy), pad=None
работает быстро для любых размеров; в MPFR-тракте pad=None на
не-степени двойки — прямое ДПФ O(n²) с предупреждением.

Ссылки:
 1. Гонсалес Р. Цифровая обработка изображений / Р. Гонсалес, Р. Вудс. М.:
    Техносфера, 2012. 1104 с.;
 2. Cooley J.W. An Algorithm for the Machine Calculation of Complex Fourier
    Series / J.W. Cooley, J.W. Tukey // Mathematics of Computation. 1965,
    Vol. 19, No. 90. P. 297–301;
 3. Oppenheim A.V. Nonlinear Filtering of Multiplied and Convolved Signals /
    A.V. Oppenheim, R.W. Schafer, T.G. Stockham // Proceedings of the IEEE.
    1968, Vol. 56, No. 8. P. 1264–1291;
 4. IEEE Std 754-2019. IEEE Standard for Floating-Point Arithmetic.
    New York: IEEE, 2019. 84 p.
"""

import warnings

import numpy as np
import gmpy2
from gmpy2 import mpfr, mpc # mpc — это mpfr для комплексных чисел

from . import filtration

# Точность: 256 бит ~ 80 десятичных знаков
_PRECISION_BITS = 256

# Нижняя граница яркости: неположительные пикселы (v <= 0) перед log2
# поднимаются до MIN_VALUE и обнуляются на выходе.
MIN_VALUE = 1.0


def _setup_precision() -> None:
    """Установить точность MPFR-контекста."""
    gmpy2.get_context().precision = _PRECISION_BITS


# Точность устанавливается сразу при импорте модуля: все константы
# и поворачивающие множители вычисляются при полной точности
_setup_precision()

# Допуск округления: 2^-100 ~ 8e-31, что выше, чем шаг данных ~ 1e-16
_EPS = mpfr(2) ** mpfr(-100)

# Граница для быстрого exp2 в float64
_ROUND_MARGIN = 1e-9

# Для оптимизации скорости вычислений
_TWO_PI = 2 * gmpy2.const_pi()
_TWIDDLE_CACHE: dict = {}   # (length, sign) -> множители уровня
_ROOT_CACHE: dict = {}      # (n, sign)      -> корни из единицы
_BITREV_CACHE: dict = {}    # n              -> пары индексов


def _twiddle_table(length: int, sign: int) -> list:
    # Множители exp(sign*2*pi*i/length) для i = 0..length/2-1
    key = (length, sign)
    table = _TWIDDLE_CACHE.get(key)
    if table is None:
        ang = sign * _TWO_PI / length
        table = [mpc(gmpy2.cos(ang * k), gmpy2.sin(ang * k))
                 for k in range(length // 2)]
        _TWIDDLE_CACHE[key] = table
    return table


def _roots_of_unity(n: int, sign: int) -> list:
    # Корни n-й степени exp(sign*2*pi*i*t/n), t = 0..n-1
    key = (n, sign)
    table = _ROOT_CACHE.get(key)
    if table is None:
        ang = sign * _TWO_PI / n
        table = [mpc(gmpy2.cos(ang * t), gmpy2.sin(ang * t))
                 for t in range(n)]
        _ROOT_CACHE[key] = table
    return table


def _bitrev_swaps(n: int) -> list:
    # Пары индексов бит-реверс перестановки (оптимизация)
    swaps = _BITREV_CACHE.get(n)
    if swaps is None:
        swaps = []
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j |= bit
            if i < j:
                swaps.append((i, j))
        _BITREV_CACHE[n] = swaps
    return swaps


def _dft_1d(x: list, inverse: bool = False) -> list:
    """
    Одномерное дискретное преобразование Фурье:
    X[k] = sum_j x[j] * exp(±2*pi*i*j*k/n)
    """
    n = len(x)
    sign = 1 if inverse else -1
    w = _roots_of_unity(n, sign)
    out = []
    for k in range(n):
        s = mpc(0)
        t = 0
        for j in range(n):
            s += x[j] * w[t]
            t += k
            if t >= n:      # k < n и t < n, значит t + k < 2n — одно вычитание
                t -= n
        out.append(s)
    return out


def _fft_1d(x: list, inverse: bool = False) -> list:
    """
    Одномерное БПФ по алгоритму Кули-Тьюки (radix-2, итеративный)

    Требует длину, равную степени двойки; иначе — долгий прямой расчёт ДПФ.
    """
    n = len(x)
    if n & (n - 1) != 0:
        return _dft_1d(x, inverse)

    a = list(x)

    # 1. Бит-реверс перестановка
    for i, j in _bitrev_swaps(n):
        a[i], a[j] = a[j], a[i]

    # 2. Бабочки
    sign = 1 if inverse else -1
    length = 2
    while length <= n:
        half = length // 2
        w_table = _twiddle_table(length, sign)
        for start in range(0, n, length):
            u = a[start]
            v = a[start + half]
            a[start] = u + v
            a[start + half] = u - v
            for k in range(1, half):
                u = a[start + k]
                v = a[start + k + half] * w_table[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        length <<= 1

    return a


def _fft_2d(data: list, inverse: bool = False) -> list:
    """
    Двумерное БПФ матрицы строчно-столбцовым разложением.

    Сначала БПФ каждой строки, затем каждого столбца.
    По правилам numpy: прямое — без масштаба, обратное — с множителем 1/(n*m)
    """
    n = len(data)
    m = len(data[0])

    # БПФ по строкам
    tmp = [_fft_1d(row, inverse) for row in data]

    # БПФ по столбцам (транспонирование -> БПФ -> транспонирование)
    cols = list(zip(*tmp))
    cols_dft = [_fft_1d(list(col), inverse) for col in cols]
    result = [list(row) for row in zip(*cols_dft)]

    # Умножение на масштабирующий коэф.
    if inverse:
        scale = mpfr(1) / mpfr(n * m)
        result = [[cell * scale for cell in row] for row in result]

    return result


# Допустимые базисы частотного преобразования
TRANSFORMS = ("fft", "dct")


def _validate_transform(transform: str) -> None:
    # Проверка базиса: БПФ (по умолчанию) или ДКП
    if transform not in TRANSFORMS:
        raise ValueError(
            f"Неизвестный базис преобразования: '{transform}'. "
            f"Доступные: {TRANSFORMS}."
        )


# Кэши ДКП
_COS_CACHE: dict = {}           # n -> матрица косинусов C (mpfr)
_DCT_SCALE_CACHE: dict = {}     # (n, float64) -> масштабы c[k]
_DCT_TWIDDLE_CACHE: dict = {}   # (n, sign) -> exp(sign*i*pi*k/(2n))


def _is_power_of_two(n: int) -> bool:
    # Степень двойки (в т.ч. 1): нужна для быстрого счёта через БПФ
    return n > 0 and (n & (n - 1)) == 0


def _dct_scales(n: int, use_float64: bool = False):
    # Масштабы ортонормированного DCT-II: c[0] = sqrt(1/n),
    # c[k] = sqrt(2/n) при k > 0 (mpfr-список или float64-массив)
    key = (n, use_float64)
    scales = _DCT_SCALE_CACHE.get(key)
    if scales is None:
        if use_float64:
            scales = np.full(n, np.sqrt(2.0 / n), dtype=np.float64)
            scales[0] = np.sqrt(1.0 / n)
        else:
            c0 = gmpy2.sqrt(mpfr(1) / n)
            ck = gmpy2.sqrt(mpfr(2) / n)
            scales = [c0] + [ck] * (n - 1)
        _DCT_SCALE_CACHE[key] = scales
    return scales


def _dct_matrix(n: int) -> list:
    # Матрица ортонормированного DCT-II: C[k][j] = c[k]·cos(...)
    matrix = _COS_CACHE.get(n)
    if matrix is None:
        pi = gmpy2.const_pi()
        scales = _dct_scales(n)
        matrix = []
        for k in range(n):
            c = scales[k]
            row = [c * gmpy2.cos(pi * k * (2 * j + 1) / (2 * n))
                   for j in range(n)]
            matrix.append(row)
        _COS_CACHE[n] = matrix
    return matrix


def _dct_twiddle(n: int, sign: int) -> list:
    # Множители exp(sign*i*pi*k/(2n)), k = 0..n-1
    key = (n, sign)
    table = _DCT_TWIDDLE_CACHE.get(key)
    if table is None:
        pi = gmpy2.const_pi()
        ang = sign * pi / (2 * n)
        table = [mpc(gmpy2.cos(ang * k), gmpy2.sin(ang * k))
                 for k in range(n)]
        _DCT_TWIDDLE_CACHE[key] = table
    return table


def _dct_1d_direct(x: list, inverse: bool = False) -> list:
    # прямое ДКП по матрице косинусов: X = C·x или x = Cᵀ·X
    n = len(x)
    matrix = _dct_matrix(n)
    if inverse:
        out = []
        for j in range(n):
            s = mpfr(0)
            for k in range(n):
                s += matrix[k][j] * x[k]
            out.append(s)
        return out
    out = []
    for k in range(n):
        row = matrix[k]
        s = mpfr(0)
        for j in range(n):
            s += row[j] * x[j]
        out.append(s)
    return out


def _dct_1d(x, inverse: bool = False, use_float64: bool = False,
            axis: int = -1):
    """
    Одномерное ортонормированное ДКП-II (inverse=False) / ДКП-III
    (inverse=True) вдоль оси axis.

    Схема Махоула (Makhoul, 1980): y = [x, x[::-1]], F = FFT_2n(y),
        X[k] = Re(exp(-i·pi·k/(2n))·F[k])·c[k]/2,
        A[k] = c[k]·X[k]·exp(+i·pi·k/(2n)), k < n,
        x = Re(IFFT_2n(A))[:n] (ненормированное ОБПФ даёт множитель 2n).

    float64 (x — numpy-массив): np.fft.fft/ifft длины 2n, любые n;
    MPFR (x — список mpfr): то же через _fft_1d для длины-степени
    двойки, иначе — наивная матрица косинусов (_dct_1d_direct).
    """
    if use_float64:
        data = np.asarray(x, dtype=np.float64)
        n = data.shape[axis]
        scales = _dct_scales(n, True)
        k = np.arange(n, dtype=np.float64)
        moved = np.moveaxis(data, axis, -1)
        if inverse:
            a = np.zeros(moved.shape[:-1] + (2 * n,),
                         dtype=np.complex128)
            a[..., :n] = (scales * np.exp(1j * np.pi * k / (2 * n))) * moved
            back = np.fft.ifft(a, axis=-1)[..., :n].real * (2 * n)
            return np.moveaxis(back, -1, axis)
        y = np.concatenate([moved, moved[..., ::-1]], axis=-1)
        f = np.fft.fft(y, axis=-1)[..., :n]
        tw = np.exp(-1j * np.pi * k / (2 * n))
        out = (f * tw).real * (scales / 2.0)
        return np.moveaxis(out, -1, axis)
    n = len(x)
    if not _is_power_of_two(n):
        return _dct_1d_direct(x, inverse)
    scales = _dct_scales(n)
    if inverse:
        tw = _dct_twiddle(n, 1)
        a = [c * v * t for c, v, t in zip(scales, x, tw)]
        a.extend([mpc(0)] * n)
        back = _fft_1d(a, inverse=True)
        return [v.real for v in back[:n]]
    y = list(x) + list(reversed(x))
    f = _fft_1d(y, inverse=False)
    tw = _dct_twiddle(n, -1)
    return [(fv * t).real * c / 2 for fv, t, c in zip(f, tw, scales)]


def _dct_2d(data, inverse: bool = False, use_float64: bool = False):
    """
    Двумерное ортонормированное ДКП-II (inverse=False) / ДКП-III
    (inverse=True): строки, затем столбцы.
    """
    if use_float64:
        out = _dct_1d(data, inverse, True, axis=-1)
        return _dct_1d(out, inverse, True, axis=0)
    tmp = [_dct_1d(row, inverse) for row in data]
    cols = [_dct_1d(col, inverse) for col in zip(*tmp)]
    return [list(row) for row in zip(*cols)]


def _transform_2d(data, inverse: bool = False, use_float64: bool = False,
                  transform: str = "fft"):
    # Прямое (inverse=False) или обратное 2D-преобразование:
    # БПФ (radix-2 в MPFR, np.fft в float64) или ДКП-II/III
    if transform == "dct":
        return _dct_2d(data, inverse, use_float64)
    if use_float64:
        return np.fft.ifft2(data) if inverse else np.fft.fft2(data)
    return _fft_2d(data, inverse=inverse)


_WINDOW_FLOOR = mpfr(0.05) # Нижний предел окна

# Допустимые режимы дополнения кадра до степени двойки
_PAD_MODES = ("zero", "reflect")


def _next_power_of_two(size: int) -> int:
    # Нужно для БПФ по Кули-Тьюки
    return 1 << (size - 1).bit_length()


def _mul_rows(data, weights):
    # Поэлементное умножение двух матриц (mpfr-списки или ndarray)
    if isinstance(data, np.ndarray):
        return data * weights
    return [
        [v * w for v, w in zip(row, weight_row)]
        for row, weight_row in zip(data, weights)
    ]


def _div_rows(data, weights):
    # Компенсация окна: деление, ограниченное снизу _WINDOW_FLOOR
    if isinstance(data, np.ndarray):
        return data / np.maximum(weights, float(_WINDOW_FLOOR))
    return [
        [v / (w if w > _WINDOW_FLOOR else _WINDOW_FLOOR)
         for v, w in zip(row, weight_row)]
        for row, weight_row in zip(data, weights)
    ]


def _validate_pad(mode: str) -> None:
    # Проверка режима дополнения (вызывается и когда БПФ пропускается
    if mode not in _PAD_MODES:
        raise ValueError(
            f"Неизвестный режим дополнения: '{mode}'. "
            f"Доступные: {sorted(_PAD_MODES)}."
        )


def _pad_to_power_of_two(data, mode: str = "zero"):
    """
    Дополнить кадр до степени двойки:
    1) "zero": нулями в лог области;
    2) "reflect": зеркально, с повтором края.

    data — список списков mpfr/mpc либо numpy-массив (float64-тракт)
    """
    _validate_pad(mode)
    is_array = isinstance(data, np.ndarray)
    if is_array:
        rows, cols = data.shape
    else:
        rows, cols = len(data), len(data[0])
    target_rows = _next_power_of_two(rows)
    target_cols = _next_power_of_two(cols)

    if target_cols > cols:
        if mode == "zero":
            if is_array:
                blank = np.zeros((rows, target_cols - cols),
                                 dtype=data.dtype)
                data = np.concatenate([data, blank], axis=1)
            else:
                extra = [mpc(0)] * (target_cols - cols)
                data = [list(row) + extra for row in data]
        else:
            mirror = [cols - 1 - k % cols for k in range(target_cols - cols)]
            if is_array:
                data = np.concatenate([data, data[:, mirror]], axis=1)
            else:
                data = [list(row) + [row[j] for j in mirror] for row in data]

    if target_rows > rows:
        if mode == "zero":
            if is_array:
                blank = np.zeros((target_rows - rows, target_cols),
                                 dtype=data.dtype)
                data = np.concatenate([data, blank], axis=0)
            else:
                blank = [mpc(0)] * target_cols
                extra = [list(blank) for _ in range(target_rows - rows)]
                data = list(data) + extra
        else:
            mirror = [rows - 1 - k % rows for k in range(target_rows - rows)]
            if is_array:
                data = np.concatenate([data, data[mirror, :]], axis=0)
            else:
                data = list(data) + [list(data[j]) for j in mirror]

    return data


def _crop(data, n: int, m: int):
    """Отсечь дополнение: обратно к форме исходного кадра."""
    if isinstance(data, np.ndarray):
        return data[:n, :m]
    return [row[:m] for row in data[:n]]


def _is_mpfr_matrix(image) -> bool:
    # Матрица (n, m) значений mpfr: кадр уже в высокой точности
    if isinstance(image, (list, tuple)) and len(image) > 0:
        first = image[0]
        return (isinstance(first, (list, tuple)) and len(first) > 0
                and isinstance(first[0], mpfr))
    return False


def _exp2_rows(data: list, n: int, m: int) -> list:
    # exp2 действительной части в MPFR без округления
    exp2 = gmpy2.exp2
    cache: dict = {}
    out = []
    for row in data[:n]:
        line = []
        for v in row[:m]:
            r = v.real
            e = cache.get(r)
            if e is None:
                e = exp2(r)
                cache[r] = e
            line.append(e)
        out.append(line)
    return out


def _print_dataset(label: str, data) -> None:
    """
    Печатает содержимое массива (вход, фильтр, выход).
    Массив выводится построчно и до последнего элемента,
    полный вывод включается ключом --verbose.

    У комплексных чисел печатаются действительная часть и модуль.
    """
    array = np.asarray(data)
    print(f"{label}: shape={array.shape}")
    with np.printoptions(threshold=np.inf, precision=4, suppress=True,
                         linewidth=240):
        print(array)
        if np.iscomplexobj(array):
            print("  modul:")
            print(np.abs(array))
    print()


def _make_reporter(verbose: bool):
    # Репортёр стадий для apply_info: печатает датасеты при verbose,
    # нумерует шаги, иначе все вызовы — no-op
    step = 0

    def report(label: str, data) -> None:
        nonlocal step
        if verbose:
            step += 1
            _print_dataset(f"{step}. {label}", data)

    return report


class homomorphic_filter:
    """
    Пример использования:
    # ослабить свет, усилить коэффициент отражения
    f = homomorphic_filter(lf_gain=0.5, hf_gain=2.0)
    result = f.apply(image_matrix)

    Кадр произвольного размера для БПФ radix-2 дополняется:
    f.apply(photo, pad="zero") или f.apply(photo, pad="reflect")

    В MPFR-тракте pad=None на не-степени двойки уходит в прямое ДПФ
    O(n²) и выдаёт предупреждение.

    transform="fft" (по умолчанию) — фильтрация через БПФ (radix-2 в
    MPFR, numpy pocketfft в float64); transform="dct" — через
    ортонормированное ДКП-II (ДКП-III как обратное): в MPFR для
    длины-степени двойки — схема Махоула через БПФ длины 2n, иначе
    прямая матрица косинусов; в float64 — схема Махоула через
    np.fft.fft длины 2n для любых размеров. Частотная сетка ДКП:
    du = u/2, dv = v/2 (d0 остаётся в бинах БПФ).

    Матрица mpfr-значений проходит весь тракт в MPFR без промежуточных
    округлений (apply и split).
    """

    def __init__(
        self,
        lf_filter: str = filtration.DEFAULT_LF_FILTER,
        hf_filter: str = filtration.DEFAULT_HF_FILTER,
        lf_gain: float = 1.0,
        hf_gain: float = 1.0,
        d0: float = filtration.D0_DEFAULT,
        order: int = filtration.ORDER_DEFAULT,
        ripple: float = filtration.RIPPLE_DEFAULT,
        use_float64: bool = False,
        transform: str = "fft",
    ):
        _validate_transform(transform)
        # Параметры частотной сетки: проверяются сразу, а не при apply
        filtration._validate_filter_params(d0, order, ripple)
        # Пара ФНЧ и ФВЧ должна быть согласована
        if not (
            (
                lf_filter.startswith("lp_")
                and hf_filter == "hp_" + lf_filter[len("lp_"):]
            )
            or lf_filter == "allpass"
            or hf_filter == "allpass"
        ):
            raise ValueError(
                f"Несогласованная пара фильтров: '{lf_filter}' + "
                f"'{hf_filter}'. Ожидается lp_X и hp_X одной семьи, "
                f"например '{filtration.DEFAULT_LF_FILTER}' + "
                f"'{filtration.DEFAULT_HF_FILTER}', либо 'allpass' "
                f"с любым фильтром."
            )
        self._lf_filter = lf_filter
        self._hf_filter = hf_filter
        # float() — чтобы принимать numpy-числа (np.int64/np.float32)
        lf_gain = float(lf_gain)
        hf_gain = float(hf_gain)
        if not (np.isfinite(lf_gain) and np.isfinite(hf_gain)):
            raise ValueError(
                f"lf_gain={lf_gain}, hf_gain={hf_gain}: "
                f"ожидаются конечные числа"
            )
        # множитель НЧ-части: <1 ослабляет свет
        self._lf_gain = mpfr(lf_gain)
        # ВЧ-множитель: >1 подчёркивает детали
        self._hf_gain = mpfr(hf_gain)

        # Параметры частотной сетки
        self._filter_params = {
            "d0": d0,  # Частота среза в пикселях
            "order": order, # Крутизна среза АЧХ
            "ripple": ripple,  # Неравномерность АЧХ Чеб-1 в пол.пропус.
        }

        # Суммарная АЧХ (для оптимизации)
        self._response = None
        self._response_size = None
        self._response_parts = None
        # Аффинная свёртка АЧХ: lf·LP + hf·HP = c0 + c1·LP (HP = 1 − LP)
        self._resp_c0, self._resp_c1, self._lp_name = self._affine(
            self._lf_gain, self._hf_gain)
        # Кэш матрицы ФНЧ по размеру спектра
        self._lp_cache: dict = {}
        self._lp_cache_f64: dict = {}
        # Быстрый тракт float64 (БПФ numpy); по умолчанию MPFR
        self._use_float64 = bool(use_float64)
        # Базис частотного преобразования: "fft" (по умолчанию) или "dct"
        self._transform = transform

    def _lifted_pixels(self, image, mpfr_in: bool, n: int, m: int):
        # Пикселы, которые _logarithm поднимет до MIN_VALUE перед log2.
        # Подъём только неположительных (v <= 0) — единственных значений,
        # непригодных для log2; на выходе поднятые пикселы обнуляются.
        if mpfr_in:
            return [(i, j) for i, row in enumerate(image)
                    for j, v in enumerate(row) if v <= 0]
        return np.asarray(image, dtype=np.float64) <= 0

    def _affine(self, lf_gain, hf_gain) -> tuple:
        """
        Аффинная свёртка АЧХ: (c0, c1, имя ФНЧ), при которой
            lf_gain·LP + hf_gain·HP = c0 + c1·LP.

        Для согласованной пары lp_X/hp_X ФВЧ дополняет ФНЧ до единицы
        (HP = 1 − LP), поэтому свёртка выражается одной матрицей LP:

            lf·LP + hf·(1 − LP) = hf + (lf − hf)·LP.

        Случаи allpass сводятся к тому же виду (LP = 1 либо LP другой
        семьи). Возвращаемое имя ФНЧ — None, когда c1 = 0 (АЧХ постоянна
        и частотная обработка не нужна).
        """
        lf, hf = self._lf_filter, self._hf_filter
        if lf == "allpass" and hf == "allpass":
            return lf_gain + hf_gain, mpfr(0), None
        if lf == "allpass":
            # LP = 1; HP — либо 1 − LP_X (пара hp_X), либо LP_X (lp_X)
            if hf.startswith("hp_"):
                return lf_gain + hf_gain, -hf_gain, "lp_" + hf[3:]
            return lf_gain, hf_gain, hf
        if hf == "allpass":
            return hf_gain, lf_gain, lf
        return hf_gain, lf_gain - hf_gain, lf

    def _get_lp_matrix(self, size: tuple, use_float64: bool = False):
        # Матрица ФНЧ семьи H(u,v) с кэшем по размеру спектра и базису;
        # use_float64=True — векторная float64-матрица (отдельный кэш)
        cache = self._lp_cache_f64 if use_float64 else self._lp_cache
        key = (size, self._transform)
        lp_matrix = cache.get(key)
        if lp_matrix is None:
            lp_matrix = filtration.get_filter(
                self._lp_name, size[0], size[1], use_float64=use_float64,
                grid=self._transform, **self._filter_params)
            cache[key] = lp_matrix
        return lp_matrix

    def _get_response(self, size: tuple, verbose: bool) -> tuple:
        # Явная свёрнутая АЧХ S * (lf_gain*ФНЧ + hf_gain*ФВЧ).
        # для тестов
        if self._response_size != size or self._response is None:
            lf_matrix = filtration.get_filter(
                self._lf_filter, *size, grid=self._transform,
                **self._filter_params)
            hf_matrix = filtration.get_filter(
                self._hf_filter, *size, grid=self._transform,
                **self._filter_params)
            lf_gain, hf_gain = self._lf_gain, self._hf_gain
            self._response = [
                [lf * lf_gain + hf * hf_gain for lf, hf in zip(l_row, h_row)]
                for l_row, h_row in zip(lf_matrix, hf_matrix)
            ]
            self._response_size = size
            self._response_parts = (lf_matrix, hf_matrix) if verbose else None
        if verbose and self._response_parts is None:
            self._response_parts = (
                filtration.get_filter(self._lf_filter, *size,
                                      grid=self._transform,
                                      **self._filter_params),
                filtration.get_filter(self._hf_filter, *size,
                                      grid=self._transform,
                                      **self._filter_params),
            )
        return self._response_parts, self._response

    def apply(
        self,
        image,
        pad: str = None,
        window: str = None,
        as_float: bool = False,
    ):
        """
        Применить гомоморфный фильтр к изображению.
        (обработка в mpfr без промежуточных округлений)

        Параметры:
            image: входная матрица формы (n, m), значения >= 0
                   (неположительные пикселы поднимаются до MIN_VALUE
                   перед log2 и обнуляются на выходе;
                   numpy.ndarray; список списков приводится к ndarray;
                   матрица mpfr-значений проходит весь процесс в MPFR)
            pad: "zero" — дополнить кадр нулями до степени двойки,
                 "reflect" — дополнить зеркально;
                 None — без дополнения (в MPFR-тракте на не-степени
                 двойки — прямое ДПФ O(n²) с предупреждением;
                 в float64-тракте быстро для любых размеров)
            window: имя окна из filtration, после ОБПФ окно компенсируется
            as_float: False (по умолчанию) — int64 с округлением;
                      True — без округления: float64 при numpy-входе,
                      матрица mpfr при mpfr-входе

        При use_float64=True фильтр считается в float64 (numpy).

        Возвращает:
            numpy.ndarray: результат в формате входной матрицы (int64
            при as_float=False; float64 при as_float=True);
            пикселы, поднятые до MIN_VALUE перед log2, обнуляются
            на выходе (подход A)

        Исключения:
            ValueError: если форма входной матрицы не (n, m)
        """
        return self._apply(image, pad, window, verbose=False,
                           as_float=as_float)

    # apply с отладочным выводом
    def apply_info(
        self,
        image,
        pad: str = None,
        window: str = None,
    ) -> np.ndarray:
        return self._apply(image, pad, window, verbose=True)

    def split(
        self,
        image,
        pad: str = None,
        window: str = None,
    ) -> tuple:
        """
        Разделить одноканальный кадр на карты освещённости E (ФНЧ)
        и коэффициента отражения R (ФВЧ) за один проход.
        без окна:   log2 R = log2 I − log2 E
        с окном:    log2 R = (окно − A) / max(w, floor),
                    где A = crop(ОБПФ(S·LP)) — деление на окно
                    ограничено снизу и нелинейно, вычитание
                    выполняется до него

        Параметры:
            image: входная матрица формы (n, m), значения >= 0
                   (неположительные пикселы поднимаются до MIN_VALUE
                   перед log2 и обнуляются на выходе;
                   numpy.ndarray; список списков mpfr-значений
                   проходит весь процесс в MPFR)
            pad: "zero" — дополнить кадр нулями до степени двойки,
                 "reflect" — дополнить зеркально;
                 None — без дополнения (в MPFR-тракте на не-степени
                 двойки — прямое ДПФ O(n²) с предупреждением;
                 в float64-тракте быстро для любых размеров);
            window: имя окна из filtration, после ОБПФ окно компенсируется

        Возвращает:
            (e_map, r_map): float64-матрицы (n, m) при numpy-входе,
            списки списков mpfr при mpfr-входе; пикселы, поднятые
            до MIN_VALUE перед log2, компенсированы как в apply

        При use_float64=True фильтр считается в float64 (numpy).

        Исключения:
            ValueError: если форма входной матрицы не (n, m)
        """
        report = _make_reporter(False)
        e_c0, e_c1, _ = self._affine(mpfr(1), mpfr(0))
        r_c0, r_c1, _ = self._affine(mpfr(0), mpfr(1))
        # 1-4. Логарифмирование → окно → дополнение → прямое БПФ →
        #      умножение на ФНЧ → обратное БПФ (общий тракт)
        (_, windowed, a, lifted, window_matrix, mpfr_in,
         n, m) = self._log_domain(
            image, pad, window, report, e_c1 != 0 or r_c1 != 0)

        # 3. Карты в области log2: E = 0·окно + 1·A, R = 1·окно − 1·A
        #    (ФНЧ и ФВЧ: HP = 1 − LP)
        e_log = self._combine((e_c0, e_c1), windowed, a)
        r_log = self._combine((r_c0, r_c1), windowed, a)
        # Компенсация окна после ОБПФ (вычитание — до деления)
        if window_matrix is not None:
            e_log = _div_rows(e_log, window_matrix)
            r_log = _div_rows(r_log, window_matrix)

        # 5-7. Антилогарифмирование, округление, компенсация MIN_VALUE
        e_map = self._finish(e_log, lifted, mpfr_in, n, m, True, report)
        r_map = self._finish(r_log, lifted, mpfr_in, n, m, True, report)
        return e_map, r_map

    # Функция гомоморфной фильтрации (общая реализация для apply/apply_info)
    def _apply(
        self,
        image,
        pad: str,
        window: str,
        verbose: bool,
        as_float: bool = False,
    ):
        report = _make_reporter(verbose)
        # 1-4. Логарифмирование → окно → дополнение → прямое БПФ →
        #      умножение на ФНЧ → обратное БПФ (общий тракт)
        (_, windowed, a, lifted, window_matrix, mpfr_in, n, m) = (
            self._log_domain(image, pad, window, report, self._resp_c1 != 0))

        # 3. Аффинная АЧХ: lf·LP + hf·HP = c0 + c1·LP в log-области
        restored = self._combine((self._resp_c0, self._resp_c1), windowed, a)
        report("combine LF/HF", restored)
        # Компенсация окна после ОБПФ
        if window_matrix is not None:
            restored = _div_rows(restored, window_matrix)
            report(f"division by window '{window}'", restored)

        # 5-7. Антилогарифмирование, округление, компенсация MIN_VALUE
        return self._finish(restored, lifted, mpfr_in, n, m, as_float, report)

    def _log_domain(self, image, pad, window, report, need_lp):
        """
        Общие стадии гомоморфного тракта до объединения: log2 → окно →
        дополнение до степени двойки → прямое БПФ/ДКП → ОБПФ/ОДКП(S·LP).

        Возвращает (log_data, windowed, a, lifted, window_matrix,
        mpfr_in, n, m), где
            log_data      — log2(I) без окна, (n, m);
            windowed      — log2(I) с окном, (n, m) (без окна это
                            тот же объект, что log_data);
            a             — crop(ОБПФ(S·LP)), (n, m), либо None,
                            если need_lp = False (АЧХ постоянна);
            lifted        — пикселы, поднятые до MIN_VALUE перед log2;
            window_matrix — матрица окна либо None.

        При use_float64=True данные — numpy-массивы float64, БПФ —
        np.fft.fft2/ifft2 (pocketfft, любые размеры), ДКП — по схеме
        Махоула через np.fft.fft длины 2n (тоже любые размеры),
        mpfr_in = False.

        Базис задаётся self._transform: "fft" (по умолчанию) или "dct".
        """
        use_float64 = self._use_float64
        is_dct = self._transform == "dct"
        if use_float64:
            if _is_mpfr_matrix(image):
                raise ValueError(
                    "use_float64=True не принимает mpfr-матрицу: "
                    "используйте numpy-вход или use_float64=False"
                )
            image = np.asarray(image, dtype=np.float64)
            if image.ndim != 2:
                raise ValueError(
                    f"Ожидается одноканальное изображение формы (n, m), "
                    f"получена форма {image.shape}"
                )
            n, m = image.shape
            mpfr_in = False
        else:
            _setup_precision()
            mpfr_in = _is_mpfr_matrix(image)
            if not mpfr_in:
                image = np.asarray(image)
                if image.ndim != 2:
                    raise ValueError(
                        f"Ожидается одноканальное изображение формы (n, m), "
                        f"получена форма {image.shape}"
                    )
                n, m = image.shape
            else:
                n, m = len(image), len(image[0])

        if pad is not None:
            _validate_pad(pad)

        report("input I", image)
        # 1. Логарифмирование: поднимаются только v <= 0 (как в MPFR),
        #    дробные в (0, MIN_VALUE) не трогаются
        lifted = self._lifted_pixels(image, mpfr_in, n, m)
        if use_float64:
            log_data = np.log2(np.where(lifted, MIN_VALUE, image))
        else:
            log_data = self._logarithm(image)
        report("log2(I)", log_data)

        # Окно и дополнение до степени двойки
        window_matrix = (
            filtration.get_window(window, n, m, use_float64=use_float64)
            if window is not None else None
        )
        if window_matrix is not None:
            windowed = _mul_rows(log_data, window_matrix)
            report(f"multiplication by window '{window}'", windowed)
        else:
            windowed = log_data

        a = None
        if need_lp:
            if pad is not None:
                padded = _pad_to_power_of_two(windowed, pad)
                report(f"addition to the power of two ('{pad}')", padded)
            else:
                padded = windowed
                if not use_float64 and (
                    not _is_power_of_two(n) or not _is_power_of_two(m)
                ):
                    method = "прямое ДПФ" if not is_dct else "наивное ДКП"
                    warnings.warn(
                        f"pad=None в MPFR-тракте на размере не-степени "
                        f"двойки использует {method} O(n²) и может "
                        f"работать долго; используйте "
                        f"pad='reflect' или use_float64=True",
                        UserWarning,
                        stacklevel=2,
                    )
            # 2. Прямое БПФ или ДКП
            spectrum = _transform_2d(padded, inverse=False,
                                     use_float64=use_float64,
                                     transform=self._transform)
            report("DCT" if is_dct else "FFT", spectrum)
            # 3. Обработка спектра
            size = (padded.shape if use_float64
                    else (len(padded), len(padded[0])))
            lp = self._get_lp_matrix(size, use_float64)
            report(f"AFC LPF '{self._lp_name}'", lp)
            spectrum = _mul_rows(spectrum, lp)
            report("S·LPF", spectrum)
            # 4. Обратное БПФ или ДКП через ФНЧ
            a = _transform_2d(spectrum, inverse=True,
                              use_float64=use_float64,
                              transform=self._transform)
            report("inverse DCT (LPF)" if is_dct
                   else "inverse FFT (LPF)", a)
            # Анти-дополнение до степени двойки
            a = _crop(a, n, m)
            report("opposite padding", a)
        else:
            report("constant response: transform skipped", windowed)

        return (log_data, windowed, a, lifted, window_matrix, mpfr_in, n, m)

    @staticmethod
    def _combine(coeffs, windowed, a):
        # Результат в log-области: c0·окно + c1·A
        c0, c1 = coeffs
        if isinstance(windowed, np.ndarray):
            c0, c1 = float(c0), float(c1)
            if a is None:
                return c0 * windowed
            return c0 * windowed + c1 * a
        if a is None:
            return [[c0 * v for v in row] for row in windowed]
        return [[c0 * w + c1 * av for w, av in zip(w_row, a_row)]
                for w_row, a_row in zip(windowed, a)]

    def _compensate(self, result, lifted, mpfr_in, as_float):
        # 7. Компенсация MIN_VALUE: поднятые пикселы (v <= 0) обнуляются
        #    на выходе
        if mpfr_in:
            # mpfr поднимает v <= 0 до MIN_VALUE → на выходе точный 0
            for i, j in lifted:
                result[i][j] = mpfr(0)
            return result
        # numpy: поднятые пикселы → 0
        if lifted.any():
            result[lifted] = 0.0 if as_float else 0
        return result

    def _finish(self, restored, lifted, mpfr_in, n, m, as_float, report):
        # 5-7. Антилогарифмирование, округление и компенсация MIN_VALUE
        if self._use_float64:
            # 5-6. float64-тракт: exp2, округление
            with np.errstate(over="ignore", invalid="ignore"):
                y = np.exp2(np.real(restored))
            report("exp2 and rounding", y)
            if as_float:
                result = np.asarray(y, dtype=np.float64)
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    rounded = np.floor(y + 0.5)
                # IEEE 754: NaN -> 0, переполнение -> насыщение int64.
                # float(int64.max) округляется до 2^63 и при astype даёт
                # -2^63, поэтому берём ближайшее представимое снизу.
                limit = np.nextafter(float(np.iinfo(np.int64).max), 0.0)
                rounded = np.nan_to_num(rounded, nan=0.0, posinf=limit,
                                        neginf=0.0)
                result = np.clip(rounded, 0.0, limit).astype(np.int64)
            # 7. Компенсация MIN_VALUE
            if lifted.any():
                result = result.copy()
                result[lifted] = 0.0 if as_float else 0
                report("MIN_VALUE compensation", result)
            return result
        if mpfr_in:
            # 5. Антилогарифмирование exp2 (mpfr)
            result = _exp2_rows(restored, n, m)
            report("exp2 (mpfr)", result)
            # 7. Компенсация MIN_VALUE
            result = self._compensate(result, lifted, mpfr_in, as_float)
            if as_float:
                return result
            # 6. Округление к ближайшему целому с допуском _EPS
            round_away = gmpy2.round_away
            return np.array([[int(round_away(v + _EPS)) for v in row]
                             for row in result], dtype=np.int64)

        # 5-6. Антилогарифмирование и округление (float64 → int64)
        result = self._antilogarithm(restored, n, m, as_float=as_float)
        report("exp2 and rounding", result)
        # 7. Компенсация MIN_VALUE
        result = self._compensate(result, lifted, mpfr_in, as_float)
        if lifted.any():
            report("MIN_VALUE compensation", result)
        return result

    def _logarithm(self, image) -> list:
        # Логарифмирование по основанию 2.
        # mpfr-вход (для ycbcr): log2 считается в MPFR
        if _is_mpfr_matrix(image):
            cache: dict = {}
            out = []
            for row in image:
                line = []
                for v in row:
                    c = cache.get(v)
                    if c is None:
                        c = mpc(gmpy2.log2(v if v > 0 else mpfr(MIN_VALUE)))
                        cache[v] = c
                    line.append(c)
                out.append(line)
            return out
        arr = np.asarray(image, dtype=np.float64)
        # неположительные пикселы поднимаются до MIN_VALUE (1.0):
        # log2(1) = 0; на выходе они обнуляются в _compensate.
        # Дробные в (0, MIN_VALUE) не трогаются (как в float64-тракте)
        if (arr <= 0).any():
            arr = np.where(arr <= 0, MIN_VALUE, arr)

        cache: dict = {}
        rows = arr.tolist()
        out = []
        for row in rows:
            line = []
            for v in row:
                c = cache.get(v)
                if c is None:
                    c = mpc(gmpy2.log2(mpfr(v)))
                    cache[v] = c
                line.append(c)
            out.append(line)
        return out

    def _antilogarithm(self, data: list, n: int, m: int,
                       as_float: bool = False) -> np.ndarray:
        # Антилогарифмирование exp2 и округление к ближайшему целому.
        # as_float=True — без округления
        vals = [v.real for row in data[:n] for v in row[:m]]
        total = n * m
        x = np.fromiter((float(v) for v in vals), dtype=np.float64,
                        count=total)
        with np.errstate(over="ignore", invalid="ignore"):
            y = np.exp2(x)
        if as_float:
            return y.reshape(n, m)
        ok = np.isfinite(y) & (y < 9.0e18)
        ok &= np.abs(y - (np.floor(y) + 0.5)) > (
            _ROUND_MARGIN * np.maximum(1.0, y)
        )
        out = np.floor(np.where(ok, y, 0.0) + 0.5).astype(np.int64)
        exact = np.flatnonzero(~ok)
        if exact.size:
            exp2 = gmpy2.exp2
            for i in exact:
                out[i] = int(gmpy2.round_away(exp2(vals[int(i)]) + _EPS))
        return out.reshape(n, m)
