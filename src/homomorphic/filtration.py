"""
Модуль фильтров частотной области для гомоморфной фильтрации.

Архитектура (как словари типов в image.py — без ООП):
    - _filter_types — реестр фильтров: имя -> функция матрицы H(u,v)
    - _window_types — реестр окон: имя -> функция матрицы w(i,j)
    - get_filter(name, n, m, use_float64=False, **params) — матрица H
      (единственная точка входа)
    - get_window(name, n, m, use_float64=False, **params) — матрица окна w

Функции принимают use_float64=False (MPFR, по умолчанию)

Ссылки:
 1. Гонсалес Р. Цифровая обработка изображений / Р. Гонсалес, Р. Вудс. М.:
    Техносфера, 2012. 1104 с.
"""

import inspect

import gmpy2
from gmpy2 import mpfr
import numpy as np

# Параметры фильтров по умолчанию
D0_DEFAULT = None        # частота среза: None -> min(n,m)/4
ORDER_DEFAULT = 2        # порядок фильтра
RIPPLE_DEFAULT = 1.0     # неравномерность Чебышёва в полосе, дБ


def _validate_d0(d0) -> None:
    # Частота среза: None (авто) или положительное конечное число
    if d0 is None:
        return
    value = float(d0)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"d0={d0}: ожидается положительное число или None"
        )


def _validate_order(order) -> None:
    # Порядок фильтра: целое >= 1
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(f"order={order}: ожидается целое >= 1")
    if order < 1:
        raise ValueError(f"order={order}: ожидается целое >= 1")


def _validate_ripple(ripple) -> None:
    # Неравномерность Чебышёва: неотрицательное конечное число, дБ
    value = float(ripple)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"ripple={ripple}: ожидается число >= 0")


def _validate_filter_params(d0, order, ripple) -> None:
    # Общая проверка параметров фильтра (вызывается из homomorphic_filter)
    _validate_d0(d0)
    _validate_order(order)
    _validate_ripple(ripple)


def _allpass_matrix(n: int, m: int, use_float64: bool = False,
                    grid: str = "fft"):
    """Allpass: H(u,v) = 1 — все частоты проходят без изменений."""
    if use_float64:
        return np.ones((n, m), dtype=np.float64)
    one = mpfr(1)
    return [[one] * m for _ in range(n)]


# Частотные сетки: БПФ (по умолчанию) или ДКП-II
GRIDS = ("fft", "dct")


def _validate_grid(grid: str) -> None:
    # Проверка частотной сетки: БПФ или ДКП
    if grid not in GRIDS:
        raise ValueError(
            f"Неизвестная частотная сетка: '{grid}'. "
            f"Доступные: {GRIDS}."
        )


def _squared_distances(n: int, m: int, use_float64: bool = False,
                       grid: str = "fft") -> tuple:
    """
    Квадраты частотных расстояний: du^2 по строкам, dv^2 по столбцам.
    D(u,v) = sqrt(du^2 + dv^2):
        grid="fft" — du = min(u, n-u), dv = min(v, m-v);
        grid="dct" — du = u/2, dv = v/2: индекс k ДКП-II соответствует
                     углу pi*k/n, то есть k/2 бинам БПФ.
    """
    _validate_grid(grid)
    if use_float64:
        rows = np.arange(n, dtype=np.float64)
        cols = np.arange(m, dtype=np.float64)
        if grid == "dct":
            du = rows / 2.0
            dv = cols / 2.0
        else:
            du = np.minimum(rows, n - rows)
            dv = np.minimum(cols, m - cols)
        return du * du, dv * dv
    if grid == "dct":
        # u^2/4 — точное двоичное значение в mpfr (кэш по целому u^2+v^2)
        du2 = [mpfr(u * u) / 4 for u in range(n)]
        dv2 = [mpfr(v * v) / 4 for v in range(m)]
        return du2, dv2
    du2 = [min(u, n - u) ** 2 for u in range(n)]
    dv2 = [min(v, m - v) ** 2 for v in range(m)]
    return du2, dv2


def _distance_matrix(n: int, m: int, use_float64: bool = False,
                     grid: str = "fft"):
    # Расстояние от частоты (u,v) до DC
    if use_float64:
        du2, dv2 = _squared_distances(n, m, True, grid)
        return np.sqrt(du2[:, None] + dv2[None, :])
    return _from_distance(n, m, lambda d: d, grid=grid)


def _chebyshev_t(order: int, x) -> "mpfr":
    """
    Полином Чебышёва первого рода:
    T[0] = 1, T[1] = x, T[k] = 2*x*T[k-1] – T[k-2]
    """
    if order == 0:
        return mpfr(1)
    t_prev = mpfr(1)
    t = mpfr(x)
    for _ in range(2, order + 1):
        t_prev, t = t, 2 * x * t - t_prev
    return t


def _from_distance(n: int, m: int, h_of_d, grid: str = "fft") -> list:
    """
    Матрица H(u,v) = h(D(u,v)) — формула от расстояния до DC.

    Значение зависит только от du^2 + dv^2 (целого или mpfr-ключа).
    Корень и вся формула считаются один раз на каждое
    встреченное значение.
    """
    du2_list, dv2_list = _squared_distances(n, m, grid=grid)
    h_cache: dict = {}
    out = []
    for du2 in du2_list:
        row = []
        for dv2 in dv2_list:
            key = du2 + dv2
            h = h_cache.get(key)
            if h is None:
                d = gmpy2.sqrt(mpfr(key))
                h = h_of_d(d)
                h_cache[key] = h
            row.append(h)
        out.append(row)
    return out


def _complement(lp, use_float64: bool = False):
    """
    Дополнение до 1: H = 1 − ФНЧ (получение ФВЧ из ФНЧ).

    Нужно, чтобы не терялись и не дублировались частоты.
    """
    if use_float64:
        return 1.0 - lp
    one = mpfr(1)
    return [[one - h for h in row] for row in lp]


def _cutoff(d0, n: int, m: int, use_float64: bool = False):
    """
    Частота среза D0: явное значение — в пикселях,
    None (по умолчанию) — четверть min(n, m).
    """
    _validate_d0(d0)
    if d0 is None:
        if use_float64:
            return min(n, m) / 4.0
        return mpfr(min(n, m)) / 4
    return float(d0) if use_float64 else mpfr(d0)


# ФНЧ (низкие частоты — освещение)
def _lp_butterworth_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    order: int = ORDER_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """
    ФНЧ Баттерворта: H = 1 / (1 + (D/D0)^(2*order)).
    Максимально гладкая АЧХ в полосе пропускания (без пульсаций)
    """
    _validate_order(order)
    d0 = _cutoff(d0, n, m, use_float64)
    if use_float64:
        d = _distance_matrix(n, m, True, grid)
        return 1.0 / (1.0 + (d / d0) ** (2 * order))
    return _from_distance(n, m, lambda d: 1 / (1 + (d / d0) ** (2 * order)),
                          grid=grid)


def _lp_chebyshev1_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    order: int = ORDER_DEFAULT,
    ripple: float = RIPPLE_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """
    ФНЧ Чебышёва первого рода:
    |H| = 1 / sqrt(1 + eps^2 * T_order^2(D/D0)),
    eps = sqrt(10^(ripple/10) - 1)
    Равноволновая пульсация в полосе пропускания: усиление
    """
    _validate_order(order)
    _validate_ripple(ripple)
    d0 = _cutoff(d0, n, m, use_float64)
    if use_float64:
        eps2 = 10.0 ** (ripple / 10.0) - 1.0
        x = _distance_matrix(n, m, True, grid) / d0
        t_prev = np.ones_like(x)
        t = x
        for _ in range(2, order + 1):
            t_prev, t = t, 2.0 * x * t - t_prev
        return 1.0 / np.sqrt(1.0 + eps2 * t * t)
    eps2 = mpfr(10) ** (mpfr(ripple) / 10) - 1
    return _from_distance(
        n,
        m,
        lambda d: 1 / gmpy2.sqrt(
            1 + eps2 * _chebyshev_t(order, d / d0) ** 2
        ),
        grid=grid,
    )


def _lp_gaussian_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """
    ФНЧ Гаусса: H = exp(-D^2 / (2*D0^2)),
    на границе D = D0 = 1/sqrt(e) = ~0.607.
    Самый гладкий спад АЧХ, без пульсаций в полосе пропускания.
    """
    d0 = _cutoff(d0, n, m, use_float64)
    if use_float64:
        d = _distance_matrix(n, m, True, grid)
        return np.exp(-(d * d) / (2.0 * d0 * d0))
    inv_2d0sq = 1 / (2 * d0 * d0)
    return _from_distance(n, m, lambda d: gmpy2.exp(-(d * d) * inv_2d0sq),
                          grid=grid)


# ФВЧ (высокие частоты — коэффициент отражения)
def _hp_butterworth_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    order: int = ORDER_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """ФВЧ Баттерворта: H = 1 − ФНЧ Баттерворта."""
    return _complement(
        _lp_butterworth_matrix(n, m, d0, order, use_float64, grid),
        use_float64)


def _hp_chebyshev1_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    order: int = ORDER_DEFAULT,
    ripple: float = RIPPLE_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """ФВЧ Чебышёва первого рода: H = 1 − ФНЧ Чебышёва."""
    return _complement(
        _lp_chebyshev1_matrix(n, m, d0, order, ripple, use_float64, grid),
        use_float64)


def _hp_gaussian_matrix(
    n: int,
    m: int,
    d0: float = D0_DEFAULT,
    use_float64: bool = False,
    grid: str = "fft",
):
    """ФВЧ Гаусса: H = 1 − ФНЧ Гаусса."""
    return _complement(
        _lp_gaussian_matrix(n, m, d0, use_float64, grid), use_float64)


# Типы фильтров
_filter_types = {
    "allpass": _allpass_matrix,
    "lp_butterworth": _lp_butterworth_matrix,
    "hp_butterworth": _hp_butterworth_matrix,
    "lp_chebyshev1": _lp_chebyshev1_matrix,
    "hp_chebyshev1": _hp_chebyshev1_matrix,
    "lp_gaussian": _lp_gaussian_matrix,
    "hp_gaussian": _hp_gaussian_matrix,
}

# Фильтры по умолчанию
DEFAULT_LF_FILTER = "lp_butterworth"
DEFAULT_HF_FILTER = "hp_butterworth"


def get_filter(name: str, n: int, m: int, use_float64: bool = False,
               grid: str = "fft", **params) -> list | np.ndarray:
    """
    Получить матрицу H(u,v) размера n x m.

    Параметры:
        name: имя фильтра из реестра
        n: количество строк
        m: количество столбцов
        use_float64: False (по умолчанию) — матрица H из mpfr;
              True — векторная float64-матрица numpy
        grid: "fft" (по умолчанию) — du = min(u, n-u);
              "dct" — du = u/2 (индекс ДКП-II = половина бина БПФ)
        **params: параметры фильтра (d0, order, ripple); каждому
              фильтру передаются только те, что нужны

    Возвращает:
        list | numpy.ndarray: матрица H из mpfr (список списков) или
        float64-массив (n, m) при use_float64=True

    Исключения:
        ValueError: если name не из реестра или grid неизвестна
    """
    if name not in _filter_types:
        raise ValueError(
            f"Неизвестный тип фильтра: '{name}'. "
            f"Доступные: {sorted(_filter_types)}."
        )
    _validate_grid(grid)
    matrix_of = _filter_types[name]
    declared = inspect.signature(matrix_of).parameters
    kwargs = {k: v for k, v in params.items() if k in declared}
    if "grid" in declared:
        kwargs["grid"] = grid
    return matrix_of(n, m, use_float64=use_float64, **kwargs)


# Оконные функции
TAPER_DEFAULT = 0.5      # доля ширины скоса окна Тьюки


def _hann_axis(length: int, use_float64: bool = False):
    """
    Ось окна Ханна: w = 0.5 − 0.5*cos(2*pi*i/(length−1)), края → 0
    """
    if use_float64:
        i = np.arange(length, dtype=np.float64)
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / max(length - 1, 1))
    half = mpfr(0.5)
    two_pi = 2 * gmpy2.const_pi()
    return [
        half - half * gmpy2.cos(two_pi * i / max(length - 1, 1))
        for i in range(length)
    ]


def _tukey_axis(length: int, taper: float = TAPER_DEFAULT,
                use_float64: bool = False):
    """
    Ось окна Тьюки: 1 в середине, косинусный скос шириной
    taper*(length−1)/2 с каждого края (taper → 0 — прямоугольник,
    taper = 1 — окно Ханна).
    """
    edge = int(round(taper * (length - 1) / 2))
    if use_float64:
        if edge < 1:
            return np.ones(length, dtype=np.float64)
        i = np.arange(edge, dtype=np.float64)
        ramp = 0.5 - 0.5 * np.cos(np.pi * i / max(edge - 1, 1))
        return np.concatenate(
            [ramp, np.ones(length - 2 * edge), ramp[::-1]])
    if edge < 1:
        return [mpfr(1)] * length
    half = mpfr(0.5)
    pi = gmpy2.const_pi()
    ramp = [half - half * gmpy2.cos(pi * i / max(edge - 1, 1))
            for i in range(edge)]
    return ramp + [mpfr(1)] * (length - 2 * edge) + ramp[::-1]


def _outer(row_axis, col_axis, use_float64: bool = False):
    # Внешнее произведение осей окна (строки × столбцы)
    if use_float64:
        return row_axis[:, None] * col_axis[None, :]
    return [[wx * wy for wy in col_axis] for wx in row_axis]


def _hann_matrix(n: int, m: int, use_float64: bool = False):
    return _outer(_hann_axis(n, use_float64), _hann_axis(m, use_float64),
                  use_float64)


def _tukey_matrix(n: int, m: int, taper: float = TAPER_DEFAULT,
                  use_float64: bool = False):
    return _outer(_tukey_axis(n, taper, use_float64),
                  _tukey_axis(m, taper, use_float64), use_float64)


_window_types = {
    "hann": _hann_matrix,
    "tukey": _tukey_matrix,
}

DEFAULT_WINDOW = "tukey"


def get_window(name: str, n: int, m: int, use_float64: bool = False,
               **params) -> list | np.ndarray:
    """
    Получить матрицу окна w(i,j) размера n x m (1 — сигнал нетронут).

    Параметры:
        name: имя окна из реестра
        n: количество строк
        m: количество столбцов
        use_float64: False (по умолчанию) — матрица из mpfr;
              True — векторная float64-матрица numpy (быстрый тракт)
        **params: параметры окна (taper); окну передаются только те,
              что ему нужны

    Возвращает:
        list | numpy.ndarray: матрица окна из mpfr или float64-массив

    Исключения:
        ValueError: если name не из реестра
    """
    if name not in _window_types:
        raise ValueError(
            f"Неизвестный тип окна: '{name}'. "
            f"Доступные: {sorted(_window_types)}."
        )
    matrix_of = _window_types[name]
    declared = inspect.signature(matrix_of).parameters
    kwargs = {k: v for k, v in params.items()
              if k in declared and k != "use_float64"}
    return matrix_of(n, m, use_float64=use_float64, **kwargs)
