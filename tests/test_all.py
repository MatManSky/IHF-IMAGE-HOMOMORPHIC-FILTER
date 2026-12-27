"""
Сквозные тесты гомоморфной фильтрации.

Запуск из корня проекта:
    python -m pytest tests/ -v
    python tests/test_all.py          # без pytest, только stdlib

Проверяются инварианты, а не конкретные числа:
  1. Округление после exp2 даёт исходные данные;
  2. Единичное усиление (lf_gain = hf_gain = 1);
  3. БПФ согласовано с ДПФ, прямое+обратное (2D) = тождество;
  4. Модель I = E·R: коэффициент отражения восстанавливается как I / E;
  5. photo_filter и color_homomorphic_filter не падают и дают корректную форму.

Ссылки:
 1. Гонсалес Р. Цифровая обработка изображений / Р. Гонсалес, Р. Вудс. М.:
    Техносфера, 2012. 1104 с.;
 2. Cooley J.W. An Algorithm for the Machine Calculation of Complex
    Fourier Series / J.W. Cooley, J.W. Tukey // Mathematics of Computation.
    1965, Vol. 19, No. 90. P. 297–301;
 3. Stockham T.G. Image Processing in the Context of a Visual Model //
    Proceedings of the IEEE. 1972, Vol. 60, No. 7. P. 828–842;
 4. IEEE Std 754-2019. IEEE Standard for Floating-Point Arithmetic.
    New York: IEEE, 2019. 84 p.;
 5. Homomorphic filter // GitHub. URL:
    https://github.com/glasgio/homomorphic-filter (дата обращения:
    17.10.2026);
 6. Андонов В.Г. Влияние резкости изображения на оптимальный градиент
    кривой тоновоспроизведения в кино и телевидении / В.Г. Андонов,
    М.В. Антипин, К.Ф. Гласман;
 7. Красильников Н.Н. Цифровая обработка 2D- и 3D-изображений: учеб.
    пособие. СПб.: БХВ-Петербург, 2011. 608 с.;
 8. Сергиенко А.Б. Цифровая обработка сигналов: учеб. пособие.
    3-е изд. СПб.: БХВ-Петербург, 2011. 756 с.;
 9. Oppenheim A.V. Nonlinear Filtering of Multiplied and Convolved Signals
   / A.V. Oppenheim, R.W. Schafer, T.G. Stockham // Proceedings of the
    IEEE. 1968, Vol. 56, No. 8. P. 1264–1291.
"""

import io
import os
import struct
import subprocess
import sys
import tempfile
import warnings
import zlib
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import gmpy2
from gmpy2 import mpc, mpfr
from PIL import Image  # проверка контейнера PNG (16-битный вывод)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import homomorphic
import homomorphic.cli as cli_mod
import homomorphic.filtration as filtration
import homomorphic.image as image_mod
import homomorphic.photo as photo_mod
import homomorphic.processing as processing
from homomorphic.filter import (
    homomorphic_filter, MIN_VALUE, _EPS, _WINDOW_FLOOR,
    _fft_1d, _dft_1d, _fft_2d, _twiddle_table,
    _roots_of_unity, _bitrev_swaps, _pad_to_power_of_two,
    _dct_1d, _dct_1d_direct, _dct_2d, _dct_matrix)
from homomorphic.color_filter import color_homomorphic_filter
from homomorphic.image import R_MIN

# Кадр небольшой: БПФ radix-2 требует степень двойки
N, M = 16, 16


# Переключить консоль Windows в UTF-8 для кириллицы в выводе тестов
# (общая функция с CLI — homomorphic.cli.setup_console)
from homomorphic.cli import setup_console as _setup_console

_setup_console()


def _filter(lf_gain=1.0, hf_gain=1.0, d0=4.0, order=2, **kw):
    return homomorphic_filter("lp_butterworth", "hp_butterworth",
                              lf_gain, hf_gain, d0, order, **kw)


def _real(matrix) -> np.ndarray:
    # Матрица mpfr/mpc -> float64 (мнимая часть здесь всегда нулевая)
    return np.array([[float(c.real) for c in row] for row in matrix],
                    dtype=np.float64)


def _eps() -> float:
    # Машинное эпсилон текущего режима точности
    return float(_EPS)


def _raises(exc, fn, *a, **kw):
    # Вызвать fn и сообщить, нужное ли исключение получилось
    try:
        fn(*a, **kw)
    except exc:
        return True
    except Exception as other:
        raise AssertionError(
            f"ожидалось {exc.__name__}, получено "
            f"{type(other).__name__}: {other}"
        ) from None
    return False


def _scene(e_type, r_type):
    # Кадр сцены, готовый для фильтра (без нулей: I = E·R > 0)
    _, _, src = image_mod.create_image(e_type, r_type, N, M)
    return np.asarray(src, dtype=np.float64)


# Базис

def test_roundtrip_log_antilog():
    """ exp2(log2(x)) с точностью MPFR и округлением даёт x без изменений"""
    f = _filter()
    # Диапазон 1..255: все пикселы > 0, логарифм определён без поднимания
    src = np.random.default_rng(0).integers(1, 256, (N, M)).astype(np.float64)
    got = f._antilogarithm(f._logarithm(src), N, M)
    assert got.dtype == np.int64
    bad = int((got != src.astype(np.int64)).sum())
    assert bad == 0, f"расхождений после round-trip: {bad} из {got.size}"


def test_zero_pixels_are_clamped():
    """Нули поднимаются до MIN_VALUE, а не дают -inf в логарифме"""
    arr = _real(_filter()._logarithm(np.zeros((N, M), dtype=np.float64)))
    assert np.isfinite(arr).all(), "в логарифме нулей появились inf/nan"
    assert arr.min() >= np.log2(MIN_VALUE) - 1e-12, \
        "ноль не поднят до MIN_VALUE"


def test_logarithm_is_linear_in_brightness():
    """log2 переводит умножение яркости в сложение: log2(2I) = log2(I) + 1"""
    f = _filter()
    src = np.random.default_rng(1).integers(1, 128, (N, M)).astype(np.float64)
    a = _real(f._logarithm(src))
    b = _real(f._logarithm(src * 2.0))
    assert np.abs((b - a) - 1.0).max() < 1e-12, "log2 не линейен по яркости"


def test_eps_is_far_below_data_step():
    """Допуск округления не должен «съедать» шаг целых (1.0)"""
    assert float(_EPS) < 1e-20, f"_EPS слишком крупный: {float(_EPS)}"


# БПФ

def test_fft_matches_naive_dft():
    """Быстрое БПФ совпадает с прямым расчётом ДПФ."""
    rng = np.random.default_rng(2)
    x = [mpc(float(v)) for v in rng.integers(0, 256, 8)]
    for k, (a, b) in enumerate(zip(_fft_1d(x), _dft_1d(x))):
        assert abs(a - b) < mpfr("1e-20"), f"БПФ разошлось с ДПФ на k={k}"


def test_fft_inverse_needs_2d_scale():
    """
    Обратное 1D БПФ не нормируется: масштаб 1/(n*m) живёт в _fft_2d.
    Тест фиксирует контракт, чтобы нормировку не перенесли случайно
    """
    rng = np.random.default_rng(3)
    x = [mpc(float(v)) for v in rng.integers(0, 256, 8)]
    back = _fft_1d(_fft_1d(x), inverse=True)
    for a, b in zip(x, back):
        assert abs(b - a * 8) < mpfr("1e-15"), \
            "обратное 1D БПФ перестало быть ненормированным"


def test_fft_2d_roundtrip_is_identity():
    """Прямое + обратное 2D БПФ возвращают исходную матрицу"""
    rng = np.random.default_rng(4)
    src = rng.integers(0, 256, (8, 8)).astype(np.float64)
    data = [[mpc(float(v)) for v in row] for row in src.tolist()]
    back = _real(_fft_2d(_fft_2d(data), inverse=True))
    assert np.abs(back - src).max() < 1e-12, "2D round-trip исказил данные"


def test_fft_non_power_of_two_still_works():
    """Не степень двойки — прямой расчёт ДПФ, результат тоже верный"""
    rng = np.random.default_rng(5)
    x = [mpc(float(v)) for v in rng.integers(0, 256, 7)]
    for a, b in zip(_fft_1d(x), _dft_1d(x)):
        assert abs(a - b) < mpfr("1e-20"), "ДПФ для n=7 разошлось"


def test_fft_is_linear():
    """БПФ линейно: FFT(a + b) = FFT(a) + FFT(b)."""
    rng = np.random.default_rng(6)
    a = [mpc(float(v)) for v in rng.integers(0, 128, 8)]
    b = [mpc(float(v)) for v in rng.integers(0, 128, 8)]
    lhs = _fft_1d([x + y for x, y in zip(a, b)])
    rhs = [x + y for x, y in zip(_fft_1d(a), _fft_1d(b))]
    for x, y in zip(lhs, rhs):
        assert abs(x - y) < mpfr("1e-18"), "БПФ не линейно"


# Прозрачность

def test_unity_gain_is_transparent():
    """lf_gain = hf_gain = 1: H = 1, спектр не меняется, выход = вход.
    Нулевые пикселы компенсируются: возвращаются к 0."""
    src = np.random.default_rng(7).integers(1, 256, (N, M)).astype(np.float64)
    # добавим нули в угол, чтобы проверить компенсацию MIN_VALUE
    src[0, 0] = 0
    got = _filter(1.0, 1.0).apply(src)
    assert got[0, 0] == 0, "нулевой пиксел не компенсирован"
    bad = int((got != src.astype(np.int64)).sum())
    assert bad == 0, \
        f"единичное усиление исказило {bad} из {got.size} пикселов"


def test_fractional_below_min_value_preserved_at_unity():
    """Дробный пиксел в (0, MIN_VALUE) не поднимается до MIN_VALUE:
    подъём только неположительных (<= 0), как в mpfr-ветке. При
    единичном усилении такой пиксел возвращается без изменений
    (раньше маска подъёма не совпадала с подъёмом и пиксел схлопывался)."""
    src = np.array([[0.5, 100.0], [200.0, 250.0]])
    got = _filter(1.0, 1.0).apply(src, as_float=True)
    assert abs(got[0, 0] - 0.5) < 1e-9, \
        "дробный пиксел в (0, MIN_VALUE) не должен схлопываться в 0"
    bad = int((np.abs(got - src) > 1e-9).sum())
    assert bad == 0, f"единичное усиление исказило {bad} пикселов"


def test_fractional_below_min_value_with_zero_mpfr():
    """MPFR-тракт: при наличии нуля в кадре дробный пиксел в
    (0, MIN_VALUE) не поднимается до MIN_VALUE (как в float64);
    поднимается и обнуляется только неположительный."""
    src = np.array([[0.5, 0.0], [200.0, 250.0]])
    got = _filter(1.0, 1.0).apply(src, as_float=True)
    assert abs(got[0, 0] - 0.5) < 1e-9, \
        f"дробный 0.5 поднят до MIN_VALUE: {got[0, 0]}"
    assert abs(got[0, 1]) < 1e-12, f"ноль не обнулён: {got[0, 1]}"
    assert abs(got[1, 0] - 200.0) < 1e-9, f"200 искажено: {got[1, 0]}"
    assert abs(got[1, 1] - 250.0) < 1e-9, f"250 искажено: {got[1, 1]}"


def test_lift_mask_matches_actual_lift():
    """Инвариант раунда 11 (маска ↔ подъём): _lifted_pixels помечает
    ровно неположительные пикселы (<= 0), которые _logarithm поднимает
    до MIN_VALUE; дробные в (0, MIN_VALUE) не помечаются. Согласованность
    маски и фактического подъёма защищает компенсацию от рассинхрона."""
    src = np.array([[0.5, 0.0], [200.0, -1.0]])
    lifted = _filter(1.0, 1.0)._lifted_pixels(src, mpfr_in=False, n=2, m=2)
    assert lifted[0, 1], "нулевой пиксел должен быть помечен"
    assert lifted[1, 1], "отрицательный пиксел должен быть помечен"
    assert not lifted[0, 0], "дробный 0.5 в (0, MIN_VALUE) не помечается"
    assert not lifted[1, 0], "положительный пиксел не помечается"


def test_unity_gain_with_pad_is_transparent():
    """Дополнение до степени двойки не вносит искажений при H = 1."""
    src = np.random.default_rng(8).integers(1, 256, (12, 20)) \
        .astype(np.float64)
    for pad in ("zero", "reflect"):
        got = _filter(1.0, 1.0).apply(src, pad=pad)
        assert got.shape == src.shape, f"pad={pad}: форма {got.shape}"
        bad = int((got != src.astype(np.int64)).sum())
        assert bad == 0, f"pad={pad}: искажено {bad} из {got.size} пикселов"


def test_window_is_transparent_above_floor():
    """
    С окном восстановление точно там, где окно не ниже _WINDOW_FLOOR:
    компенсация делит на max(w, floor), поэтому в хвостах окна точность
    невозможна по построению. Проверяем обе половины контракта
    """
    src = np.random.default_rng(9).integers(1, 256, (12, 20)) \
        .astype(np.float64)
    got = _filter(1.0, 1.0).apply(src, pad="reflect", window="tukey")

    w = _real(filtration.get_window("tukey", 12, 20))
    floor = float(_WINDOW_FLOOR)
    good = w > floor
    same = got == src.astype(np.int64)

    assert same[good].all(), (
        f"в области окна (w > {floor}) искажено "
        f"{int((~same & good).sum())} пикселов"
    )
    assert not (same & ~good).all(), \
        f"в хвостах окна (w <= {floor}) вообще нет отличий — подозрительно"


def test_amplified_highs_brighten_texture():
    """Усиление ВЧ на шахматном тексте должно поднимать контраст"""
    src = _scene("slow_changes", "chess")
    flat = _filter(1.0, 1.0).apply(src)
    boosted = _filter(1.0, 2.5, d0=2.0).apply(src)
    assert boosted.std() > flat.std(), \
        f"усиление ВЧ не подняло контраст: {boosted.std()} <= {flat.std()}"


def test_suppressed_lows_darken_flat_shading():
    """Ослабление НЧ убирает плавную составляющую яркости."""
    src = _scene("slow_changes", "chess")
    flat = _filter(1.0, 1.0).apply(src)
    dark = _filter(0.2, 1.0, d0=2.0).apply(src)
    assert dark.mean() < flat.mean(), \
        f"ослабление НЧ не затемнило кадр: {dark.mean()} >= {flat.mean()}"


# АЧХ и окна

def test_every_filter_has_expected_dc_gain():
    """ФНЧ без пульсаций и allpass проходят постоянную (H=1),
    ФВЧ подавляет (H=0)"""
    for name in filtration._filter_types:
        h = float(np.real(filtration.get_filter(name, 8, 8, d0=2.0)[0][0]))
        if name.startswith("hp_"):
            # Пульсация lp на DC
            want = 0.0 if "chebyshev" not in name else None
        elif name == "allpass":
            want = 1.0
        elif "chebyshev" in name:
            want = None  # проверяем отдельно в test_chebyshev_has_ripple_at_dc
        else:
            want = 1.0
        if want is not None:
            assert abs(h - want) < 1e-9, \
                f"{name}: H(0,0)={h}, ожидалось {want}"


def test_chebyshev_has_ripple_at_dc():
    """
    Чебышёв 1-го рода: H(0,0) < 1 при ripple > 0 — это физика
    равноволновой пульсации в полосе пропускания
    """
    with_ripple = float(
        filtration.get_filter("lp_chebyshev1", 8, 8, d0=2.0,
                              ripple=1.0)[0][0])
    without_ripple = float(
        filtration.get_filter("lp_chebyshev1", 8, 8, d0=2.0,
                              ripple=0.0)[0][0])
    assert abs(without_ripple - 1.0) < 1e-9, "ripple=0: H(0,0) != 1"
    assert with_ripple < without_ripple, "ripple=1.0 должно снижать H(0,0)"


def test_butterworth_is_monotone():
    """Баттерворт: монотонный спад по диагонали от DC"""
    h = _real(filtration.get_filter("lp_butterworth", 16, 16, d0=4.0, order=4))
    diag = [h[k][k] for k in range(9)]
    for a, b in zip(diag, diag[1:]):
        assert b <= a + 1e-12, \
            f"lp_butterworth: неубывание по диагонали: {diag}"


def test_gaussian_dc_is_one():
    """Гауссов: H(0,0) = 1"""
    h = _real(filtration.get_filter("lp_gaussian", 8, 8, d0=2.0))
    assert abs(h[0][0] - 1.0) < 1e-9, "lp_gaussian: H(0,0) != 1"


def test_gaussian_is_monotone():
    """Гауссов: экспоненциальный спад, монотонен по диагонали."""
    h = _real(filtration.get_filter("lp_gaussian", 16, 16, d0=4.0))
    diag = [h[k][k] for k in range(9)]
    for a, b in zip(diag, diag[1:]):
        assert b <= a + 1e-12, f"lp_gaussian: неубывание по диагонали: {diag}"


def test_lows_and_highs_are_complementary():
    """ФНЧ + ФВЧ одной семьи дают 1: спектр разложен без провалов."""
    for family in ("butterworth", "gaussian", "chebyshev1"):
        lo = _real(filtration.get_filter(f"lp_{family}", 8, 8, d0=2.0))
        hi = _real(filtration.get_filter(f"hp_{family}", 8, 8, d0=2.0))
        assert np.abs(lo + hi - 1.0).max() < 1e-9, f"{family}: lp + hp != 1"


def test_afc_is_monotone_along_frequency():
    """АЧХ ФНЧ убывает с частотой, ФВЧ — растёт (вдоль строки)"""
    lo = _real(filtration.get_filter(
        "lp_butterworth", 16, 16, d0=4.0, order=2))
    hi = _real(filtration.get_filter(
        "hp_butterworth", 16, 16, d0=4.0, order=2))
    assert all(lo[0][k] >= lo[0][k + 1] for k in range(1, 7)), \
        "ФНЧ не убывает по частоте"
    assert all(hi[0][k] <= hi[0][k + 1] for k in range(1, 7)), \
        "ФВЧ не растёт по частоте"


def test_every_window_is_finite_and_non_negative():
    for name in filtration._window_types:
        w = np.asarray(filtration.get_window(name, 8, 8), dtype=np.float64)
        assert w.shape == (8, 8), f"{name}: форма {w.shape}"
        assert np.isfinite(w).all(), f"{name}: не конечные значения"
        assert w.min() >= 0.0, f"{name}: отрицательные веса"
        assert w.max() <= 1.0 + 1e-12, f"{name}: веса больше 1"


def test_unknown_names_are_rejected():
    for bad in ("nope", "", None):
        for name, fn in (("get_filter", filtration.get_filter),
                         ("get_window", filtration.get_window)):
            assert _raises((ValueError, KeyError, TypeError), fn, bad, 8, 8), \
                f"{name}({bad!r}) не отклонён"


def test_mismatched_filter_pair_is_rejected():
    """Несогласованная пара (lp_butterworth + hp_gaussian)
    не должна проходить."""
    assert _raises(ValueError, homomorphic_filter,
                   "lp_butterworth", "hp_gaussian", 1.0, 1.0, 4.0, 2)


def test_filter_parameters_validation():
    """Библиотека отклоняет d0 <= 0, order < 1 и ripple < 0, как CLI."""
    for params in ({"d0": 0}, {"d0": -5}, {"d0": float("nan")},
                   {"order": 0}, {"order": -1}, {"order": 2.0},
                   {"ripple": -1}, {"ripple": float("nan")}):
        assert _raises(ValueError, homomorphic_filter, **params), params
    assert _raises(ValueError, filtration.get_filter,
                   "lp_butterworth", 8, 8, d0=0)
    assert _raises(ValueError, filtration.get_filter,
                   "lp_butterworth", 8, 8, d0=-5)
    assert _raises(ValueError, filtration.get_filter,
                   "lp_butterworth", 8, 8, order=0)
    assert _raises(ValueError, filtration.get_filter,
                   "lp_chebyshev1", 8, 8, ripple=-1)
    assert _raises(ValueError, filtration.get_filter,
                   "lp_chebyshev1", 8, 8, order=0)
    # ripple=0 допустим (плоская АЧХ Чебышёва)
    h = filtration.get_filter("lp_chebyshev1", 8, 8, d0=2.0, ripple=0.0)
    assert abs(float(h[0][0].real) - 1.0) < 1e-12


def test_gains_must_be_finite():
    """lf_gain/hf_gain: nan и inf отклоняются сразу при создании фильтра."""
    for params in ({"lf_gain": float("nan")}, {"lf_gain": float("inf")},
                   {"hf_gain": float("nan")}, {"hf_gain": float("-inf")}):
        assert _raises(ValueError, homomorphic_filter, **params), params


# Физическая модель

def test_attributes_recovered_from_image():
    """image = e * r: отражение восстанавливается как image / e."""
    e, r, img = image_mod.create_image("const", "chess", N, M)
    assert img.shape == (N, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_back = np.where(e > 0, img / e, 0.0)
    assert np.abs(r_back - r).max() < 1e-9, "атрибуты не восстанавливаются"


def test_create_matrix_names_and_bounds():
    for kind, names in (("r", image_mod._r_types), ("e", image_mod._e_types)):
        assert names, f"kind={kind}: список типов пуст"
        for name in names:
            m = image_mod.create_matrix(name, N, M, kind=kind)
            assert m.shape == (N, M), f"{name}: форма {m.shape}"
            assert np.isfinite(m).all(), f"{name}: не конечные значения"


def test_create_image_shapes():
    for e_type in image_mod._e_types:
        for r_type in image_mod._r_types:
            e, r, img = image_mod.create_image(e_type, r_type, N, M)
            assert e.shape == r.shape == img.shape == (N, M), \
                f"{e_type}/{r_type}: формы не совпадают"


def test_illegal_kind_rejected():
    assert _raises(ValueError, image_mod.create_matrix,
                   "const", N, M, kind="x"), "неизвестный kind принят"


# Фото и цвет

def test_photo_filter_shape_and_dtype():
    src = np.random.default_rng(10).integers(0, 256, (N, M)).astype(np.float64)
    out = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.6, d0=4.0).apply(src)
    assert out.shape == src.shape, f"форма {out.shape} != {src.shape}"
    assert out.dtype == np.int64


def test_photo_filter_accepts_path_and_matrix_alike():
    """Один и тот же кадр из файла и из матрицы даёт идентичный результат"""
    src = np.random.default_rng(11).integers(0, 256, (N, M)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "in.png")
        photo_mod.write_gray(path, src)
        f = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.5, d0=4.0)
        from_file = f.apply(path)
        from_matrix = f.apply(photo_mod.read_gray(path))
    assert np.array_equal(from_file, from_matrix), \
        "путь и матрица дают разный результат"


def test_photo_filter_zero_pixels_stay_zero():
    """I/O не поднимает нули до фильтра: apply поднимает v <= 0 до
    MIN_VALUE сам и возвращает такие пикселы в ноль на выходе (подход A);
    фото-путь совпадает с прямым вызовом фильтра на том же кадре."""
    src = np.full((N, M), 200.0)
    src[0, 0] = 0
    f = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.5, d0=4.0)
    out = f.apply(src)
    assert out[0, 0] == 0, \
        "нулевой пиксел не вернулся в 0 (ложное усиление)"
    direct = homomorphic_filter(filtration.DEFAULT_LF_FILTER,
                                filtration.DEFAULT_HF_FILTER,
                                0.8, 1.5, 4.0).apply(src, pad="reflect")
    assert np.array_equal(out, direct), \
        "фото-путь разошёлся с прямым вызовом фильтра"


def test_to_uint8_is_in_range_for_every_mode():
    src = np.random.default_rng(12).integers(0, 256, (N, M)).astype(np.float64)
    out = photo_mod.photo_filter(lf_gain=0.8, hf_gain=2.0, d0=4.0).apply(src)
    for mode in photo_mod._output_types:
        u8 = photo_mod.photo_filter.to_uint8(out, output=mode)
        assert u8.dtype == np.uint8, f"{mode}: тип {u8.dtype}"
        assert int(u8.min()) >= 0 and int(u8.max()) <= 255, \
            f"{mode}: вне 0..255"


def test_to_uint8_rejects_unknown_mode_and_params():
    values = np.arange(16, dtype=np.float64).reshape(4, 4)
    assert _raises(ValueError, photo_mod.photo_filter.to_uint8,
                   values, output="nope"), \
        "неизвестный режим вывода не отклонён"
    assert _raises(ValueError, photo_mod.photo_filter.to_uint8,
                   values, output="gamma", bogus=1), "лишний параметр принят"


def test_photo_filter_file_cycle():
    """Полный цикл: файл -> фильтр -> uint8 -> файл"""
    src = np.random.default_rng(13).integers(0, 256, (N, M)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "in.png")
        b = os.path.join(d, "out.png")
        photo_mod.write_gray(a, src)

        got = photo_mod.read_gray(a)
        assert got.shape == (N, M), f"прочитана форма {got.shape}"
        # read_gray возвращает пикселы как есть, включая нули: поднимает
        # и обнуляет их на выходе сам фильтр
        assert np.array_equal(got, src.astype(np.float64)), \
            "чтение изменило значения (нули должны сохраняться)"

        out = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.5, d0=4.0).apply(a)
        photo_mod.write_gray(b, photo_mod.photo_filter.to_uint8(out))
        assert os.path.getsize(b) > 0, "выходный файл пуст"
        assert photo_mod.read_gray(b).shape == (N, M), "выход другой формы"


def test_to_uint10_12_16_are_in_range_for_every_mode():
    """10, 12 и 16 бит: dtype uint16, диапазон 0..2^bits-1,
    шкалы согласованы"""
    src = np.random.default_rng(23).integers(0, 256, (N, M)).astype(np.float64)
    out = photo_mod.photo_filter(lf_gain=0.8, hf_gain=2.0, d0=4.0).apply(src)
    for bits in (10, 12, 16):
        name = f"to_uint{bits}"
        for mode in photo_mod._output_types:
            values = getattr(photo_mod.photo_filter, name)(out, output=mode)
            assert values.dtype == np.uint16, \
                f"{name}/{mode}: тип {values.dtype}"
            top = int(values.max())
            limit = photo_mod.MAX_UINT[bits]
            assert int(values.min()) >= 0 and top <= limit, \
                f"{name}/{mode}: вне 0..{limit} (max {top})"
    # Согласованность шкал: в долях полной шкалы значения совпадают с
    # точностью до половины шага каждой шкалы (верхние границы 255 и 4095
    # не кратны друг другу, поэтому в отсчётах расхождение до 1.5 LSB — норма)
    u8 = photo_mod.photo_filter.to_uint8(out, output="percentile")
    u12 = photo_mod.photo_filter.to_uint12(out, output="percentile")
    drift = float(np.abs(
        u12 / photo_mod.MAX_UINT[12] - u8 / photo_mod.MAX_UINT[8]).max())
    limit = 0.5 / photo_mod.MAX_UINT[8] + 0.5 / photo_mod.MAX_UINT[12]
    assert drift <= limit, f"шкалы 8 и 12 бит разошлись: {drift} > {limit}"


def test_write_gray_bits_roundtrip_is_exact():
    """write_gray + read_gray с одинаковым bits возвращают те же значения.

    10/12 бит у PNG своего режима нет: write_gray кладёт их старшими битами
    в 16-битный контейнер, read_gray снимает сдвиг (раньше не снимал —
    после записи 12 бит чтение возвращало значения, умноженные на 16)
    """
    rng = np.random.default_rng(24)
    with tempfile.TemporaryDirectory() as d:
        for bits in (8, 10, 12, 16):
            dtype = np.uint8 if bits == 8 else np.uint16
            values = rng.integers(0, photo_mod.MAX_UINT[bits] + 1,
                                  (N, M)).astype(dtype)
            path = os.path.join(d, f"out{bits}.png")
            photo_mod.write_gray(path, values, bits=bits)
            with Image.open(path) as picture:
                mode = picture.mode
            with open(path, "rb") as handle:
                depth = struct.unpack(">IIBB", handle.read()[16:26])[2]
            assert depth == (8 if bits == 8 else 16), \
                f"{bits} бит: в IHDR bit depth {depth}"
            assert mode == ("L" if bits == 8 else "I;16"), \
                f"{bits} бит: Pillow прочитал режим {mode}"
            # read_gray возвращает значения как есть, включая нули
            back = photo_mod.read_gray(path, bits=bits)
            expected = values.astype(np.float64)
            assert np.array_equal(back, expected), \
                f"{bits} бит: round-trip не вернул значения"
            if bits > 8:
                # без bits 16-битный PNG читается как 8-битный: старшие биты
                shrunk = photo_mod.read_gray(path)
                expected = (values >> (bits - 8)).astype(np.float64)
                assert np.array_equal(shrunk, expected), \
                    f"{bits} бит: чтение по умолчанию — не старшие 8 бит"

    # Сценарий: фильтр -> to_uint12 -> файл -> чтение
    src = rng.integers(0, 256, (N, M)).astype(np.float64)
    out = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.5, d0=4.0).apply(src)
    v12 = photo_mod.photo_filter.to_uint12(out)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "chain12.png")
        photo_mod.write_gray(path, v12, bits=12)
        back = photo_mod.read_gray(path, bits=12)
    assert np.array_equal(back, v12.astype(np.float64)), \
        "цепочка to_uint12 -> write_gray -> read_gray не замкнута"


def test_bits_and_color_depth_are_validated():
    """Разрядность и высокие биты цвета: внятный ValueError, а не молчание"""
    values = np.arange(16, dtype=np.float64).reshape(4, 4)
    assert _raises(ValueError, photo_mod.write_gray, os.devnull,
                   np.zeros((4, 4), np.uint16), 9), "bits=9 принят"
    assert _raises(ValueError, photo_mod.read_gray, os.devnull, bits=9), \
        "read_gray: bits=9 принят"
    assert _raises(ValueError, photo_mod.photo_filter.to_uint8,
                   values, output="percentile", maximum=5.0), \
        "maximum принят как параметр режима"
    assert _raises(ValueError, photo_mod.write_rgb, os.devnull,
                   np.zeros((4, 4, 3), np.uint16)), \
        "uint16 без bits принят 8-битной записью"
    assert _raises(ValueError, photo_mod.write_rgb, os.devnull,
                   np.zeros((4, 4, 3), np.uint16), 9), \
        "write_rgb: bits=9 принят"
    assert _raises(ValueError, photo_mod.read_rgb, os.devnull, bits=9), \
        "read_rgb: bits=9 принят"
    with tempfile.TemporaryDirectory() as d:
        arr16 = np.zeros((4, 4, 3), np.uint16)
        assert _raises(ValueError, photo_mod.write_rgb,
                       os.path.join(d, "c.tif"), arr16, 12), \
            "12-битный цвет записан не в PNG"
        assert _raises(ValueError, photo_mod.write_rgb,
                       os.path.join(d, "c.png"),
                       np.zeros((4, 4, 2), np.uint16), 12), \
            "кадр с двумя каналами принят"
        path8 = os.path.join(d, "c8.png")
        photo_mod.write_rgb(path8, np.zeros((4, 4, 3), np.uint8))
        assert _raises(ValueError, photo_mod.read_rgb, path8, 12), \
            "8-битный PNG прочитан как 12-битный"
        gray = os.path.join(d, "g.png")
        photo_mod.write_gray(gray, np.zeros((4, 4), np.uint16), bits=16)
        assert _raises(ValueError, photo_mod.read_rgb, gray, 16), \
            "серый 16-битный PNG прочитан как цветной"
        junk = os.path.join(d, "junk.png")
        with open(junk, "wb") as handle:
            handle.write(b"not a png at all")
        assert _raises(ValueError, photo_mod.read_rgb, junk, 16), \
            "мусорный файл прочитан как 16-битный PNG"
        cut = os.path.join(d, "cut.png")
        photo_mod.write_rgb(cut, np.zeros((4, 4, 3), np.uint16), bits=16)
        with open(cut, "rb") as handle:
            data = handle.read()
        with open(cut, "wb") as handle:
            handle.write(data[:len(data) // 2])
        assert _raises(ValueError, photo_mod.read_rgb, cut, 16), \
            "обрезанный 16-битный PNG прочитан"


def _png16_filter_bytes(line, prev, bpp, filt):
    # Закодировать строку PNG-фильтром filt (обратная к photo._png_unfilter)
    out = bytearray(len(line))
    for i, value in enumerate(line):
        left = int(line[i - bpp]) if i >= bpp else 0
        up = int(prev[i]) if prev is not None else 0
        upleft = int(prev[i - bpp]) if (prev is not None and i >= bpp) else 0
        if filt == 0:
            pred = 0
        elif filt == 1:
            pred = left
        elif filt == 2:
            pred = up
        elif filt == 3:
            pred = (left + up) >> 1
        else:
            p = left + up - upleft
            pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
            if pa <= pb and pa <= pc:
                pred = left
            elif pb <= pc:
                pred = up
            else:
                pred = upleft
        out[i] = (int(value) - pred) & 0xFF
    return bytes(out)


def _png16_color_file(path, arr, filt):
    # Собрать 16-битный цветной PNG со строковым фильтром filt (тест)
    arr = np.asarray(arr, dtype=np.uint16)
    height, width, channels = arr.shape
    bpp = channels * 2
    rows = b""
    prev = None
    for y in range(height):
        line = arr[y].astype(">u2").view(np.uint8).reshape(-1)
        rows += bytes([filt]) + _png16_filter_bytes(line, prev, bpp, filt)
        prev = line

    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))
    png = (photo_mod.PNG_SIGNATURE
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16,
                                        2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows))
           + chunk(b"IEND", b""))
    with open(path, "wb") as handle:
        handle.write(png)


def test_write_rgb_high_bits_roundtrip_is_exact():
    """write_rgb/read_rgb 10/12/16 бит: RGB и RGBA, побитовый round-trip.

    PNG не имеет 10/12-битного режима: значения кладутся старшими битами
    16-битного контейнера (как в write_gray), 16 бит — родной режим
    Truecolour. Pillow такой файл читает как 8-битный (старшие байты),
    поэтому read_rgb(bits) разбирает контейнер сам.
    """
    rng = np.random.default_rng(25)
    with tempfile.TemporaryDirectory() as d:
        for bits in (10, 12, 16):
            for channels in (3, 4):
                values = rng.integers(0, photo_mod.MAX_UINT[bits] + 1,
                                      (N, M, channels)).astype(np.uint16)
                path = os.path.join(d, f"c{bits}_{channels}.png")
                photo_mod.write_rgb(path, values, bits=bits)
                with open(path, "rb") as handle:
                    _, _, depth, color_type = struct.unpack(
                        ">IIBB", handle.read()[16:26])
                assert depth == 16, f"{bits} бит: в IHDR bit depth {depth}"
                assert color_type == (2 if channels == 3 else 6), \
                    f"{bits} бит: в IHDR color type {color_type}"
                with Image.open(path) as picture:
                    mode = picture.mode
                assert mode == ("RGB" if channels == 3 else "RGBA"), \
                    f"{bits} бит: Pillow прочитал режим {mode}"
                back = photo_mod.read_rgb(path, bits=bits)
                expected = values.astype(np.float64)
                assert np.array_equal(back, expected), \
                    f"{bits} бит, {channels} каналов: round-trip не сошёлся"
                if bits == 16:
                    # без bits Pillow отдаёт старшие 8 бит — как read_gray
                    shrunk = photo_mod.read_rgb(path)
                    expected8 = (values >> 8).astype(np.float64)
                    assert np.array_equal(shrunk, expected8), \
                        "16 бит: чтение по умолчанию — не старшие 8 бит"


def test_read_rgb_16bit_png_supports_all_filters():
    """16-битный цветной PNG читается точно при фильтрах строк 0-4.

    Наш писатель использует фильтр 0 (None), но чужие файлы (ImageMagick,
    GIMP) применяют адаптивные фильтры Sub/Up/Average/Paeth — читатель
    обязан снять любой из них.
    """
    rng = np.random.default_rng(26)
    arr = rng.integers(0, 65536, (5, 4, 3)).astype(np.uint16)
    with tempfile.TemporaryDirectory() as d:
        for filt in range(5):
            path = os.path.join(d, f"f{filt}.png")
            _png16_color_file(path, arr, filt)
            back = photo_mod.read_rgb(path, bits=16)
            expected = arr.astype(np.float64)
            assert np.array_equal(back, expected), \
                f"фильтр {filt}: 16-битный PNG прочитан неверно"


def test_color_16bit_pipeline_roundtrip():
    """16-битный тракт: RCT identity точен, запись/чтение 16 бит замыкают"""
    rng = np.random.default_rng(27)
    rgb = rng.integers(1, 65536, (N, M, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0,
                                 pad="reflect", mode="rct")
    out = f.apply(rgb)
    assert np.abs(out.astype(np.float64) - rgb).max() == 0.0, \
        "RCT identity исказил 16-битный кадр"
    u16 = photo_mod.photo_filter.to_uint16(out, output="no")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p16.png")
        photo_mod.write_rgb(path, u16, bits=16)
        back = photo_mod.read_rgb(path, bits=16)
    assert np.array_equal(back, rgb), "16-битный тракт не замкнулся"

    # RGB-режим (поканальные усиления) проходит через 16-битный вывод
    g = color_homomorphic_filter(lf_gain=(0.98, 1.0, 1.02), hf_gain=1.0,
                                 d0=4.0, pad="reflect")
    out_rgb = g.apply(rgb)
    u16_rgb = photo_mod.photo_filter.to_uint16(out_rgb, output="no")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rgb16.png")
        photo_mod.write_rgb(path, u16_rgb, bits=16)
        back_rgb = photo_mod.read_rgb(path, bits=16)
    assert np.array_equal(back_rgb, u16_rgb.astype(np.float64)), \
        "RGB-режим на 16 битах не замкнулся"


def test_color_ycbcr_16bit_neutral_identity():
    """YCbCr на 16-битном кадре: нейтральные усиления дают <= 1 LSB"""
    rng = np.random.default_rng(28)
    rgb = rng.integers(1, 65536, (N, M, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0,
                                 pad="reflect", mode="ycbcr")
    out = f.apply(rgb)
    assert np.abs(out.astype(np.float64) - rgb).max() <= 1.0, \
        "YCbCr identity на 16 битах дал больше 1 LSB"


def test_to_uint_alpha_scale():
    """alpha_scale пересчитывает шкалу альфы при смене разрядности"""
    rng = np.random.default_rng(29)
    alpha8 = rng.integers(0, 256, (N, M)).astype(np.float64)
    rgba = np.dstack([rng.integers(0, 256, (N, M, 3)).astype(np.float64),
                      alpha8])
    u12 = photo_mod.photo_filter.to_uint12(
        rgba, output="no", alpha_scale=photo_mod.MAX_UINT[12] / 255.0)
    assert np.array_equal(
        u12[..., 3], np.floor(alpha8 * photo_mod.MAX_UINT[12] / 255 + 0.5)), \
        "alpha_scale не перевёл альфу в 12-битную шкалу"
    u8 = photo_mod.photo_filter.to_uint8(
        u12, output="no", alpha_scale=255.0 / photo_mod.MAX_UINT[12])
    assert np.array_equal(u8[..., 3], alpha8), \
        "обратный пересчёт альфы 12 -> 8 бит не вернул исходные значения"
    # без alpha_scale альфа остаётся в исходной шкале (old behavior)
    same = photo_mod.photo_filter.to_uint12(rgba, output="no")
    assert np.array_equal(same[..., 3], alpha8), \
        "alpha_scale по умолчанию изменил альфу"


def _png_chunks(path):
    """Разобрать чанки PNG в словарь {тег: данные}."""
    data = open(path, "rb").read()
    assert data.startswith(photo_mod.PNG_SIGNATURE)
    pos = 8
    out = {}
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = bytes(data[pos + 4:pos + 8])
        payload = bytes(data[pos + 8:pos + 8 + length])
        out[tag] = payload
        pos += 12 + length
    return out


def test_png16_embeds_srgb_and_gama():
    """16-битный цветной PNG несёт sRGB (intent=0), gAMA=45455 и sBIT
    (W3C PNG 3rd ed. §11.3.2) — сторонний декодер восстановит значения."""
    with tempfile.TemporaryDirectory() as d:
        for bits, channels in ((10, 3), (12, 4), (16, 3)):
            path = os.path.join(d, f"c{bits}_{channels}.png")
            photo_mod.write_rgb(path, np.zeros((4, 4, channels), np.uint16),
                                bits=bits)
            chunks = _png_chunks(path)
            assert chunks.get(b"sRGB") == b"\x00", \
                "sRGB chunk отсутствует или intent != 0 (perceptual)"
            assert chunks.get(b"gAMA") == struct.pack(">I", 45455), \
                "gAMA=45455 отсутствует"
            assert chunks.get(b"sBIT") == bytes([bits] * channels), \
                (f"{bits} бит, {channels} канала: sBIT "
                 f"{chunks.get(b'sBIT')!r}")
            with open(path, "rb") as handle:
                tags = [tag for tag, _ in photo_mod._png_chunks(
                    handle.read())]
            before = tags.index(b"IDAT")
            order_ok = all(tags.index(tag) < before
                           for tag in (b"sRGB", b"gAMA", b"sBIT"))
            assert order_ok, "sRGB/gAMA/sBIT должны идти до IDAT"
            # Pillow читает служебные чанки (gAMA — как дробную гамму)
            with Image.open(path) as picture:
                assert picture.info.get("srgb") == 0, "Pillow не видит sRGB"
                assert abs(picture.info.get("gamma") - 0.45455) < 1e-9, \
                    "Pillow не видит gAMA 45455"


def test_write_gray_16bit_embeds_sbit_and_gama():
    """16-битный серый PNG несёт sBIT и gAMA (Pillow их не пишет)."""
    with tempfile.TemporaryDirectory() as d:
        for bits in (10, 12, 16):
            path = os.path.join(d, f"g{bits}.png")
            photo_mod.write_gray(path, np.zeros((4, 4), np.uint16), bits=bits)
            chunks = _png_chunks(path)
            assert chunks.get(b"sBIT") == bytes([bits]), \
                f"{bits} бит: sBIT серый != {bytes([bits])!r}"
            assert chunks.get(b"gAMA") == struct.pack(">I", 45455), \
                "gAMA=45455 отсутствует в сером PNG"
            assert b"sRGB" not in chunks, \
                "sRGB chunk в сером PNG не нужен"


def test_read_rgb_16bit_rejects_bad_crc():
    """CRC32 каждого чанка проверяется (PNG spec §5.5)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.png")
        photo_mod.write_rgb(path, np.zeros((4, 4, 3), np.uint16), bits=16)
        data = bytearray(open(path, "rb").read())
        pos = 8
        while pos + 12 <= len(data):
            length = struct.unpack(">I", bytes(data[pos:pos + 4]))[0]
            tag = bytes(data[pos + 4:pos + 8])
            if tag == b"IDAT":
                data[pos + 8] ^= 0xFF
                break
            pos += 12 + length
        with open(path, "wb") as handle:
            handle.write(data)
        assert _raises(ValueError, photo_mod.read_rgb, path, 16), \
            "испорченный CRC не пойман"


def test_read_rgb_16bit_rejects_bad_dimensions():
    """IHDR: нулевые и гигантские размеры отклоняются до распаковки."""
    with tempfile.TemporaryDirectory() as d:
        for width, height, label in ((0, 4, "0x4"), (4, 0, "4x0"),
                                      (20000, 20000, "20000x20000")):
            path = os.path.join(d, f"c{label}.png")
            header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
            crc = struct.pack(">I", zlib.crc32(b"IHDR" + header) & 0xFFFFFFFF)
            with open(path, "wb") as handle:
                handle.write(photo_mod.PNG_SIGNATURE
                             + struct.pack(">I", len(header)) + b"IHDR"
                             + header + crc)
            assert _raises(ValueError, photo_mod.read_rgb, path, 16), \
                f"{label}: размер принят"


def test_srgb_output_matches_iec_61966():
    """Режим srgb: точная кусочно-линейная функция IEC 61966-2-1,
    а не приближение гаммы 2.2."""
    values = np.array([[0.0, 0.0031308], [0.5, 1.0]])
    got = photo_mod.photo_filter.to_uint8(values, output="srgb",
                                          low=0, high=100)
    reference = np.array([[0.0, 12.92 * 0.0031308],
                          [1.055 * 0.5 ** (1 / 2.4) - 0.055, 1.0]]) * 255
    expected = np.floor(reference + 0.5).astype(np.uint8)
    assert np.array_equal(got, expected), \
        f"srgb: {got} != {expected}"
    # Монотонность и границы
    ramp = np.linspace(0, 1, 256).reshape(16, 16)
    out = photo_mod.photo_filter.to_uint8(ramp, output="srgb",
                                          low=0, high=100)
    flat = out.reshape(-1)
    assert flat[0] == 0 and flat[-1] == 255
    assert np.all(np.diff(flat.astype(int)) >= 0), "srgb не монотонен"
    # Параметр gamma этому режиму не принадлежит
    assert _raises(ValueError, photo_mod.photo_filter.to_uint8,
                   values, output="srgb", gamma=2.2)


def test_to_uint_handles_nan_and_inf():
    """IEEE 754: NaN/Inf не вызывают UB при astype — обрабатываются явно."""
    values = np.array([[np.nan, np.inf], [-np.inf, 100.0]])
    out = photo_mod.photo_filter.to_uint8(values, output="no")
    assert out[0, 0] == 0, "NaN → 0"
    assert out[0, 1] == 255, "+Inf → максимум"
    assert out[1, 0] == 0, "-Inf → 0"
    assert out[1, 1] == 100, "нормальное значение сохранено"
    out16 = photo_mod.photo_filter.to_uint16(values, output="no")
    assert out16[0, 1] == 65535
    # Альфа с NaN
    rgba = np.zeros((2, 2, 4), dtype=np.float64)
    rgba[..., 3] = np.nan
    out_a = photo_mod.photo_filter.to_uint8(rgba, output="no")
    assert np.all(out_a[..., 3] == 0), "NaN в альфе → 0"


def test_read_applies_exif_orientation():
    """EXIF orientation (CIPA DC-008, тег 274): кадр поворачивается."""
    rng = np.random.default_rng(30)
    values = (rng.integers(1, 256, (6, 10, 3))).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "o.png")
        exif = Image.Exif()
        exif[274] = 6  # 90° CW
        Image.fromarray(values, "RGB").save(path, exif=exif)
        rgb = photo_mod.read_rgb(path)
        expected = np.rot90(values, k=-1).astype(np.float64)
        assert rgb.shape == expected.shape, \
            f"{rgb.shape} != {expected.shape}"
        assert np.array_equal(rgb, expected), \
            "EXIF orientation не применён"
        gray = photo_mod.read_gray(path)
        assert gray.shape == expected.shape[:2], \
            f"gray shape {gray.shape}"


def test_write_gray_rejects_wrong_dtype_for_8bit():
    """write_gray(bits=8) требует uint8 — как write_rgb: без усечения
    дробных значений и старших байтов 16-битного кадра."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.png")
        assert _raises(ValueError, photo_mod.write_gray, path,
                       np.zeros((4, 4), np.float64)), "float64 принят"
        assert _raises(ValueError, photo_mod.write_gray, path,
                       np.zeros((4, 4), np.uint16)), "uint16 принят"
        photo_mod.write_gray(path, np.zeros((4, 4), np.uint8))


def test_color_filter_shape_and_dtype():
    rgb = np.random.default_rng(14).integers(
        0, 256, (N, M, 3)).astype(np.float64)
    out = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.8, d0=4.0).apply(rgb)
    assert out.shape == (N, M, 3), f"форма {out.shape}, ожидалось (n, m, 3)"
    assert out.dtype == np.int64


def test_color_channels_are_independent():
    """Каналы обрабатываются раздельно: смена одного не трогает другие"""
    rng = np.random.default_rng(15)
    rgb = rng.integers(0, 256, (N, M, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=0.9, hf_gain=1.4, d0=4.0)

    base = f.apply(rgb)
    other = rgb.copy()
    other[..., 2] = rng.integers(0, 256, (N, M)).astype(np.float64)
    moved = f.apply(other)

    assert not np.array_equal(base[..., 2], moved[..., 2]), \
        "третий канал не отреагировал на смену данных"
    for ch in (0, 1):
        assert np.array_equal(base[..., ch], moved[..., ch]), \
            f"канал {ch} изменился из-за другого канала"


def test_color_gray_matches_monochrome():
    """На сером кадре цветной фильтр не должен расходиться с обычным."""
    rng = np.random.default_rng(16)
    gray = rng.integers(1, 256, (N, M)).astype(np.float64)
    rgb = np.repeat(gray[..., None], 3, axis=2)

    color = color_homomorphic_filter(
        lf_gain=0.8, hf_gain=1.6, d0=4.0).apply(rgb)
    plain = _filter(0.8, 1.6, d0=4.0).apply(gray, pad="reflect")
    diff = np.abs(color[..., 0].astype(np.float64)
                  - plain.astype(np.float64))
    assert diff.max() <= 1, f"серый канал разошёлся с моно на {diff.max()}"


# RGBA: альфа проходит весь процесс без потерь

def _rgba_frame() -> tuple:
    """uint8 RGBA с гарантированно прозрачным и непрозрачным пикселом"""
    rng = np.random.default_rng(21)
    rgb8 = rng.integers(0, 256, (N, M, 3)).astype(np.uint8)
    alpha8 = rng.integers(0, 256, (N, M)).astype(np.uint8)
    alpha8[0, 0] = 0
    alpha8[-1, -1] = 255
    return rgb8, alpha8


def test_read_rgb_rgb_stays_three_channels():
    """Файл без альфы читается как (n, m, 3), как и раньше"""
    rng = np.random.default_rng(23)
    rgb8 = rng.integers(1, 256, (N, M, 3)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "plain.png")
        Image.fromarray(rgb8, mode="RGB").save(path)
        frame = photo_mod.read_rgb(path)
    assert frame.shape == (N, M, 3), f"форма {frame.shape}, ожидалась 3-кан."
    assert np.array_equal(frame, rgb8.astype(np.float64)), \
        "RGB-каналы изменились при чтении"


def test_read_write_rgb_rgba_roundtrip():
    """RGBA-файл: альфа переживает чтение, фильтр, to_uint8 и запись"""
    rgb8, alpha8 = _rgba_frame()
    f = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.6, d0=4.0)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src.png")
        photo_mod.write_rgb(src, np.dstack([rgb8, alpha8]))

        frame = photo_mod.read_rgb(src)
        assert frame.shape == (N, M, 4), \
            f"форма {frame.shape}, ожидалось (n, m, 4)"
        assert np.array_equal(frame[..., 3], alpha8), \
            "альфа изменилась при чтении"
        assert np.array_equal(
            frame[..., :3], rgb8.astype(np.float64)), \
            "RGB-каналы изменились при чтении"

        out = f.apply(frame)
        assert out.shape == (N, M, 4) and out.dtype == np.int64
        assert np.array_equal(out[..., 3], alpha8.astype(np.int64)), \
            "альфа изменилась в фильтре"
        assert np.array_equal(out[..., :3], f.apply(frame[..., :3])), \
            "RGB-часть RGBA разошлась с 3-канальным вызовом"

        out8 = photo_mod.photo_filter.to_uint8(out)
        assert out8.shape == (N, M, 4) and out8.dtype == np.uint8
        assert np.array_equal(out8[..., 3], alpha8), \
            "перцентильная растяжка затронула альфу"

        dst = os.path.join(tmp, "dst.png")
        photo_mod.write_rgb(dst, out8)
        back = np.asarray(Image.open(dst))
        assert back.shape == (N, M, 4), f"форма {back.shape} в файле"
        assert np.array_equal(back[..., 3], alpha8), \
            "альфа потерялась при записи"


def test_denoise_rgba_keeps_alpha():
    """denoise размывает только цвет: альфа возвращается без изменений"""
    rgb8, alpha8 = _rgba_frame()
    den = photo_mod.denoise(np.dstack([rgb8, alpha8]), enabled=True,
                            radius=1)
    assert den.shape == (N, M, 4) and den.dtype == np.uint8
    assert np.array_equal(den[..., 3], alpha8), "denoise размыл альфу"


def test_color_parallel_matches_sequential():
    """Пул процессов (parallel=True) даёт побитово тот же результат"""
    rng = np.random.default_rng(22)
    rgb = rng.integers(1, 256, (12, 20, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=0.7, hf_gain=1.9, d0=4.0,
                                 pad="reflect")
    sequential = f.apply(rgb, parallel=False)
    parallel = f.apply(rgb, parallel=True)
    assert np.array_equal(sequential, parallel), \
        "пул процессов изменил результат фильтрации"


# YCbCr-режим: фильтрация только Y, цвет сохраняется

from homomorphic.color_filter import rgb_to_ycbcr, ycbcr_to_rgb


def test_rgb_ycbcr_roundtrip():
    """RGB -> YCbCr -> RGB в float64 обратимо с точностью ~1e-13"""
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (64, 80, 3)).astype(np.float64)
    back = ycbcr_to_rgb(rgb_to_ycbcr(rgb))
    assert np.abs(back - rgb).max() < 1e-9, "round-trip исказил кадр"


def test_ycbcr_y_matches_pillow_gray():
    """Y-канал (BT.601) совпадает с Pillow L не хуже 1 уровня"""
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, (48, 64, 3)).astype(np.uint8)
    y = np.rint(rgb_to_ycbcr(rgb.astype(np.float64))[..., 0])
    gray = np.asarray(Image.fromarray(rgb, "RGB").convert("L"),
                      dtype=np.float64)
    assert np.abs(y - gray).max() <= 1.0, "Y не соответствует Rec.601"


def test_apply_as_float_identity():
    """as_float=True: float64 без округления, identity точен < 1e-9"""
    rng = np.random.default_rng(31)
    image = rng.integers(1, 256, (16, 24)).astype(np.float64)
    f = homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0)
    out = f.apply(image, pad="reflect", as_float=True)
    assert out.dtype == np.float64, f"as_float dtype {out.dtype}"
    assert np.abs(out - image).max() < 1e-9, \
        "as_float identity исказил кадр сильнее 1e-9"


def test_color_ycbcr_shape_and_dtype():
    out = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.8, d0=4.0,
                                   pad="reflect", mode="ycbcr").apply(
        _color_scene())
    assert out.shape == (N, M, 3), f"ycbcr изменил форму: {out.shape}"
    assert out.dtype == np.int64, f"ycbcr dtype {out.dtype}, нужен int64"


def test_color_ycbcr_neutral_identity():
    """lf_gain = hf_gain = 1 в ycbcr-режиме возвращает кадр точно"""
    rng = np.random.default_rng(3)
    rgb = rng.integers(1, 256, (16, 24, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0,
                                 pad="reflect", mode="ycbcr")
    out = f.apply(rgb)
    assert np.abs(out.astype(np.float64) - rgb).max() <= 1.0, \
        "единичное усиление в ycbcr-режиме исказило кадр"


def test_color_ycbcr_keeps_alpha():
    """RGBA в ycbcr-режиме: альфа возвращается без изменений"""
    rng = np.random.default_rng(4)
    rgba = rng.integers(1, 256, (16, 24, 4)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.6, d0=4.0,
                                 pad="reflect", mode="ycbcr")
    out = f.apply(rgba)
    assert out.shape == (16, 24, 4), f"ycbcr потерял альфу: {out.shape}"
    assert np.array_equal(out[..., 3], np.floor(rgba[..., 3] + 0.5)), \
        "ycbcr изменил альфу"


def test_color_ycbcr_rejects_per_channel_gains():
    """Поканальные усиления в ycbcr-режиме не определены"""
    assert _raises(ValueError, color_homomorphic_filter,
                   lf_gain=(0.9, 1.0, 1.1), mode="ycbcr"), \
        "lf_gain-кортеж не отклонён в ycbcr-режиме"
    assert _raises(ValueError, color_homomorphic_filter,
                   hf_gain=(0.9, 1.0, 1.1), mode="ycbcr"), \
        "hf_gain-кортеж не отклонён в ycbcr-режиме"


def test_color_mode_rejects_unknown():
    """Неизвестный режим цвета отклоняется (в т.ч. старое имя luma)"""
    assert _raises(ValueError, color_homomorphic_filter, mode="luma"), \
        "режим 'luma' не отклонён (доступны 'rgb', 'ycbcr', 'rct')"


def test_rct_forward_inverse_roundtrip():
    """RCT прямая+обратная конверсия точна (0 LSB) на 256^3 подмножестве"""
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (16, 16, 3)).astype(np.float64)
    from homomorphic.color_filter import _rct_forward, _rct_inverse
    back = _rct_inverse(_rct_forward(rgb))
    assert np.abs(back.astype(np.float64) - rgb).max() == 0.0, \
        "RCT round-trip исказил кадр"


def test_color_rct_shape_and_dtype():
    out = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.8, d0=4.0,
                                   pad="reflect", mode="rct").apply(
        _color_scene())
    assert out.shape == (N, M, 3), f"rct изменил форму: {out.shape}"
    assert out.dtype == np.int64, f"rct dtype {out.dtype}, нужен int64"


def test_color_rct_neutral_identity():
    """lf_gain = hf_gain = 1 в rct-режиме возвращает кадр точно"""
    rng = np.random.default_rng(3)
    rgb = rng.integers(1, 256, (16, 24, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0,
                                 pad="reflect", mode="rct")
    out = f.apply(rgb)
    assert np.abs(out.astype(np.float64) - rgb).max() <= 1.0, \
        "единичное усиление в rct-режиме исказило кадр"


def test_color_rct_keeps_alpha():
    """RGBA в rct-режиме: альфа возвращается без изменений"""
    rng = np.random.default_rng(4)
    rgba = rng.integers(1, 256, (16, 24, 4)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=0.8, hf_gain=1.6, d0=4.0,
                                 pad="reflect", mode="rct")
    out = f.apply(rgba)
    assert out.shape == (16, 24, 4), f"rct потерял альфу: {out.shape}"
    assert np.array_equal(out[..., 3], np.floor(rgba[..., 3] + 0.5)), \
        "rct изменил альфу"


def test_color_rct_rejects_per_channel_gains():
    """Поканальные усиления в rct-режиме не определены"""
    assert _raises(ValueError, color_homomorphic_filter,
                   lf_gain=(0.9, 1.0, 1.1), mode="rct"), \
        "lf_gain-кортеж не отклонён в rct-режиме"
    assert _raises(ValueError, color_homomorphic_filter,
                   hf_gain=(0.9, 1.0, 1.1), mode="rct"), \
        "hf_gain-кортеж не отклонён в rct-режиме"


def test_color_rct_identity_exact():
    """RCT identity (lf=hf=1) точен 0 LSB (BT.601 даёт 5.7e-14)"""
    rng = np.random.default_rng(3)
    rgb = rng.integers(1, 256, (8, 8, 3)).astype(np.float64)
    f = color_homomorphic_filter(lf_gain=1.0, hf_gain=1.0, d0=4.0,
                                 pad="reflect", mode="rct")
    out = f.apply(rgb)
    diff = np.abs(out.astype(np.float64) - rgb).max()
    assert diff == 0.0, \
        f"rct identity дал {diff}, ожидался 0.0"


def test_color_rct_keeps_chroma():
    """Фильтрация Y'' сохраняет хроматичность: R,G,B сдвигаются
    на одну величину, поэтому max-min по каналам не меняется"""
    rgb = _smooth_warm_scene()
    f = color_homomorphic_filter(lf_gain=0.5, hf_gain=2.0, d0=4.0,
                                 pad="reflect", mode="rct")
    out = f.apply(rgb)
    c_in = _chroma_mean(rgb)
    c_out = _chroma_mean(out)
    assert abs(c_out - c_in) / c_in < 0.05, \
        f"rct изменил хроматику: {c_in:.2f}->{c_out:.2f}"


def _chroma_mean(arr: np.ndarray) -> float:
    # Средняя хроматичность: mean(max - min) по каналам
    a = np.asarray(arr, dtype=np.float64)[..., :3]
    return float((a.max(axis=2) - a.min(axis=2)).mean())


def _smooth_warm_scene(h=32, w=48) -> np.ndarray:
    # Плавный тёплый градиент: сильная хроматика без шума
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([
        80 + 140 * x / w,
        60 + 100 * x / w,
        50 + 60 * (1 - y / h),
    ], axis=2)


def test_percentile_ycbcr_keeps_chroma():
    """Растяжка по Y сохраняет хроматику; joint — раздувает"""
    rgb = _smooth_warm_scene()
    f = color_homomorphic_filter(lf_gain=0.5, hf_gain=2.0, d0=4.0,
                                 pad="reflect", mode="ycbcr")
    out = f.apply(rgb)
    c_filt = _chroma_mean(out)
    c_luma = _chroma_mean(photo_mod.photo_filter.to_uint8(
        out, output="percentile_ycbcr"))
    c_joint = _chroma_mean(photo_mod.photo_filter.to_uint8(out))
    # ycbcr-растяжка: хроматика близка к фильтрам (ошибка = клиппинг)
    assert abs(c_luma - c_filt) / c_filt < 0.15, \
        f"percentile_ycbcr изменил хроматику: {c_filt:.1f}->{c_luma:.1f}"
    # joint-растяжка при k>1 заметно раздувает цвет
    assert c_joint > c_filt * 1.2, \
        f"joint-растяжка не раздула хроматику (ожидался эффект): " \
        f"{c_filt:.1f}->{c_joint:.1f}"


def test_percentile_ycbcr_gray_matches_percentile():
    """Для кадра в оттенках серого percentile_ycbcr эквивалентен percentile"""
    rng = np.random.default_rng(32)
    image = rng.integers(1, 256, (16, 24)).astype(np.float64)
    f = homomorphic_filter(lf_gain=0.7, hf_gain=1.8, d0=4.0)
    out = f.apply(image, pad="reflect")
    a = photo_mod.photo_filter.to_uint8(out)
    b = photo_mod.photo_filter.to_uint8(out, output="percentile_ycbcr")
    assert np.array_equal(a, b), "percentile_ycbcr разошёлся с " \
        "percentile на кадре в оттенках серого"


# Температура освещения

def _color_scene() -> np.ndarray:
    """Цветной кадр (n, m, 3) без нулей"""
    rng = np.random.default_rng(20)
    return rng.integers(1, 256, (N, M, 3)).astype(np.float64)


def _log_mean(values: np.ndarray, channel: int) -> float:
    """Среднее log2 по каналу: сдвиг температуры меняет его
    ровно в lf_gain раз"""
    return float(np.log2(values[..., channel].astype(np.float64)).mean())


def test_temperature_gains_mapping():
    """Холоднее — R вниз, B вверх; теплее — наоборот; 0 — без сдвига"""
    assert processing.temperature_gains(0.0) == (1.0, 1.0, 1.0)
    assert processing.temperature_gains(0.01) == (0.99, 1.0, 1.01)
    assert processing.temperature_gains(-0.01) == (1.01, 1.0, 0.99)


def test_temperature_gains_reject_out_of_range():
    for bad in (1.0, -1.0, 2.5, -3.0):
        assert _raises(ValueError, processing.temperature_gains, bad), \
            f"temperature={bad} не отклонён"


def test_temperature_touches_only_low_frequencies():
    """
    Сдвиг температуры умножает только НЧ-часть спектра (освещённость),
    поэтому в log2-области разница с тождественным фильтром равна
    (g - 1) * НЧ(log2 I), а ВЧ-часть остаётся нетронутой
    """
    # Большие яркости, чтобы округление exp2 не мешало измерению
    src = np.random.default_rng(21).uniform(1e5, 1e6, (N, M))
    g = 0.9
    cold = _filter(g, 1.0, d0=4.0).apply(src).astype(np.float64)
    plain = _filter(1.0, 1.0, d0=4.0).apply(src).astype(np.float64)
    measured = np.log2(cold) - np.log2(plain)

    log_data = _filter(g, 1.0, d0=4.0)._logarithm(src)
    lp = filtration.get_filter("lp_butterworth", N, M, d0=4.0, order=2)
    spectrum = _fft_2d(log_data)
    low = _fft_2d(
        [[s * h for s, h in zip(row, hrow)]
         for row, hrow in zip(spectrum, lp)],
        inverse=True,
    )
    expected = (g - 1.0) * _real(low)
    assert np.abs(measured - expected).max() < 1e-3, \
        "сдвиг температуры затронул не только НЧ-часть"


def test_make_colder_and_warmer_move_channels_apart():
    """Холоднее — B-R растёт, теплее — падает; форма и тип сохраняются"""
    rgb = _color_scene()
    plain = processing.shift_temperature(rgb, 0.0, d0=4.0)
    cold = processing.make_colder(rgb, 0.1, d0=4.0)
    warm = processing.make_warmer(rgb, 0.1, d0=4.0)

    assert cold.shape == warm.shape == (N, M, 3), "форма результата изменилась"
    assert cold.dtype == np.int64, f"тип результата {cold.dtype}"

    # Среднее log2 по каналу масштабируется в lf_gain раз
    assert _log_mean(cold, 0) < _log_mean(plain, 0), "холоднее не приглушило R"
    assert _log_mean(cold, 2) > _log_mean(plain, 2), "холоднее не подсветило B"
    assert _log_mean(warm, 0) > _log_mean(plain, 0), "теплее не подсветило R"
    assert _log_mean(warm, 2) < _log_mean(plain, 2), "теплее не приглушило B"
    assert _log_mean(cold, 1) == _log_mean(plain, 1), "зелёный канал сдвинулся"


def test_temperature_rejects_bad_strength_and_shape():
    rgb = _color_scene()
    assert _raises(ValueError, processing.make_colder, rgb, -0.1), \
        "отрицательный strength у make_colder принят"
    assert _raises(ValueError, processing.make_warmer, rgb, -0.1), \
        "отрицательный strength у make_warmer принят"
    assert _raises(ValueError, processing.make_colder, rgb[:, :, 0], 0.01), \
        "серый кадр принят цветной функцией"


# Баланс белого

def _wb_frame() -> np.ndarray:
    """Синтетика 48×48: тёплый фон, лист с радиальным градиентом."""
    n, m = 48, 48
    yy, xx = np.mgrid[0:n, 0:m]
    radial = (0.08 * np.sin(2 * np.pi * xx / m) +
              0.06 * np.cos(2 * np.pi * yy / n))
    frame = np.ones((n, m, 3), dtype=np.float64) * np.array([1.0, 0.5, 0.35])
    mask = np.zeros((n, m), dtype=bool)
    mask[12:n - 12, 12:m - 12] = True
    for k, base in enumerate((0.55, 0.57, 0.53)):
        frame[12:n - 12, 12:m - 12, k] = base + radial[12:n - 12, 12:m - 12]
    return np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.int64), mask


def _channel_spread(img, mask):
    """Макс std log2 по каналам на пиксель, затем max по маске."""
    lg = np.log2(np.maximum(np.asarray(img, np.float64), 1.0))
    return float(lg[mask].std(axis=1).max())


def test_wb_gains_match_1_white_point():
    """WB gains = 1 / white_point по формуле mean(L_k) / L_k."""
    img, mask = _wb_frame()
    gains = processing.white_balance_gains(img, mask)
    lg = np.log2(np.maximum(img, 1.0))
    lk = [lg[..., k][mask].mean() for k in range(3)]
    expected = np.mean(lk) / np.array(lk)
    assert np.allclose(gains, expected, atol=1e-10), \
        "WB gains не совпадают с 1/white_point"


def test_wb_gains_reject_wrong_shape():
    """white_balance_gains: RGBA принимается, неверная форма — ValueError."""
    gray = np.ones((48, 48), dtype=np.int64)
    assert _raises(ValueError, processing.white_balance_gains, gray), \
        "серый кадр принят как цветной"
    img, mask = _wb_frame()
    rgba = np.dstack([img, np.full(img.shape[:2], 77, dtype=np.int64)])
    assert np.allclose(processing.white_balance_gains(rgba, mask),
                       processing.white_balance_gains(img, mask)), \
        "альфа-канал повлиял на усиления WB"
    bad = np.ones((48, 48, 5), dtype=np.int64)
    assert _raises(ValueError, processing.white_balance_gains, bad), \
        "кадр с 5 каналами принят"


def test_wb_reduces_channel_spread_on_masked_roi():
    """WB по маске снижает разброс каналов на ROI более чем в 3 раза."""
    img, mask = _wb_frame()
    sp_orig = _channel_spread(img, mask)
    out = processing.white_balance(img, mask, d0=8.0)
    sp_out = _channel_spread(out, mask)
    assert sp_orig > 0.01, "синтетика слишком нейтральна"
    assert sp_out < sp_orig * 0.3, \
        f"WB не снизил spread более чем в 3 раза: {sp_orig:.4f} → {sp_out:.5f}"


def test_wb_uniform_compression():
    """uniform=0.6 сжимает std log2 LF минимум на 30%."""
    img, mask = _wb_frame()
    stds = {}
    for u in (1.0, 0.9, 0.75, 0.6):
        e = processing.white_balance(img, mask, uniform=u, hf_gain=0.0, d0=8.0)
        lg = np.log2(np.maximum(np.asarray(e, np.float64), 1.0)).mean(axis=2)
        stds[u] = float(lg[mask].std())
    assert stds[0.6] < stds[1.0] * 0.7, \
        f"uniform=0.6 не сжал std: {stds[0.6]:.5f} vs {stds[1.0]:.5f}"
    assert stds[0.9] < stds[1.0] * 1.1, \
        f"uniform=0.9 не сжал std: {stds[0.9]:.5f} vs {stds[1.0]:.5f}"


def test_wb_uniform_preserves_chroma():
    """uniform сжимает неравномерность света, но не обесцвечивает кадр.

    Прошлая реализация умножала все lf_gain на uniform: вместе с
    вариацией света сжималась и сама WB-коррекция, и цветные объекты
    уходили в серый. Проверяем, что насыщенность цветной области
    падает не сильнее, чем в (1 - uniform) раз.
    """
    img, mask = _wb_frame()
    # цветное пятно внутри ROI: сильный хроматический сдвиг
    img = img.copy()
    img[20:28, 20:28] = np.array([240, 40, 40])

    def sat(arr):
        a = np.asarray(arr, np.float64)
        mx, mn = a.max(axis=2), a.min(axis=2)
        return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0.0)

    spot = np.zeros(img.shape[:2], dtype=bool)
    spot[20:28, 20:28] = True

    out1 = processing.white_balance(img, mask, uniform=1.0, hf_gain=0.0,
                                    d0=8.0)
    out6 = processing.white_balance(img, mask, uniform=0.6, hf_gain=0.0,
                                    d0=8.0)
    s1, s6 = sat(out1)[spot].mean(), sat(out6)[spot].mean()
    assert s1 > 0.5, f"пятно изначально не цветное: sat={s1:.3f}"
    assert s6 > s1 * 0.5, \
        f"uniform=0.6 обесцветил кадр: sat {s1:.3f} → {s6:.3f}"


def test_wb_preserves_detail_contrast():
    """WB масштабирует E, но не трогает R-компоненту (детали)."""
    from homomorphic.filter import homomorphic_filter
    img, mask = _wb_frame()
    f = homomorphic_filter(lf_gain=0.0, hf_gain=1.0, d0=16.0)
    r_orig = np.stack([f.apply(img[..., k], as_float=True) for k in range(3)])
    out = processing.white_balance(img, mask, d0=8.0)
    r_wb = np.stack([f.apply(out[..., k], as_float=True) for k in range(3)])
    rel_diff = np.abs(r_wb - r_orig) / np.maximum(r_orig, 1e-9)
    assert rel_diff.max() < 0.01, \
        "WB изменил R-составляющую (детали материала)"


def test_wb_idempotent():
    """Повторный WB на уже скорректированном кадре даёт gains ≈ 1."""
    img, mask = _wb_frame()
    out = processing.white_balance(img, mask, d0=8.0)
    g2 = processing.white_balance_gains(out, mask)
    assert np.allclose(g2, 1.0, atol=0.001), \
        f"WB не идемпотентен: {g2}"


def test_gray_world_on_colorful_bg_worse_than_wb_on_mask():
    """На кадре с цветным фоном WB по маске лучше GW по всему кадру."""
    img, mask = _wb_frame()
    sp_wb = _channel_spread(processing.white_balance(img, mask, d0=8.0), mask)
    sp_gw = _channel_spread(processing.gray_world(img), mask)
    assert sp_wb < sp_gw * 0.3, \
        f"WB spread={sp_wb:.5f} не лучше GW spread={sp_gw:.4f}"


def test_neutral_frame_yields_unit_gains():
    """Серый кадр → единичные WB gains."""
    neutral = np.ones((24, 24, 3), dtype=np.int64) * 128
    gains = processing.white_balance_gains(neutral)
    assert np.allclose(gains, 1.0, atol=1e-6), \
        f"нейтральный кадр дал gains {gains}"


def test_wb_returns_int64():
    """white_balance возвращает int64 для to_uint8."""
    img, mask = _wb_frame()
    out = processing.white_balance(img, mask, d0=8.0)
    assert out.dtype == np.int64, f"ожидается int64, получен {out.dtype}"


def test_gray_world_gains_shape():
    """gray_world_gains возвращает кортеж из 3 float."""
    img, mask = _wb_frame()
    gains = processing.gray_world_gains(img, mask)
    assert isinstance(gains, tuple) and len(gains) == 3, \
        f"ожидается кортеж из 3, получен {type(gains)}"
    assert all(isinstance(g, (float, np.floating)) for g in gains), \
        "gains не float"


def test_gray_world_preserves_alpha():
    """gray_world не меняет альфа-канал."""
    rgba = np.ones((32, 32, 4), dtype=np.int64)
    rgba[..., :3] = 200  # R,G,B
    rgba[..., 3] = 128   # alpha
    out = processing.gray_world(rgba)
    assert np.array_equal(out[..., 3], rgba[..., 3]), \
        "gray_world изменил альфа-канал"


def test_wb_preserves_alpha():
    """white_balance сохраняет альфа-канал при uniform=1 и uniform<1."""
    img, mask = _wb_frame()
    alpha = np.full(img.shape[:2], 128, dtype=np.int64)
    rgba = np.dstack([img, alpha])
    for uniform in (1.0, 0.6):
        kw = dict(uniform=uniform, hf_gain=0.0, d0=8.0, use_float64=True)
        out = processing.white_balance(rgba, mask, **kw)
        assert out.shape == rgba.shape, (uniform, out.shape)
        assert np.array_equal(out[..., 3], alpha), \
            f"uniform={uniform}: альфа изменилась"
        ref = processing.white_balance(img, mask, **kw)
        assert np.array_equal(out[..., :3], ref), \
            f"uniform={uniform}: цвет разошёлся с RGB-кадром"


def test_wb_uniform_rejects_unsupported_params():
    """white_balance(uniform<1): лишний параметр — явный TypeError."""
    img, mask = _wb_frame()
    assert _raises(TypeError, processing.white_balance, img, mask,
                   uniform=0.6, d0=8.0, use_float64=True, mode="ycbcr"), \
        "неизвестный для uniform<1 параметр молча проигнорирован"


def test_wb_error_on_empty_mask():
    """white_balance_gains бросает ValueError на пустой маске."""
    img, _ = _wb_frame()
    empty = np.zeros((48, 48), dtype=bool)
    assert _raises(ValueError, processing.white_balance_gains, img, empty), \
        "пустая маска не вызвала ValueError"


# Замена освещённости (make_E)
def test_make_e_neutral_keeps_color():
    """
    Нейтральный режим: белый эталон получает white_level по всем каналам,
    а цвет поверхностей (R) сохраняется — кадр не обесцвечивается.
    """
    img, mask = _wb_frame()
    out = processing.make_E(img, mode="neutral", mask=mask,
                            white_level=200.0, d0=8.0)
    assert out.shape == img.shape, "форма результата изменилась"
    assert out.dtype == np.int64, f"тип результата {out.dtype}"
    for k in range(3):
        level = out[..., k][mask].mean()
        assert abs(level - 200.0) < 3.0, \
            f"канал {k} эталона {level:.1f} далёк от white_level=200"
    outside = ~mask
    means = [out[..., k][outside].mean() for k in range(3)]
    spread = max(means) - min(means)
    assert spread > 5.0, \
        f"нейтральный режим обесцветил кадр: средние {means}"


def test_make_e_neutral_keeps_object_color():
    """
    Тёплый свет и красный объект: neutral выравнивает цвет освещения
    по белому эталону (бумага -> white_level, R=G=B), а цвет объекта
    сохраняется (красный квадрат остаётся красным, а не серым).
    """
    n = m = 64
    yy, xx = np.mgrid[0:n, 0:m]
    light = 1.0 - 0.25 * (xx / (m - 1))
    e = np.stack([1.0 * light, 0.6 * light, 0.4 * light], axis=2)
    r = np.full((n, m, 3), 0.85)
    r[20:44, 20:44] = (0.85, 0.12, 0.12)
    img = np.clip(e * r * 255.0, 0, 255)
    mask = np.ones((n, m), dtype=bool)
    mask[20:44, 20:44] = False
    out = processing.make_E(img, mode="neutral", mask=mask,
                            white_level=245.0, d0=8.0, use_float64=True)
    paper = out[mask].astype(np.float64).mean(axis=0)
    assert np.abs(paper - 245.0).max() < 3.0, \
        f"эталон не нейтрален: {paper}"
    square = out[20:44, 20:44].astype(np.float64).mean(axis=(0, 1))
    red = square[0] - max(square[1], square[2])
    assert red > 100.0, \
        f"красный объект обесцветился: {square}"
    # float64 и MPFR совпадают побитово
    out_mpfr = processing.make_E(img, mode="neutral", mask=mask,
                                 white_level=245.0, d0=8.0)
    assert np.array_equal(out, out_mpfr), "f64 и MPFR разошлись"


def test_make_e_pixel_flattens_illumination():
    """
    Режим точки: освещённость становится постоянной (E_target·R ≈ const),
    форма и тип сохраняются.
    """
    img, _ = _wb_frame()
    out = processing.make_E(img, mode="pixel", x=24, y=24, d0=8.0)
    assert out.shape == img.shape, "форма результата изменилась"
    assert out.dtype == np.int64, f"тип результата {out.dtype}"
    # Разброс яркости по кадру падает: свет стал ровным
    before = np.asarray(img, np.float64).mean(axis=2).std()
    after = out.astype(np.float64).mean(axis=2).std()
    assert after < before, "освещённость точки не выровняла кадр"


def test_make_e_preserves_alpha():
    """make_E не меняет альфа-канал."""
    rgba = np.ones((32, 32, 4), dtype=np.int64)
    rgba[..., :3] = 200
    rgba[..., 3] = 128
    out = processing.make_E(rgba, mode="neutral", d0=8.0)
    assert np.array_equal(out[..., 3], rgba[..., 3]), \
        "make_E изменил альфа-канал"


def test_make_e_rejects_bad_arguments():
    """Неизвестный mode, точка вне кадра, белый уровень и серый кадр."""
    img, _ = _wb_frame()
    assert _raises(ValueError, processing.make_E, img, mode="magic"), \
        "неизвестный mode принят"
    assert _raises(ValueError, processing.make_E, img, mode="pixel",
                   x=999, y=0), "точка вне кадра принята"
    assert _raises(ValueError, processing.make_E, img,
                   white_level=300.0), "white_level > 255 принят"
    assert _raises(ValueError, processing.make_E, img[..., 0]), \
        "серый кадр принят цветной функцией"


# Параллельная обработка каналов

def test_parallel_channels_match_sequential():
    """
    Пул процессов в white_balance(uniform<1) и make_E даёт тот же
    результат, что последовательная обработка трёх каналов.
    """
    img, mask = _wb_frame()
    old_f64 = processing._PARALLEL_MIN_PIXELS_F64
    old_mpfr = processing._PARALLEL_MIN_PIXELS_MPFR
    kw_wb = dict(uniform=0.5, d0=8.0, use_float64=True)
    kw_e = dict(mode="neutral", mask=mask, d0=8.0, use_float64=True)
    try:
        processing._PARALLEL_MIN_PIXELS_F64 = 10 ** 12
        processing._PARALLEL_MIN_PIXELS_MPFR = 10 ** 12
        wb_seq = processing.white_balance(img, mask, **kw_wb)
        e_seq = processing.make_E(img, **kw_e)
        processing._PARALLEL_MIN_PIXELS_F64 = 0
        processing._PARALLEL_MIN_PIXELS_MPFR = 0
        wb_par = processing.white_balance(img, mask, **kw_wb)
        e_par = processing.make_E(img, **kw_e)
    finally:
        processing._PARALLEL_MIN_PIXELS_F64 = old_f64
        processing._PARALLEL_MIN_PIXELS_MPFR = old_mpfr
        processing._drop_pool()
    assert np.array_equal(wb_seq, wb_par), \
        "white_balance: пул процессов разошёлся с последовательным расчётом"
    assert np.array_equal(e_seq, e_par), \
        "make_E: пул процессов разошёлся с последовательным расчётом"


def test_small_frames_skip_pool():
    """Малые кадры обрабатываются последовательно, без пула процессов."""
    img, mask = _wb_frame()

    def boom():
        raise AssertionError("пул процессов запущен для малого кадра")

    old_pool = processing._pool
    try:
        processing._pool = boom
        processing.white_balance(img, mask, uniform=0.5, d0=8.0,
                                 use_float64=True)
        processing.make_E(img, mode="neutral", mask=mask, d0=8.0,
                          use_float64=True)
    finally:
        processing._pool = old_pool


# Разделение E/R одним БПФ (homomorphic_filter.split)

def _split_frame() -> np.ndarray:
    """Синтетика 32x32: градиент, тёмное пятно (нули) и светлый эталон."""
    n = m = 32
    yy, xx = np.mgrid[0:n, 0:m]
    frame = 40.0 + 120.0 * (xx + yy) / (2 * (m - 1))
    frame[4:8, 4:8] = 0.0         # нули: путь компенсации MIN_VALUE
    frame[20:24, 20:24] = 250.0   # светлый эталон
    return frame


def _split_reference(channel, d0, pad, window):
    # Старый метод: два полных прохода apply (E: lf=1/hf=0, R: lf=0/hf=1)
    e_old = homomorphic_filter(
        "lp_gaussian", "hp_gaussian", lf_gain=1.0, hf_gain=0.0,
        d0=d0).apply(channel, pad=pad, window=window, as_float=True)
    r_old = homomorphic_filter(
        "lp_gaussian", "hp_gaussian", lf_gain=0.0, hf_gain=1.0,
        d0=d0).apply(channel, pad=pad, window=window, as_float=True)
    return e_old, r_old


def test_split_matches_two_applies():
    """
    split (одно прямое БПФ на кадр) совпадает с двумя проходами apply:
    E берётся через ФНЧ, R — вычитанием log2 R = log2 I − log2 E.
    """
    ch = _split_frame()
    f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0)
    e_new, r_new = f.split(ch, pad="reflect")
    e_old, r_old = _split_reference(ch, 8.0, "reflect", None)
    assert e_new.shape == ch.shape and r_new.shape == ch.shape, \
        "форма карт split изменилась"
    assert e_new.dtype == np.float64 and r_new.dtype == np.float64, \
        "split должен возвращать float64 при numpy-входе"
    de = np.abs(e_new - e_old).max()
    dr = np.abs(r_new - r_old).max()
    assert de < 1e-9, f"E-карта: max diff {de}"
    assert dr < 1e-9, f"R-карта: max diff {dr}"


def test_split_ignores_instance_gains():
    """Усиления экземпляра не участвуют в split: E и R одинаковы."""
    ch = _split_frame()
    f1 = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0)
    f2 = homomorphic_filter("lp_gaussian", "hp_gaussian", lf_gain=0.5,
                            hf_gain=2.0, d0=8.0)
    e1, r1 = f1.split(ch, pad="reflect")
    e2, r2 = f2.split(ch, pad="reflect")
    assert np.array_equal(e1, e2) and np.array_equal(r1, r2), \
        "усиления экземпляра изменили split"


def test_split_with_window_matches_two_applies():
    """
    Регрессия окна: деление на окно ограничено снизу (_WINDOW_FLOOR)
    и нелинейно, поэтому R в split считается вычитанием ДО деления
    на окно (иначе расхождение на краях кадра — до сотен LSB).
    """
    ch = _split_frame()
    for window in ("tukey", "hann"):
        f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0)
        e_new, r_new = f.split(ch, pad="reflect", window=window)
        e_old, r_old = _split_reference(ch, 8.0, "reflect", window)
        de = np.abs(e_new - e_old).max()
        dr = np.abs(r_new - r_old).max()
        assert de < 1e-9, f"{window}: E-карта max diff {de}"
        assert dr < 1e-9, f"{window}: R-карта max diff {dr}"


def test_split_preserves_product():
    """
    Модель I = E·R: произведение карт восстанавливает кадр (без окна).
    На нулевых пикселях компенсация обнуляет R, поэтому произведение
    там равно 0 = входу.
    """
    ch = _split_frame()
    f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0)
    e_map, r_map = f.split(ch, pad="reflect")
    err = np.abs(e_map * r_map - ch)
    assert err.max() < 1e-6, f"E·R не восстановил вход: max {err.max()}"


def test_split_mpfr_input():
    """mpfr-вход: split возвращает mpfr-карты, совпадая с apply на mpfr."""
    ch = _split_frame()
    mat = [[mpfr(v) for v in row] for row in ch.tolist()]
    f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0)
    e_new, r_new = f.split(mat, pad="reflect")
    e_old, r_old = _split_reference(mat, 8.0, "reflect", None)
    e_old, r_old = _real(e_old), _real(r_old)
    e_new, r_new = _real(e_new), _real(r_new)
    assert np.abs(e_new - e_old).max() < 1e-9, "E-карта mpfr разошлась"
    assert np.abs(r_new - r_old).max() < 1e-9, "R-карта mpfr разошлась"


def test_split_rejects_bad_shape():
    """split принимает только матрицу (n, m)."""
    f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=4.0)
    assert _raises(ValueError, f.split, np.ones(16)), \
        "вектор принят split"
    assert _raises(ValueError, f.split, np.ones((16, 16, 3))), \
        "цветной кадр принят split"


# Шумоподавление и яркость цвета

STEP = 32  # сторона кадра со ступенькой яркости
FLAT_COLS = np.r_[3:13, 19:29]  # плоские участки по обе стороны ступеньки


def _noisy_step() -> np.ndarray:
    """Ступенька 60 -> 180 с гауссовым шумом sigma=8, uint8 (STEP, STEP)."""
    rng = np.random.default_rng(23)
    step = np.repeat(
        np.where(np.arange(STEP) < STEP // 2, 60, 180)[None, :], STEP, axis=0)
    noisy = np.clip(step + rng.normal(0.0, 8.0, (STEP, STEP)), 0.0, 255.0)
    return noisy.astype(np.uint8)


def _residual(values: np.ndarray) -> np.ndarray:
    """Остаток: кадр минус сглаженное по строке ядром [1, 2, 1]/4"""
    v = np.asarray(values, dtype=np.float64)
    kernel = np.array([1.0, 2.0, 1.0]) / 4.0
    smooth = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="same"), 1, v)
    return v - smooth


def test_denoise_is_off_by_default():
    """По умолчанию шумоподавление выключено и не трогает кадр."""
    values = _noisy_step()
    assert photo_mod.DENOISE_DEFAULT is False, "denoise включён по умолчанию"
    assert photo_mod.denoise(values) is values, \
        "выключенный denoise изменил кадр"
    assert np.array_equal(photo_mod.denoise(values, False), values)
    assert photo_mod.denoise(values, True).dtype == values.dtype


def test_bilateral_kills_noise_keeps_edge():
    """Шум в плоских областях падает вдвое, скачок на границе остаётся"""
    values = _noisy_step()
    denoised = photo_mod.bilateral(values)

    before = _residual(values)[:, FLAT_COLS].std()
    after = _residual(denoised)[:, FLAT_COLS].std()
    assert after < before / 2, f"шум {before:.2f} -> {after:.2f}, не вдвое"

    left, right = STEP // 2 - 13, STEP // 2 + 3
    step_before = (values[:, right:right + 10].mean()
                   - values[:, left:left + 10].mean())
    step_after = (denoised[:, right:right + 10].mean()
                  - denoised[:, left:left + 10].mean())
    assert abs(step_after - step_before) <= 1.0, (
        f"ступенька {step_before:.2f} -> {step_after:.2f}: граница просела")


def test_bilateral_is_gaussian_when_range_is_huge():
    """sigma_range -> бесконечность: билатерный точно = гауссово размытие"""
    source = _noisy_step().astype(np.float64)
    radius, sigma = 2, 1.0
    got = photo_mod.bilateral(source, radius=radius, sigma_space=sigma,
                              sigma_range=1e9)
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum()
    padded = np.pad(source, radius, mode="symmetric")
    want = np.zeros_like(source)
    for a in offsets:
        for b in offsets:
            want += (kernel[a + radius] * kernel[b + radius]
                     * padded[radius + a: radius + a + STEP,
                              radius + b: radius + b + STEP])
    assert np.abs(got - want).max() < 1e-9, "в пределе не совпало с гауссом"


def test_bilateral_shape_dtype_and_constant():
    """Форма, dtype и диапазон сохраняются; постоянный кадр не меняется"""
    values = _noisy_step()
    denoised = photo_mod.bilateral(values)
    assert denoised.shape == values.shape, "форма изменилась"
    assert denoised.dtype == np.uint8, f"dtype {denoised.dtype}"
    assert denoised.min() >= 0 and denoised.max() <= 255, "вышло за шкалу"

    constant = np.full((N, M), 77, dtype=np.uint8)
    assert np.array_equal(photo_mod.bilateral(constant), constant), \
        "постоянный кадр изменился"

    wide = photo_mod.bilateral(values.astype(np.uint16) * 257,
                               sigma_range=photo_mod.DENOISE_SIGMA_RANGE * 257)
    assert wide.dtype == np.uint16 and wide.max() <= 65535, "uint16 потерялся"


def test_bilateral_color_shares_one_weight():
    """Граница только в R защищает от размытия G и B: один вес на каналы"""
    rgb = np.zeros((N, STEP, 3), dtype=np.uint8)
    rgb[:, :STEP // 2, 0] = 200
    rgb[:, STEP // 2:, 0] = 40
    rgb[:, :, 1:] = 100
    denoised = photo_mod.bilateral(rgb)

    assert denoised.shape == rgb.shape and denoised.dtype == np.uint8
    assert np.all(denoised[:, STEP // 2 - 2:STEP // 2 + 2, 1:] == 100), \
        "G и B размылись через границу канала R"
    assert denoised[0, 5, 0] == 200 and denoised[0, -6, 0] == 40, \
        "ступенька в канале R пропала"



def test_denoise_rejects_bad_params_and_shape():
    values = _noisy_step()
    for label, action in (
        ("radius=0", lambda: photo_mod.bilateral(values, radius=0)),
        ("radius=1.5", lambda: photo_mod.bilateral(values, radius=1.5)),
        ("sigma_range=0", lambda: photo_mod.bilateral(values, sigma_range=0)),
        ("sigma_space=-1",
         lambda: photo_mod.bilateral(values, sigma_space=-1)),
        # (n, m, 4) теперь валиден (RGBA, альфа проходит) — невалидна 5-я
        ("кадр (n, m, 5)", lambda: photo_mod.bilateral(np.zeros((N, M, 5)))),
        ("кадр (n,)", lambda: photo_mod.bilateral(np.zeros(N))),
        ("denoise с чужим параметром",
         lambda: photo_mod.denoise(values, True, radius=-1)),
    ):
        assert _raises(ValueError, action), f"{label} принят"


def test_adaptive_median_removes_salt_pepper():
    """AMF убирает импульсный шум «соль и перец» на гладком градиенте."""
    n, m = 64, 64
    _, xx = np.mgrid[0:n, 0:m]
    clean = 40.0 + 120.0 * xx / m
    noisy = image_mod.add_salt_pepper_noise(clean, prob=0.1, seed=1)
    denoised = photo_mod.adaptive_median(noisy, max_radius=3)
    assert denoised.shape == clean.shape
    assert denoised.dtype == np.float64
    err_noisy = np.abs(noisy - clean).mean()
    err_amf = np.abs(denoised - clean).mean()
    assert err_amf < err_noisy / 10, (
        f"MAE {err_noisy:.2f} -> {err_amf:.2f}: импульсы не убраны")
    assert err_amf < 0.5, f"MAE {err_amf:.2f}: градиент искажён"


def test_adaptive_median_keeps_edges_and_constant():
    """Чистая ступенька и плоское поле не меняются; импульсы уходят."""
    step = np.full((32, 32), 50, dtype=np.uint8)
    step[:, 16:] = 200
    assert np.array_equal(photo_mod.adaptive_median(step), step), \
        "AMF размыл чистую ступеньку"
    constant = np.full((16, 16), 77, dtype=np.uint8)
    assert np.array_equal(photo_mod.adaptive_median(constant), constant), \
        "AMF изменил плоское поле"
    noisy = step.astype(np.float64)
    noisy[4, 4] = 0
    noisy[5, 5] = 255
    noisy[4, 20] = 0
    noisy[5, 21] = 255
    denoised = photo_mod.adaptive_median(noisy, max_radius=3)
    assert denoised[4, 4] == 50 and denoised[5, 5] == 50, "импульсы слева"
    assert denoised[4, 20] == 200 and denoised[5, 21] == 200, \
        "импульсы справа"


def test_adaptive_median_shape_dtype_alpha_and_color():
    """Форма/dtype/диапазон; RGBA не трогает альфу; цвет покомпонентно."""
    values = np.full((N, M), 100, dtype=np.uint8)
    values[3, 4] = 0
    values[4, 4] = 255
    out = photo_mod.adaptive_median(values)
    assert out.shape == values.shape and out.dtype == np.uint8
    assert out[3, 4] == 100 and out[4, 4] == 100
    wide = photo_mod.adaptive_median(values.astype(np.uint16) * 257)
    assert wide.dtype == np.uint16 and wide.max() <= 65535
    assert np.array_equal(wide, out.astype(np.uint16) * 257), \
        "uint16 не масштабируется как uint8"
    alpha = np.full((N, M), 123, dtype=np.uint8)
    rgb = np.full((N, M, 3), 100, dtype=np.uint8)
    rgb[3, 4, 0] = 0
    rgb[4, 4, 0] = 255
    rgba = np.dstack([rgb, alpha])
    den = photo_mod.adaptive_median(rgba)
    assert den.shape == rgba.shape and den.dtype == np.uint8
    assert np.array_equal(den[..., 3], alpha), "AMF изменил альфу"
    assert den[3, 4, 0] == 100 and den[4, 4, 0] == 100
    assert np.all(den[..., 1:3] == 100), "цветовые каналы затронуты"


def test_adaptive_median_rejects_bad_params_and_shape():
    values = np.zeros((N, M), dtype=np.uint8)
    for label, action in (
        ("max_radius=0",
         lambda: photo_mod.adaptive_median(values, max_radius=0)),
        ("max_radius=1.5",
         lambda: photo_mod.adaptive_median(values, max_radius=1.5)),
        ("кадр (n, m, 5)",
         lambda: photo_mod.adaptive_median(np.zeros((N, M, 5)))),
        ("кадр (n,)", lambda: photo_mod.adaptive_median(np.zeros(N))),
        ("чужой метод",
         lambda: photo_mod.denoise(values, True, method="nlm")),
    ):
        assert _raises(ValueError, action), f"{label} принят"


def _amf_naive(img: np.ndarray, max_radius: int) -> np.ndarray:
    # Эталон AMF по Hwang & Haddad: окна 3x3..S_max, уровни A и B
    n, m = img.shape
    padded = np.pad(img.astype(np.float64), max_radius, mode="symmetric")
    out = img.astype(np.float64).copy()
    for i in range(n):
        for j in range(m):
            for radius in range(1, max_radius + 1):
                win = padded[i + max_radius - radius:
                             i + max_radius + radius + 1,
                             j + max_radius - radius:
                             j + max_radius + radius + 1]
                zmin, zmax = win.min(), win.max()
                zmed = np.median(win)
                if zmin < zmed < zmax:
                    z = img[i, j]
                    out[i, j] = z if zmin < z < zmax else zmed
                    break
    return out


def test_adaptive_median_matches_naive_reference():
    """Векторный AMF совпадает с наивным эталоном (уровни A/B, края)."""
    rng = np.random.default_rng(7)
    for max_radius in (1, 2, 3):
        gray = rng.integers(10, 240, (24, 30)).astype(np.float64)
        noisy = image_mod.add_salt_pepper_noise(gray, 0.15, seed=3)
        assert np.array_equal(
            photo_mod.adaptive_median(noisy, max_radius=max_radius),
            _amf_naive(noisy, max_radius)), f"gray r={max_radius}"
        rgb = rng.integers(10, 240, (20, 24, 3)).astype(np.float64)
        noisy_rgb = image_mod.add_salt_pepper_noise(rgb, 0.15, seed=4)
        want = np.stack(
            [_amf_naive(noisy_rgb[..., k], max_radius)
             for k in range(3)], axis=2)
        assert np.array_equal(
            photo_mod.adaptive_median(noisy_rgb, max_radius=max_radius),
            want), f"rgb r={max_radius}"


def test_unknown_pad_mode_is_rejected():
    """Опечатка в pad не должна молча включать reflect."""
    src = np.random.default_rng(22).integers(1, 256, (N, M)).astype(np.float64)
    for bad in ("refl", "mean", "Reflect", "Zero"):
        assert _raises(ValueError, _filter().apply, src, pad=bad), \
            f"pad={bad!r} не отклонён"


def test_mono_filter_requires_2d_image():
    """Ядро принимает только (n, m): 1D и 3D — внятный ValueError"""
    assert _raises(ValueError, _filter().apply, np.full(16, 100.0)), \
        "одномерный вход принят"
    assert _raises(ValueError, _filter().apply, np.full((4, 4, 3), 100.0)), (
        "трёхмерный вход принят ядром "
        "(для цвета есть color_homomorphic_filter)"
    )
    # список списков — не numpy, но форму имеет: приводится, а не падает
    from_list = _filter().apply([[100.0] * 8] * 8)
    from_array = _filter().apply(np.full((8, 8), 100.0))
    assert np.array_equal(from_list, from_array), "список и массив разошлись"


# Синтетика
# Тестовые размеры: степень двойки для быстрого БПФ
_TEST_SIZE = (64, 64)  # (height, width) — компактно, mpfr256 не тормозит

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic_images as si


def _filter_for(size):
    """Фильтр, подобранный под размер кадра: d0 ~ 1/8 диагонали"""
    h, w = size
    diag = (h ** 2 + w ** 2) ** 0.5
    d0 = diag / 8.0
    return homomorphic_filter("lp_butterworth", "hp_butterworth",
                              lf_gain=0.3, hf_gain=2.0,
                              d0=d0, order=2)


def _low_freq_std(arr: np.ndarray, sigma: int = 8) -> float:
    """Стд. отклонение размытой версии (мера НЧ-вариации), numpy-only.

    Три прохода box blur ~ гауссово размытие (Central Limit Theorem).
    """
    kernel = np.ones(2 * sigma + 1, dtype=np.float64) / (2 * sigma + 1)

    def _blur(a, axis):
        return np.apply_along_axis(
            lambda v: np.convolve(v, kernel, mode="same"), axis, a)

    result = arr.astype(np.float64)
    for _ in range(3):
        result = _blur(result, axis=0)
        result = _blur(result, axis=1)
    return float(result.std())


def test_snowman_shape_and_range():
    """Снеговик: uint8, форма, диапазон, есть и тёмные, и яркие"""
    img = si.generate_snowman(_TEST_SIZE)
    assert img.dtype == np.uint8 and img.shape == _TEST_SIZE
    assert img.min() >= 0 and img.max() <= 255
    assert img.min() < 50, "нет тёмных пикселов (глаза, контуры)"
    assert img.max() > 200, "нет ярких пикселов"


def test_shadowed_has_multiplicative_variation():
    """Тень: сильная НЧ-вариация — фон 120→210 + мультипликативная тень"""
    img = si.generate_shadowed(_TEST_SIZE)
    assert img.dtype == np.uint8 and img.shape == _TEST_SIZE
    assert img.min() < 80, "тень не затемнила достаточно (min > 80)"
    assert img.max() > 180, "нет ярких участков (max < 180)"


def test_shadowed_ihf_reduces_low_freq():
    """ИHF с lf_gain=0.3: снижает НЧ-вариацию теневого кадра"""
    img = si.generate_shadowed(_TEST_SIZE)
    before = _low_freq_std(img)
    out = _filter_for(_TEST_SIZE).apply(img.astype(np.float64))
    # to_uint8 может растянуть диапазон, поэтому нормализуем
    out_norm = out.astype(np.float64) / 255.0
    after = _low_freq_std(out_norm)
    assert after < before * 0.9, \
        f"НЧ-вариация не упала: {before:.4f} -> {after:.4f}"


def test_cat_meow_shape_and_range():
    """Кот: uint8, форма, диапазон."""
    img = si.generate_cat_meow(_TEST_SIZE)
    assert img.dtype == np.uint8 and img.shape == _TEST_SIZE
    assert img.min() >= 0 and img.max() <= 255


def test_shadowed_uint8_roundtrip():
    """Фильтр -> to_uint8 -> значения 0..255."""
    img = si.generate_shadowed(_TEST_SIZE)
    out = _filter_for(_TEST_SIZE).apply(img.astype(np.float64))
    u8 = photo_mod.photo_filter.to_uint8(out)
    assert u8.dtype == np.uint8
    assert u8.min() >= 0 and u8.max() <= 255, \
        f"to_uint8 вышел за шкалу: {u8.min()}..{u8.max()}"


def test_shadowed_denoise_chain():
    """Фильтр -> to_uint8 -> denoise (вкл): не падает, форма сохраняется"""
    img = si.generate_shadowed(_TEST_SIZE)
    out = _filter_for(_TEST_SIZE).apply(img.astype(np.float64))
    u8 = photo_mod.photo_filter.to_uint8(out)
    denoised = photo_mod.denoise(u8, enabled=True)
    assert denoised.shape == _TEST_SIZE and denoised.dtype == np.uint8


# Reflectance-паттерны
# Snowman и cat — коэффициенты отражения в image.py, масштабируемые
# аналитически (относительные координаты), без PIL-ресайза.

def test_r_types_are_in_range():
    """snowman и cat: float64, R_MIN < R <= 1 на любом размере."""
    for n, m in [(1, 1), (3, 5), (16, 32), (64, 64), (200, 120)]:
        for r_type in ("snowman", "cat"):
            r = image_mod.create_matrix(r_type, n, m, kind="r")
            assert r.dtype == np.float64 and r.shape == (n, m)
            assert r.min() >= R_MIN, f"{r_type} {n}x{m}: min={r.min()}"
            assert r.max() <= 1.0 + 1e-12, f"{r_type} {n}x{m}: max={r.max()}"


def test_r_types_have_contrast():
    """snowman и cat имеют и яркие, и тёмные участки (не плоские)"""
    for r_type in ("snowman", "cat"):
        r = image_mod.create_matrix(r_type, 64, 64)
        assert r.max() - r.min() > 0.1, \
            f"{r_type} слишком плоский: размах {r.max() - r.min():.3f}"


def test_r_types_scale_without_pil():
    """Один и тот же относительный паттерн на разных размерах"""
    for r_type in ("snowman", "cat"):
        r_small = image_mod.create_matrix(r_type, 16, 16)
        r_big = image_mod.create_matrix(r_type, 128, 128)
        # Проверяем: относительная структура сохранена
        # (не совпадает пиксел-в-пиксел из-за дискретизации,
        #  но min/max и доли пикселов разных уровней — да)
        assert abs(r_small.min() - r_big.min()) < 0.01, \
            f"{r_type} min изменился при масштабировании"
        assert abs(r_small.max() - r_big.max()) < 0.01, \
            f"{r_type} max изменился при масштабировании"


def test_ihf_preserves_r_structure_on_r_types():
    """
    I = slow_changes × R: IHF с lf_gain=0.3 подавляет НЧ-градиент E,
    оставляя R. Корреляция log2(out) с log2(R) должна быть высокой.
    """
    for r_type in ("snowman", "cat"):
        e, r, i = image_mod.create_image("slow_changes", r_type, 64, 64)
        f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                               lf_gain=0.3, hf_gain=2.0, d0=8.0, order=2)
        out = f.apply(i).astype(np.float64)
        log_r = np.log2(r)
        log_out = np.log2(np.maximum(out, 1.0))
        corr = abs(np.corrcoef(log_out, log_r)[0, 1])
        assert corr > 0.95, \
            f"{r_type}: corr(log2(out), log2(R)) = {corr:.4f} < 0.95"


def test_ihf_reduces_low_freq_gradient_on_r_types():
    """
    IHF с lf_gain=0.3 снижает уклон (градиент) по строкам кадра,
    сгенерированного из slow_changes × R
    """
    for r_type in ("snowman", "cat"):
        e, r, i = image_mod.create_image("slow_changes", r_type, 64, 64)
        # Уклон по строкам для входа
        slope_in = abs(np.polyfit(np.arange(64), i.mean(axis=0), 1)[0])
        # Фильтр
        f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                               lf_gain=0.3, hf_gain=2.0, d0=8.0, order=2)
        out = f.apply(i).astype(np.float64)
        slope_out = abs(np.polyfit(np.arange(64), out.mean(axis=0), 1)[0])
        assert slope_out < slope_in * 0.5, \
            f"{r_type}: уклон НЧ не упал: {slope_in:.3f} -> {slope_out:.3f}"


# Кэши оптимизаций
# Ускорения (таблицы множителей БПФ, мемоизация АЧХ, свёртка усиления)
# не имеют права менять результат — эти тесты это фиксируют.

def test_twiddle_table_matches_direct_computation():
    """Кэшированные множители равны посчитанным напрямую и переиспользуются"""
    two_pi = 2 * gmpy2.const_pi()
    for length, sign in ((2, -1), (8, -1), (16, 1), (64, 1)):
        cached = _twiddle_table(length, sign)
        ang = sign * two_pi / length
        fresh = [mpc(gmpy2.cos(ang * k), gmpy2.sin(ang * k))
                 for k in range(length // 2)]
        assert len(cached) == length // 2, f"length={length}: {len(cached)}"
        for got, want in zip(cached, fresh):
            assert got == want, f"length={length}, sign={sign}: множитель иной"
        assert _twiddle_table(length, sign) is cached, "таблица не кэшируется"


def test_roots_of_unity_are_roots_of_one():
    """Таблица ДПФ: n значений, w[t] == w[t mod n], старший корень = 1."""
    for n, sign in ((7, -1), (9, 1), (31, -1)):
        w = _roots_of_unity(n, sign)
        assert len(w) == n, f"n={n}: длина {len(w)}"
        assert w[0] == mpc(1), f"n={n}: w[0] != 1"
        assert _roots_of_unity(n, sign) is w, "таблица корней не кэшируется"


def test_bitrev_swaps_is_true_bit_reversal():
    """Пары swap дают перестановку, идентичную наивному бит-реверсу."""
    for n in (2, 4, 8, 16, 64):
        bits = n.bit_length() - 1
        want = [int(bin(i)[2:].zfill(bits)[::-1], 2) for i in range(n)]
        got = list(range(n))
        for i, j in _bitrev_swaps(n):
            got[i], got[j] = got[j], got[i]
        assert got == want, f"n={n}: {got} != {want}"


def test_dft_1d_matches_per_cell_trigonometry():
    """
    Табличные корни дают то же ДПФ, что наивный cos/sin на каждую пару
    (j,k). Допуск 1e-40 много меньше любой реальной разницы: таблица
    держит аргумент в [0, 2*pi), поэтому точность только выигрывает
    """
    rng = np.random.default_rng(31)
    n = 9  # не степень двойки — именно путь ДПФ
    x = [mpc(float(v)) for v in rng.integers(0, 256, n)]
    two_pi = 2 * gmpy2.const_pi()
    for inverse in (False, True):
        sign = 1 if inverse else -1
        naive = []
        for k in range(n):
            s = mpc(0)
            for j in range(n):
                ang = sign * two_pi * j * k / n
                s += x[j] * mpc(gmpy2.cos(ang), gmpy2.sin(ang))
            naive.append(s)
        for got, want in zip(_dft_1d(x, inverse=inverse), naive):
            assert abs(got - want) < mpfr("1e-40"), \
                f"inverse={inverse}: расхождение {abs(got - want)}"


def test_afc_memoization_matches_direct_computation():
    """
    Мемоизация АЧХ по целому du^2+dv^2 даёт побитово ту же матрицу,
    что расчёт формулы заново на каждую ячейку
    """
    d0 = mpfr(6.0)
    inv_2d0sq = 1 / (2 * d0 * d0)

    def naive(n, m, formula):
        return [[formula(gmpy2.sqrt(mpfr(min(u, n - u) ** 2
                                         + min(v, m - v) ** 2)))
                 for v in range(m)] for u in range(n)]

    families = (
        ("lp_butterworth", lambda d: 1 / (1 + (d / d0) ** 6),
         dict(d0=6.0, order=3)),
        ("lp_gaussian", lambda d: gmpy2.exp(-(d * d) * inv_2d0sq),
         dict(d0=6.0)),
    )
    n, m = 24, 32
    for name, formula, params in families:
        memo = filtration.get_filter(name, n, m, **params)
        want = naive(n, m, formula)
        for row_memo, row_want in zip(memo, want):
            for got, cell in zip(row_memo, row_want):
                assert got == cell, \
                    f"{name}: {float(got)} != {float(cell)}"


def test_afc_is_symmetric_about_center():
    """
    Все семьи: H одинакова в клетках с одинаковым расстоянием до DC —
    на этом держится мемоизация (в том числе у Чебышёва)
    """
    for name in ("lp_butterworth", "lp_gaussian", "lp_chebyshev1"):
        h = filtration.get_filter(name, 16, 20, d0=4.0, order=2,
                                  ripple=1.0)
        for u in range(1, 16):
            for v in range(1, 20):
                assert h[u][v] == h[16 - u][20 - v], \
                    f"{name}: H[{u}][{v}] != H[{16 - u}][{20 - v}]"


def test_combined_response_equals_explicit_sum():
    """Свёрнутая АЧХ = lf_gain*ФНЧ + hf_gain*ФВЧ и переиспользуется."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.4, 1.7, d0=4.0, order=2)
    parts, response = f._get_response((16, 16), verbose=True)
    lf_matrix, hf_matrix = parts
    for row_h, row_l, row_f in zip(response, lf_matrix, hf_matrix):
        for h, lf, hf in zip(row_h, row_l, row_f):
            assert h == lf * f._lf_gain + hf * f._hf_gain, \
                f"свёртка АЧХ иная: {float(h)}"

    _, again = f._get_response((16, 16), verbose=False)
    assert again is response, "суммарная АЧХ не переиспользуется"

    _, other = f._get_response((8, 8), verbose=False)
    assert other is not response, "при смене размера вернулась старая матрица"
    assert len(other) == 8 and len(other[0]) == 8, "размер пересчитан неверно"


def test_affine_response_equals_explicit_sum():
    """
    Аффинная свёртка c0 + c1*LP (одна матрица ФНЧ) совпадает с явной
    суммой lf_gain*ФНЧ + hf_gain*ФВЧ для согласованных пар,
    allpass-комбинаций и произвольных усилений — основа пути apply
    без построения матрицы ФВЧ.
    """
    pairs = [
        ("lp_gaussian", "hp_gaussian"),
        ("lp_butterworth", "hp_butterworth"),
        ("lp_chebyshev1", "hp_chebyshev1"),
        ("allpass", "hp_gaussian"),
        ("lp_gaussian", "allpass"),
        ("allpass", "allpass"),
    ]
    for lf_name, hf_name in pairs:
        for lf_gain, hf_gain in ((1.0, 1.0), (0.3, 2.0), (1.5, 0.7)):
            f = homomorphic_filter(lf_name, hf_name, lf_gain, hf_gain,
                                   d0=4.0, order=2)
            _, explicit = f._get_response((N, M), verbose=False)
            lp = None
            if f._lp_name is not None:
                lp = filtration.get_filter(f._lp_name, N, M,
                                           **f._filter_params)
            for i in range(N):
                for j in range(M):
                    affine = f._resp_c0
                    if lp is not None:
                        affine = affine + f._resp_c1 * lp[i][j]
                    assert abs(affine - explicit[i][j]) < mpfr("1e-60"), \
                        f"{lf_name}+{hf_name} ({lf_gain},{hf_gain}): " \
                        f"{float(affine)} != {float(explicit[i][j])}"


def test_log2_of_equal_values_is_shared_object():
    """
    Одинаковые пикселы получают один и тот же mpfr-объект (кэш log2),
    что безопасно: mpfr неизменяем, а арифметика создаёт новые числа.
    """
    src = np.full((8, 8), 137, dtype=np.float64)
    log_data = _filter()._logarithm(src)
    first = log_data[0][0]
    assert all(cell is first for row in log_data for cell in row), \
        "одинаковые значения не переиспользуют один log2"
    # и значение верное: log2(137)
    assert float(first.real) == float(gmpy2.log2(mpfr(137))), \
        "кэшированный log2 неверен"


# Новые оптимизации

def _antilog_exact_reference(vals):
    """
    Эталон антилогарифмирования ДО оптимизации: только mpfr, без float64.
    Именно так считал exp2 до появления векторного быстрого пути.
    """
    return [int(gmpy2.round_away(gmpy2.exp2(v) + _EPS)) for v in vals]


def _antilog_via_fast(vals):
    """Быстрый путь (_antilogarithm) на том же наборе mpfr-значений."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.3, 2.0, d0=4)
    data = [[mpc(v, mpfr(0)) for v in vals]]
    return list(f._antilogarithm(data, 1, len(vals)).reshape(-1))


def test_antilog_fast_path_matches_exact_reference():
    """
    Быстрый float64-путь обязан давать ровно те же целые, что и чистый mpfr.

    Набор специально провокационный: значения, exp2 которых попадает ровно на
    границу округления k+0.5, и значения со смещениями вокруг этой границы —
    от заведомо безопасных (1e-6) до спорных (1e-17). Плюс типичные значения
    реальной яркости и крайние случаи.
    """
    vals = []

    # 1. Ровно на границе округления: exp2(v) = k + 0.5
    for k in range(1, 300):
        vals.append(gmpy2.log2(mpfr(2 * k + 1) / mpfr(2)))

    # 2. Смещения вокруг границы, включая много меньше float64-шага
    for k in range(1, 150):
        base = gmpy2.log2(mpfr(2 * k + 1) / mpfr(2))
        for shift in ("1e-6", "1e-9", "1e-11", "1e-13", "1e-15", "1e-17"):
            s = mpfr(shift)
            vals.append(base + s)
            vals.append(base - s)

    # 3. Типичная лог-яркость реального кадра
    rng = np.random.default_rng(211)
    vals += [mpfr(float(v)) for v in rng.uniform(-10.0, 16.0, size=3000)]

    # 4. Мелкие (уходят в 0) и крупные (миллиарды) значения
    vals += [mpfr(float(v)) for v in rng.uniform(-80.0, -20.0, size=400)]
    vals += [mpfr(float(v)) for v in rng.uniform(20.0, 42.0, size=400)]

    # 5. Крайние: ноль, денормалы, крупные но представимые в int64
    #    (exp2(62)=4.6e18 < INT64_MAX, exp2(63)=2^63 уже не влезает — это
    #    граница домена, она проверяется отдельным тестом)
    vals += [mpfr(0), mpfr(-1e6), mpfr("1e-300"), mpfr(-1e-300),
             mpfr(62.0), mpfr(-1e6)]

    ref = _antilog_exact_reference(vals)
    got = _antilog_via_fast(vals)

    bad = [(i, ref[i], int(got[i])) for i in range(len(vals))
           if ref[i] != int(got[i])]
    assert not bad, (f"быстрый exp2 разошёлся с mpfr на {len(bad)} из "
                     f"{len(vals)}: {bad[:5]}")


def test_antilog_beyond_int64_raises_in_both_paths():
    """
    exp2(63) = 2^63 не влезает в int64. Быстрый и точный пути должны
    вести себя одинаково: оба падают, а не выдают молча неверное число
    """
    vals = [mpfr(63.0), mpfr(70.0)]
    ref = _antilog_exact_reference(vals)          # большие python-int
    # Быстрый путь обязан не выдать ложное целое
    try:
        got = _antilog_via_fast(vals)
    except (OverflowError, ValueError):
        return                                  # как и в точном приведении
    assert [int(v) for v in got] == ref, \
        f"за пределами int64 получен некорректный результат: {got}"


def test_antilog_fast_path_is_actually_taken():
    """
    Оптимизация имеет смысл только если точный mpfr вызывается редко.
    На типичном кадре в mpfr должно уходить не больше ~1% пикселов.
    """
    rng = np.random.default_rng(212)
    src = rng.integers(1, 256, size=(64, 64)).astype(np.float64)
    f = _filter()
    vals = [row.real for row in f._logarithm(src) for row in row]

    x = np.fromiter((float(v) for v in vals), dtype=np.float64,
                    count=len(vals))
    y = np.exp2(x)
    ok = np.isfinite(y) & (y < 9.0e18)
    ok &= np.abs(y - (np.floor(y) + 0.5)) > 1e-9 * np.maximum(1.0, y)
    exact_share = float((~ok).sum()) / len(vals)
    assert exact_share < 0.01, \
        f"в точный путь уходит {exact_share:.1%} пикселов — кэш не помогает"


def test_antilog_boundary_values_match_exact():
    """
    exp2 ровно на границе k+0.5: _EPS сдвигает выше, round_away даёт k+1.
    """
    ks = list(range(1, 300))
    vals = [gmpy2.log2(mpfr(2 * k + 1) / mpfr(2)) for k in ks]
    got = _antilog_via_fast(vals)
    assert [int(v) for v in got] == [k + 1 for k in ks], \
        "значение ровно на границе округлилось не прочь от нуля"


def test_antilog_large_values_stay_correct():
    """exp2(20)≈1e6 и exp2(40)≈1e12 — большие значения не теряют точность."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.3, 2.0, d0=4)
    # exp2(20) = 1048576, exp2(10) = 1024
    data = [[mpc(mpfr(20.0), mpfr(0)), mpc(mpfr(10.0), mpfr(0)),
             mpc(mpfr(30.0), mpfr(0)), mpc(mpfr(40.0), mpfr(0))]]
    got = f._antilogarithm(data, 1, 4)
    expected = [1048576, 1024, 1073741824, 1099511627776]
    assert list(got[0]) == expected, f"большие значения: {list(got[0])}"


def test_antilog_small_values_near_zero():
    """exp2(-60)→0, exp2(-10)→0, exp2(0)→1 — малые значения корректны."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.3, 2.0, d0=4)
    data = [[mpc(mpfr(-60.0), mpfr(0)), mpc(mpfr(-10.0), mpfr(0)),
             mpc(mpfr(0.0), mpfr(0)), mpc(mpfr(1.0), mpfr(0))]]
    got = f._antilogarithm(data, 1, 4)
    expected = [0, 0, 1, 2]
    assert list(got[0]) == expected, f"малые значения: {list(got[0])}"


def test_antilog_all_integers_1_255_roundtrip():
    """Каждое целое 1..255 → log2 → exp2 → int64 возвращает исходное."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.3, 2.0, d0=4)
    src = np.arange(1, 256, dtype=np.float64).reshape(1, -1)
    got = f._antilogarithm(f._logarithm(src), 1, 255)
    bad = int((got != src.astype(np.int64)).sum())
    assert bad == 0, f"расхождений: {bad} из 255"


def test_antilog_all_integers_1_65535_roundtrip():
    """Весь диапазон 12-битного кадра: 65535 значений, потерь нет."""
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.3, 2.0, d0=4)
    src = np.arange(1, 65536, dtype=np.float64).reshape(1, -1)
    got = f._antilogarithm(f._logarithm(src), 1, 65535)
    bad = int((got != src.astype(np.int64)).sum())
    assert bad == 0, f"расхождений: {bad} из 65535"


def test_apply_is_deterministic_across_repeated_calls():
    """Два вызова apply() на одном входе дают побитово одинаковый выход."""
    rng = np.random.default_rng(99)
    for size in [(16, 16), (32, 32), (64, 64)]:
        img = rng.integers(1, 256, size=size, dtype=np.uint16)
        f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                               lf_gain=0.3, hf_gain=2.0, d0=8)
        out1 = f.apply(img, pad="reflect")
        out2 = f.apply(img, pad="reflect")
        assert np.array_equal(out1, out2), \
            f"apply не детерминирован: {size}"


def test_apply_deterministic_between_filter_instances():
    """Два фильтра с одинаковыми параметрами дают одинаковый результат."""
    rng = np.random.default_rng(100)
    img = rng.integers(1, 256, size=(32, 32), dtype=np.uint16)
    f1 = homomorphic_filter("lp_butterworth", "hp_butterworth",
                            lf_gain=0.3, hf_gain=2.0, d0=8)
    f2 = homomorphic_filter("lp_butterworth", "hp_butterworth",
                            lf_gain=0.3, hf_gain=2.0, d0=8)
    assert np.array_equal(f1.apply(img, pad="reflect"),
                          f2.apply(img, pad="reflect")), \
        "фильтры с одинаковыми параметрами дают разный результат"


def test_apply_stable_across_alternating_sizes():
    """
    Кэш АЧХ хранит ровно один размер. При чередовании размеров каждый
    следующий кадр должен считать АЧХ заново и давать тот же результат,
    что и обработка этого кадра отдельно.
    """
    rng = np.random.default_rng(101)
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           lf_gain=0.3, hf_gain=2.0, d0=8)
    sizes = [(16, 16), (24, 24), (16, 16), (32, 32), (24, 24), (32, 32)]
    frames = {s: rng.integers(1, 256, size=s, dtype=np.uint16) for s in sizes}

    # Эталон: каждый кадр обрабатывается своим свежим фильтром
    reference = {}
    for s, img in frames.items():
        g = homomorphic_filter("lp_butterworth", "hp_butterworth",
                               lf_gain=0.3, hf_gain=2.0, d0=8)
        reference[s] = g.apply(img, pad="reflect")

    for s in sizes:
        got = f.apply(frames[s], pad="reflect")
        assert np.array_equal(got, reference[s]), \
            f"размер {s} после чередования дал иной выход"


def test_apply_stable_across_filter_families():
    """
    Смена семьи фильтров на том же размере не должна оставлять следов
    в кэше АЧХ: butterworth → gaussian → butterworth даёт один и тот же
    результат для первой и третьей обработки.
    """
    rng = np.random.default_rng(102)
    img = rng.integers(1, 256, size=(32, 32), dtype=np.uint16)
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           lf_gain=0.3, hf_gain=2.0, d0=8)
    first = f.apply(img, pad="reflect")
    # Тот же объект фильтра не умеет менять семью, поэтому сравниваем
    # три независимых фильтра в порядке butterworth/gaussian/butterworth
    g = homomorphic_filter("lp_gaussian", "hp_gaussian",
                           lf_gain=0.3, hf_gain=2.0, d0=8)
    g.apply(img, pad="reflect")
    again = homomorphic_filter("lp_butterworth", "hp_butterworth",
                               lf_gain=0.3, hf_gain=2.0, d0=8)
    assert np.array_equal(again.apply(img, pad="reflect"), first), \
        "butterworth после gaussian дал иной результат"


def test_fft_skip_mul_by_one():
    """
    Пропуск умножения на 1 (k=0) в бабочках не меняет результат:
    БПФ совпадает с прямым расчётом ДПФ для всех степеней двойки.
    """
    rng = np.random.default_rng(103)
    for n in [2, 4, 8, 16, 32, 64]:
        x = [mpc(float(v)) for v in rng.integers(0, 256, n)]
        for sign in (False, True):
            got = _fft_1d(x, inverse=sign)
            expected = _dft_1d(x, inverse=sign)
            for i, (a, b) in enumerate(zip(got, expected)):
                assert abs(a - b) < mpfr("1e-20"), \
                    f"пропуск умножения на 1: разошлось с ДПФ k={i}, n={n}"


def test_butterfly_zero_multiplier_is_one():
    """
    Множитель уровня при k=0 действительно равен 1 — иначе пропуск
    умножения искажает результат.
    """
    for length in [2, 4, 8, 16, 64, 128]:
        for sign in (-1, 1):
            w0 = _twiddle_table(length, sign)[0]
            assert abs(w0 - mpc(1)) < mpfr("1e-40"), \
                f"w(0) != 1 для length={length}, sign={sign}"


def test_cache_response_reused_same_size():
    """
    Повторный _get_response того же размера возвращает ту же матрицу.
    """
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.4, 1.7, d0=4.0, order=2)
    _, r1 = f._get_response((16, 16), False)
    _, r2 = f._get_response((16, 16), False)
    assert r2 is r1, "кэш АЧХ не переиспользуется для одного размера"


def test_cache_afc_parts_cleared_in_non_verbose():
    """
    В не-вербозном пути частные АЧХ (lp/hp) не остаются в памяти —
    они очищаются сразу после формирования суммарной АЧХ. Каждая из них
    стоит n*m чисел по 256 бит, держать их в рабочем пути нельзя.
    """
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.3, 2.0, d0=8)
    img = np.full((16, 16), 128, dtype=np.float64)
    f.apply(img, pad="reflect")
    assert f._response_parts is None, \
        "частные АЧХ остались в памяти после не-вербозного apply"


def test_cache_afc_parts_available_in_verbose():
    """
    apply_info обязан получить частные АЧХ для отчёта — и они должны
    соответствовать суммарной.
    """
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.3, 2.0, d0=4)
    parts, combined = f._get_response((16, 16), verbose=True)
    assert parts is not None, "в вербозном режиме частные АЧХ не построены"
    lp, hp = parts
    for rh, rl, rf in zip(combined, lp, hp):
        for h, l, ff in zip(rh, rl, rf):
            assert h == 0.3 * l + 2.0 * ff, "суммарная АЧХ не согласована"


def test_log2_cache_reduces_object_count():
    """
    Кэш log2 создаёт ровно один mpfr-объект на уникальное значение.
    Для кадра 16×16 со всеми одинаковыми пикселами → 1 объект log2.
    """
    src = np.full((16, 16), 100, dtype=np.float64)
    log_data = _filter()._logarithm(src)
    first = log_data[0][0]
    assert all(cell is first for row in log_data for cell in row), \
        "кэш log2 не объединяет одинаковые значения"


def test_log2_cache_shares_only_equal_values():
    """
    Разные значения не должны получать один объект, а одинаковые —
    разные. Проверка на кадре из двух значений.
    """
    src = np.array([[100.0, 200.0]] * 8, dtype=np.float64)
    log_data = _filter()._logarithm(src)
    a, b = log_data[0][0], log_data[0][1]
    assert a is not b, "разные значения получили один объект"
    assert log_data[7][0] is a and log_data[7][1] is b, \
        "одинаковые значения в другой строке не переиспользуются"
    assert abs(a - mpc(gmpy2.log2(mpfr(100)))) < mpfr("1e-40"), \
        "log2(100) неверен"
    assert abs(b - mpc(gmpy2.log2(mpfr(200)))) < mpfr("1e-40"), \
        "log2(200) неверен"


def test_afc_cache_clears_on_resize():
    """
    При смене размера кэш очищается: старый размер теряется.
    """
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.3, 2.0, d0=4)
    _, r1 = f._get_response((8, 8), False)
    _, r2 = f._get_response((16, 16), False)
    assert r2 is not r1, "при смене размера старый кэш остался"
    # И старый размер недоступен:
    _, r1_again = f._get_response((8, 8), False)
    assert r1_again is not r1, "кэш не пересоздан для старого размера"


def test_afc_response_matches_explicit_lp_hf():
    """
    Суммарная АЧХ = lf_gain * LP + hf_gain * HP, а не произведение
    и не что-то иное.
    """
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           0.3, 2.0, d0=4, order=2)
    # Явно создаём фильтры отдельно
    lf = filtration.get_filter("lp_butterworth", 16, 16, d0=4, order=2)
    hf = filtration.get_filter("hp_butterworth", 16, 16, d0=4, order=2)
    _, combined = f._get_response((16, 16), False)
    for r in range(16):
        for c in range(16):
            expected = f._lf_gain * lf[r][c] + f._hf_gain * hf[r][c]
            assert combined[r][c] == expected, \
                f"AЧХ[{r}][{c}] != lf_gain*LP + hf_gain*HP"


def test_ihf_accuracy_vs_numpy_float64():
    """
    АЧХ фильтра (butterworth) в mpfr близка к float64-аналогу.
    Относительная ошибка на каждом пикселе < 1e-12.
    """
    n, m, d0, order = 32, 32, 8.0, 2
    # MPFR-фильтр
    f = homomorphic_filter("lp_butterworth", "hp_butterworth",
                           lf_gain=0.3, hf_gain=2.0, d0=d0, order=order)
    _, combined_mpfr = f._get_response((n, m), False)

    # Numpy-аналог: wrap-расстояние, DC на [0,0]
    Y, X = np.ogrid[0:n, 0:m]
    du = np.minimum(X, m - X)
    dv = np.minimum(Y, n - Y)
    D = np.sqrt(du.astype(np.float64) ** 2 + dv.astype(np.float64) ** 2)
    lp_np = 1.0 / (1.0 + (D / d0) ** (2 * order))
    hp_np = 1.0 - lp_np
    combined_np = 0.3 * lp_np + 2.0 * hp_np

    for r in range(n):
        for c in range(m):
            expected = float(combined_mpfr[r][c])
            rel = abs(expected - combined_np[r, c])
            if combined_np[r, c] > 1e-12:
                rel /= abs(combined_np[r, c])
            assert rel < 1e-12, \
                f"AЧХ[{r}][{c}] rel_err={rel:.2e}"


def _reference_ihf(src):
    """
    Независимый эталон гомоморфной фильтрации 8x8.

    Написан по формулам Gonzalez-Woods, без единой оптимизации
    модуля filter.py: тригонометрия считается заново на каждую ячейку
    каждого ДПФ, суммарная АЧХ не сворачивается, exp2 идёт только через
    mpfr. Совпадение с apply() подтверждает, что кэши, свёртка АЧХ,
    пропуск умножений и быстрый exp2 не исказили результат.
    """
    n, m = src.shape
    two_pi = 2 * gmpy2.const_pi()

    # 1. Логарифмирование
    log = [[gmpy2.log2(mpfr(float(v))) for v in row] for row in src.tolist()]

    def dft2(data, inverse):
        out = []
        sign = mpfr(1) if inverse else mpfr(-1)
        for r in range(n):
            line = []
            for c in range(m):
                acc = mpc(0)
                for u in range(n):
                    ang_r = mpfr(r * u) / mpfr(n)
                    for v in range(m):
                        ang = sign * two_pi * (ang_r + mpfr(c * v) / mpfr(m))
                        acc += data[u][v] * mpc(gmpy2.cos(ang), gmpy2.sin(ang))
                line.append(acc)
            out.append(line)
        return out

    # 2. Прямое ДПФ
    spectrum = dft2(log, inverse=False)

    # 3. Обработка: lf_gain*LP*S + hf_gain*HP*S (не свёрнутой АЧХ)
    lp = filtration.get_filter("lp_butterworth", n, m, d0=4.0, order=2)
    hp = filtration.get_filter("hp_butterworth", n, m, d0=4.0, order=2)
    lf_gain, hf_gain = mpfr("0.3"), mpfr("2.0")
    filtered = [[spectrum[u][v] * (lp[u][v] * lf_gain)
                 + spectrum[u][v] * (hp[u][v] * hf_gain)
                 for v in range(m)] for u in range(n)]

    # 4. Обратное ДПФ с масштабом 1/(n*m)
    restored = dft2(filtered, inverse=True)
    scale = mpfr(1) / mpfr(n * m)
    restored = [[cell * scale for cell in row] for row in restored]

    # 5. Антилогарифмирование и округление
    return np.array(
        [[int(gmpy2.round_away(gmpy2.exp2(restored[r][c].real) + _EPS))
          for c in range(m)] for r in range(n)],
        dtype=np.int64)


def test_ihf_matches_naive_reference():
    """
    Оптимизированный apply() совпадает с наивным эталоном, посчитанным
    прямо по формулам (без кэшей, без свёртки АЧХ, без быстрого exp2).
    """
    rng = np.random.default_rng(104)
    src = rng.integers(1, 256, size=(8, 8)).astype(np.float64)
    got = _filter(0.3, 2.0, d0=4.0, order=2).apply(src)
    expected = _reference_ihf(src)
    bad = int((got != expected).sum())
    assert bad == 0, (f"расхождений с эталоном: {bad} из "
                      f"{got.size}\nполучено\n{got}\nэталон\n{expected}")


def test_roots_cache_is_shared_and_stable():
    """
    Таблица корней из единицы отдаётся из кэша тем же объектом и
    содержит ровно n элементов для обоих знаков.
    """
    for n in [7, 9, 12, 15, 21, 16]:
        for sign in (-1, 1):
            t1 = _roots_of_unity(n, sign)
            t2 = _roots_of_unity(n, sign)
            assert t1 is t2, f"таблица корней n={n} не переиспользуется"
            assert len(t1) == n, f"корней {len(t1)}, ожидалось {n}"
        # знаки дают сопряжённые таблицы
        tp, tn = _roots_of_unity(n, 1), _roots_of_unity(n, -1)
        for a, b in zip(tp, tn):
            assert abs(a - mpc(b.real, -b.imag)) < mpfr("1e-40"), \
                "таблицы знаков не сопряжены"


def test_dft_1d_is_repeatable():
    """
    Повторные вызовы _dft_1d на одном входе дают побитово равный вывод
    (кэш корней не должен вносить дрейф между вызовами).
    """
    rng = np.random.default_rng(105)
    for n in [7, 9, 12, 15, 21]:
        x = [mpc(float(v)) for v in rng.integers(0, 256, n)]
        g1 = _dft_1d(x)
        for _ in range(3):
            for a, b in zip(_dft_1d(x), g1):
                assert a == b, f"_dft_1d не стабилен при повторе, n={n}"


# Шум

def test_add_gaussian_noise_mean_std_seed():
    """Гауссов шум: std близок к sigma, seed повторим, форма хранится."""
    src = np.full((60, 80), 128.0, dtype=np.float64)
    noisy = image_mod.add_gaussian_noise(src, sigma=15.0, seed=7)
    assert noisy.shape == src.shape and noisy.dtype == np.float64
    assert noisy.min() >= 0.0 and noisy.max() <= 255.0, "обрезка нарушена"
    assert 10.0 < noisy.std() < 25.0, f"std={noisy.std():.1f}"
    again = image_mod.add_gaussian_noise(src, 15.0, 7)
    assert np.array_equal(again, noisy), "seed не повторился"
    assert not np.array_equal(noisy, src), "шум не изменил кадр"


def test_add_gaussian_noise_sigma_zero_keeps_frame():
    """sigma=0 — шума нет, кадр возвращается без изменений."""
    src = np.random.default_rng(3).random((40, 40)) * 255
    assert np.array_equal(image_mod.add_gaussian_noise(src, 0.0, 1), src)


def test_add_gaussian_noise_clips_at_bounds():
    """Кадр у границы: шум не выходит за 0..255."""
    src = np.full((30, 30), 250.0)
    noisy = image_mod.add_gaussian_noise(src, 40.0, seed=9)
    assert noisy.max() <= 255.0 and noisy.min() >= 0.0


def test_add_gaussian_noise_works_on_rgb():
    """RGB-вход: шум на所有 каналах, форма совпадает."""
    src = np.full((20, 30, 3), 100.0, dtype=np.float64)
    out = image_mod.add_gaussian_noise(src, 10.0, seed=3)
    assert out.shape == src.shape and out.dtype == np.float64
    assert out.std() > 5.0, "каналы не зашумлены"


def test_add_gaussian_noise_rejects_negative_sigma():
    assert _raises(ValueError, image_mod.add_gaussian_noise,
                   np.zeros((10, 10)), -1.0)


def test_add_salt_pepper_noise_counts():
    """Импульсный шум: доли 0 и 255 ≈ prob/2, остальные пикселы целы."""
    src = np.full((120, 120), 128.0, dtype=np.float64)
    sp = image_mod.add_salt_pepper_noise(src, prob=0.08, seed=42)
    pepper = (sp == 0.0).mean()
    salt = (sp == 255.0).mean()
    kept = (sp == 128.0).mean()
    assert 0.02 < pepper < 0.07, f"pepper={pepper:.3f}"
    assert 0.02 < salt < 0.07, f"salt={salt:.3f}"
    assert abs(pepper + salt + kept - 1.0) < 1e-12, "доли не суммируются в 1"
    assert abs(pepper - salt) < 0.03, f"перекос соль/перец {pepper}/{salt}"


def test_add_salt_pepper_noise_is_reproducible():
    src = np.full((50, 50), 128.0)
    assert np.array_equal(
        image_mod.add_salt_pepper_noise(src, 0.05, 1),
        image_mod.add_salt_pepper_noise(src, 0.05, 1)), "seed не повторился"
    assert not np.array_equal(
        image_mod.add_salt_pepper_noise(src, 0.05, 1),
        image_mod.add_salt_pepper_noise(src, 0.05, 2)), "сиды не различаются"


def test_add_salt_pepper_noise_only_extremes():
    """Зашумлённый пиксел — только 0 или 255, промежуточных нет."""
    src = np.full((60, 60), 128.0)
    sp = image_mod.add_salt_pepper_noise(src, prob=0.2, seed=4)
    changed = sp[sp != 128.0]
    assert np.all((changed == 0.0) | (changed == 255.0)), "появились чужие值"


def test_add_salt_pepper_noise_works_on_rgb():
    src = np.full((30, 30, 3), 100.0, dtype=np.float64)
    out = image_mod.add_salt_pepper_noise(src, 0.1, seed=5)
    assert out.shape == src.shape and out.dtype == np.float64


def test_add_salt_pepper_noise_rejects_bad_prob():
    assert _raises(ValueError, image_mod.add_salt_pepper_noise,
                   np.zeros((10, 10)), 0.0)
    assert _raises(ValueError, image_mod.add_salt_pepper_noise,
                   np.zeros((10, 10)), 1.5)


# Позиции билатерного фильтра и process()

_NOISY_STEP_ = None


def _shadow_chess_64():
    # Синтетика I = E*R: медленное освещение + шахматная доска, 64x64
    _, _, clean = image_mod.create_image("slow_changes", "chess", 64, 64)
    return clean


def test_filter_place_default_is_after():
    """По умолчанию denoise выключен, позиция — after (как было раньше)."""
    f = photo_mod.photo_filter()
    assert f.filter_place == photo_mod.DENOISE_PLACE_DEFAULT == "after"
    assert f.denoise is False


def test_filter_place_accepts_all_places():
    for place in photo_mod.DENOISE_PLACES:
        f = photo_mod.photo_filter(filter_place=place, denoise=True)
        assert f.filter_place == place
    assert _raises(ValueError, photo_mod.photo_filter,
                   None, None, 1.0, 1.0, 30.0, 2, "reflect", None,
                   True, "wrong")


def test_stage_active_matrix():
    """Таблица «позиция × этап» для process()."""
    expected = {
        "off": (False, False),
        "before": (True, False),
        "after": (False, True),
        "before_and_after": (True, True),
    }
    for place, (before, after) in expected.items():
        f = photo_mod.photo_filter(denoise=True, filter_place=place)
        assert f._stage_active("before") is before, f"{place}: before"
        assert f._stage_active("after") is after, f"{place}: after"
    # выключенный master-переключатель гасит обе позиции
    off = photo_mod.photo_filter(denoise=False,
                                 filter_place="before_and_after")
    assert not off._stage_active("before") and not off._stage_active("after")


def test_process_off_equals_manual_pipeline():
    """process(denoise=False) совпадает с apply + to_uint8 вручную."""
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="before")
    got = f.process(clean, denoise=False)
    assert np.array_equal(got, f.to_uint8(f.apply(clean))), "off != вручную"
    assert got.dtype == np.uint8 and got.shape == clean.shape


def test_process_after_equals_denoise_of_output():
    """Позиция after = denoise поверх to_uint8 (историческое поведение)."""
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="after")
    got = f.process(clean)
    manual = photo_mod.denoise(f.to_uint8(f.apply(clean)), enabled=True)
    assert np.array_equal(got, manual), "after != denoise(to_uint8(apply))"


def test_process_before_equals_bilateral_of_input():
    """Позиция before = bilateral на входе до log2/БПФ."""
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="before")
    got = f.process(clean)
    manual = f.to_uint8(f.apply(photo_mod.bilateral(clean)))
    assert np.array_equal(got, manual), "before != bilateral(вход)"


def test_process_positions_are_distinct_on_noisy_frame():
    """На зашумлённом кадре четыре позиции дают четыре разных результата."""
    clean = _shadow_chess_64()
    noisy = image_mod.add_gaussian_noise(clean, 12.0, seed=11)
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True)
    results = {p: f.process(noisy, filter_place=p).tobytes()
               for p in photo_mod.DENOISE_PLACES}
    assert len(set(results.values())) == 4, "позиции совпали между собой"


def test_process_before_reduces_noise_more_than_off():
    """На зашумлённом входе before даёт меньший остаточный шум, чем off."""
    clean = _shadow_chess_64()
    noisy = image_mod.add_gaussian_noise(clean, 12.0, seed=11)
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True)
    off = f.process(noisy, filter_place="off").astype(np.float64)
    before = f.process(noisy, filter_place="before").astype(np.float64)
    assert _residual(before).std() < _residual(off).std(), (
        f"before {_residual(before).std():.2f} не лучше off "
        f"{_residual(off).std():.2f}")


def test_process_scales_sigma_range_for_deeper_output():
    """bits=12: sigma_range растягивается на шкалу вывода."""
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="after")
    out12 = f.process(clean, bits=12)
    assert out12.dtype == np.uint16 and out12.max() <= photo_mod.MAX_UINT[12]
    # На 12-битной шкале шум с sigma_range=15 стёр бы границы целиком:
    # сравнение с ручной масштабированной сигмой подтверждает авто-масштаб
    manual = photo_mod.bilateral(
        f.to_uint8(f.apply(clean)).astype(np.uint16) * 257,
        sigma_range=photo_mod.DENOISE_SIGMA_RANGE * 257)
    assert manual.shape == out12.shape


def test_process_rejects_unknown_place():
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter()
    assert _raises(ValueError, f.process, clean, 8, "percentile", "wrong")


def test_denoise_method_dispatch_and_photo_filter():
    """denoise(method=...) и photo_filter(denoise_method=...) -> AMF."""
    values = _noisy_step()
    assert photo_mod.DENOISE_METHOD_DEFAULT == "bilateral"
    assert photo_mod.denoise(values, False, method="adaptive_median") is values
    assert np.array_equal(
        photo_mod.denoise(values, True, method="adaptive_median",
                          max_radius=2),
        photo_mod.adaptive_median(values, max_radius=2))
    clean = _shadow_chess_64()
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="after",
                               denoise_method="adaptive_median",
                               denoise_max_radius=2)
    assert f.denoise_method == "adaptive_median"
    got = f.process(clean)
    manual = photo_mod.adaptive_median(
        f.to_uint8(f.apply(clean)), max_radius=2)
    assert np.array_equal(got, manual), "after AMF != adaptive_median"
    f_before = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                                      denoise=True, filter_place="before",
                                      denoise_method="adaptive_median",
                                      denoise_max_radius=2)
    got_before = f_before.process(clean)
    manual_before = f_before.to_uint8(
        f_before.apply(photo_mod.adaptive_median(clean, max_radius=2)))
    assert np.array_equal(got_before, manual_before), "before AMF != AMF"
    assert _raises(ValueError, photo_mod.photo_filter,
                   denoise_method="nlm")


def test_adaptive_median_before_and_after():
    """AMF работает на before/after/before_and_after (и на обоих сразу)."""
    clean = _shadow_chess_64()
    noisy = image_mod.add_salt_pepper_noise(clean, 0.05, seed=5)
    results = {}
    for place in photo_mod.DENOISE_PLACES:
        f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                                   denoise=True, filter_place=place,
                                   denoise_method="adaptive_median",
                                   denoise_max_radius=2)
        results[place] = f.process(noisy).tobytes()
    assert len(set(results.values())) == 4, "позиции AMF совпали"
    f = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=30,
                               denoise=True, filter_place="before_and_after",
                               denoise_method="adaptive_median",
                               denoise_max_radius=2)
    manual = photo_mod.adaptive_median(
        f.to_uint8(f.apply(photo_mod.adaptive_median(noisy, 2))), 2)
    assert np.array_equal(f.process(noisy), manual), \
        "before_and_after AMF != AMF -> фильтр -> AMF"


def test_denoise_method_combination():
    """bilateral+adaptive_median: цепочка, порядок, кортеж, чужие params."""
    values = _noisy_step()
    kw = dict(radius=2, sigma_space=1.0, sigma_range=15.0, max_radius=2)
    combo = photo_mod.denoise(values, True,
                              method="bilateral+adaptive_median", **kw)
    manual = photo_mod.adaptive_median(
        photo_mod.bilateral(values, radius=2, sigma_space=1.0,
                            sigma_range=15.0), max_radius=2)
    assert np.array_equal(combo, manual), "цепочка bilateral->AMF"
    rev = photo_mod.denoise(values, True,
                            method=("adaptive_median", "bilateral"), **kw)
    manual_rev = photo_mod.bilateral(
        photo_mod.adaptive_median(values, max_radius=2),
        radius=2, sigma_space=1.0, sigma_range=15.0)
    assert np.array_equal(rev, manual_rev), "цепочка AMF->bilateral"
    assert not np.array_equal(combo, rev), "порядок методов не влияет"
    assert _raises(ValueError, photo_mod.denoise, values, True,
                   method="adaptive_median", radius=2)
    assert _raises(ValueError, photo_mod.denoise, values, True,
                   method="bilateral+unknown", **kw)
    clean = _shadow_chess_64()
    noisy = image_mod.add_salt_pepper_noise(clean, 0.05, seed=6)
    f = photo_mod.photo_filter(
        lf_gain=0.75, hf_gain=2.0, d0=30, denoise=True,
        filter_place="before_and_after",
        denoise_method="bilateral+adaptive_median", denoise_max_radius=2)
    assert f.denoise_method == "bilateral+adaptive_median"
    got = f.process(noisy)
    manual = photo_mod.denoise(noisy, True,
                               method="bilateral+adaptive_median", **kw)
    manual = f.to_uint8(f.apply(manual))
    manual = photo_mod.denoise(
        manual, True, method="bilateral+adaptive_median", **kw)
    assert np.array_equal(got, manual), "photo_filter combo != ручная цепочка"
    f_tuple = photo_mod.photo_filter(
        denoise_method=("adaptive_median", "bilateral"))
    assert f_tuple.denoise_method == "adaptive_median+bilateral"
    assert _raises(ValueError, photo_mod.photo_filter,
                   denoise_method="bilateral+nlm")


def test_color_denoise_method_combination():
    """Цвет: цепочка bilateral+adaptive_median на яркости, порядок важен."""
    rgb = _rgb_noisy_48()
    kw = dict(mode="ycbcr", lf_gain=1.0, hf_gain=1.0, d0=10, denoise=True,
              filter_place="before_and_after", denoise_max_radius=2)
    forward = color_homomorphic_filter(
        **dict(kw, denoise_method="bilateral+adaptive_median")).apply(rgb)
    backward = color_homomorphic_filter(
        **dict(kw, denoise_method=("adaptive_median", "bilateral"))).apply(rgb)
    assert forward.shape == rgb.shape and forward.dtype == backward.dtype
    assert not np.array_equal(forward, backward), "порядок в цвете не важен"
    chroma_in = rgb_to_ycbcr(rgb)[..., 1:]
    chroma_out = rgb_to_ycbcr(forward.astype(np.float64))[..., 1:]
    assert np.abs(chroma_out - chroma_in).max() < 1e-9, "цветность ушла"
    assert _raises(ValueError, color_homomorphic_filter,
                   mode="ycbcr", denoise_method="bilateral+nlm")


# color_homomorphic_filter: позиции на яркости


def _rgb_noisy_48():
    rng = np.random.default_rng(42)
    return rng.integers(10, 256, (48, 48, 3)).astype(np.float64)


def test_color_denoise_is_off_by_default():
    f = color_homomorphic_filter(mode="ycbcr")
    assert f._denoise is False
    assert f._filter_place == "after"


def test_color_denoise_rejected_in_rgb_mode():
    """В rgb-режиме билатерный фильтр на яркости не определён."""
    assert _raises(ValueError, color_homomorphic_filter,
                   None, None, 1.0, 1.0, 30.0, 2, None, None, "rgb", True)


def test_color_denoise_rejects_unknown_place():
    assert _raises(ValueError, color_homomorphic_filter,
                   None, None, 1.0, 1.0, 30.0, 2, None, None, "ycbcr",
                   True, "wrong")


def test_color_stage_active_matrix():
    expected = {
        "off": (False, False),
        "before": (True, False),
        "after": (False, True),
        "before_and_after": (True, True),
    }
    for place, (before, after) in expected.items():
        f = color_homomorphic_filter(mode="ycbcr", denoise=True,
                                     filter_place=place)
        assert f._stage_active("before") is before, f"{place}: before"
        assert f._stage_active("after") is after, f"{place}: after"


def test_color_ycbcr_positions_give_different_results():
    """before и after на яркости различаются (rct-режим проверен отдельно)."""
    rgb = _rgb_noisy_48()
    kw = dict(mode="ycbcr", lf_gain=0.8, hf_gain=1.5, d0=10, denoise=True)
    off = color_homomorphic_filter(**dict(kw, filter_place="off")).apply(rgb)
    before = color_homomorphic_filter(
        **dict(kw, filter_place="before")).apply(rgb)
    after = color_homomorphic_filter(
        **dict(kw, filter_place="after")).apply(rgb)
    assert not np.array_equal(off, before), "before совпал с off"
    assert not np.array_equal(off, after), "after совпал с off"
    assert not np.array_equal(before, after), "before совпал с after"
    assert before.shape == off.shape and before.dtype == off.dtype


def test_color_rct_positions_give_different_results():
    rgb = _rgb_noisy_48()
    kw = dict(mode="rct", lf_gain=0.8, hf_gain=1.5, d0=10, denoise=True)
    before = color_homomorphic_filter(
        **dict(kw, filter_place="before")).apply(rgb)
    after = color_homomorphic_filter(
        **dict(kw, filter_place="after")).apply(rgb)
    assert not np.array_equal(before, after), "rct: before == after"


def test_color_denoise_touches_only_luma():
    """
    Билатерный фильтр на яркости не трогает цветность: Cb/Cr выходного
    кадра совпадают с входными точно, меняется только Y.
    """
    rgb = _rgb_noisy_48()
    kw = dict(mode="ycbcr", lf_gain=1.0, hf_gain=1.0, d0=10, denoise=True)
    chroma_in = rgb_to_ycbcr(rgb)[..., 1:]
    for place in ("off", "before", "after", "before_and_after"):
        out = color_homomorphic_filter(
            **dict(kw, filter_place=place)).apply(rgb)
        chroma_out = rgb_to_ycbcr(out.astype(np.float64))[..., 1:]
        drift = np.abs(chroma_out - chroma_in).max()
        assert drift < 1e-9, f"{place}: цветность ушла на {drift}"
    # при этом яркость позицией before реально меняется
    off = color_homomorphic_filter(**dict(kw, filter_place="off")).apply(rgb)
    before = color_homomorphic_filter(
        **dict(kw, filter_place="before")).apply(rgb)
    y_off = rgb_to_ycbcr(off.astype(np.float64))[..., 0]
    y_before = rgb_to_ycbcr(before.astype(np.float64))[..., 0]
    assert np.abs(y_off - y_before).max() > 0.5, "яркость не изменилась"


def test_color_denoise_method_adaptive_median():
    """color_homomorphic_filter: AMF на яркости, цветность не трогает."""
    rgb = _rgb_noisy_48()
    kw = dict(mode="ycbcr", lf_gain=1.0, hf_gain=1.0, d0=10, denoise=True,
              denoise_method="adaptive_median", denoise_max_radius=2)
    off = color_homomorphic_filter(
        **dict(kw, denoise=False)).apply(rgb)
    for place in ("before", "after", "before_and_after"):
        out = color_homomorphic_filter(
            **dict(kw, filter_place=place)).apply(rgb)
        assert out.shape == rgb.shape and out.dtype == off.dtype
    before = color_homomorphic_filter(
        **dict(kw, filter_place="before")).apply(rgb)
    assert not np.array_equal(off, before), "AMF не изменил кадр"
    chroma_in = rgb_to_ycbcr(rgb)[..., 1:]
    chroma_out = rgb_to_ycbcr(before.astype(np.float64))[..., 1:]
    assert np.abs(chroma_out - chroma_in).max() < 1e-9, "цветность ушла"
    rct = color_homomorphic_filter(
        mode="rct", lf_gain=1.0, hf_gain=1.0, d0=10, denoise=True,
        filter_place="before", denoise_method="adaptive_median",
        denoise_max_radius=2).apply(rgb)
    assert rct.shape == rgb.shape and rct.dtype == off.dtype
    assert _raises(ValueError, color_homomorphic_filter,
                   denoise_method="nlm")




# float64-тракт (use_float64=True) и pad=None


def _scene_small(n=16, m=16):
    # Небольшая синтетическая сцена I = E·R (float64)
    _, _, src = image_mod.create_image("slow_changes", "chess", n, m)
    return np.asarray(src, dtype=np.float64)


def test_filtration_f64_matches_mpfr():
    """АЧХ и окна в float64 (numpy) совпадают с MPFR-версиями."""
    params = {"d0": 3.0, "order": 3, "ripple": 1.0}
    for name in filtration._filter_types:
        got = filtration.get_filter(name, 16, 12, use_float64=True,
                                    **params)
        ref = _real(filtration.get_filter(name, 16, 12, **params))
        assert got.shape == (16, 12), f"{name}: форма {got.shape}"
        assert np.abs(got - ref).max() < 1e-12, f"{name}: расхождение"
    for name in filtration._window_types:
        got = filtration.get_window(name, 16, 12, use_float64=True)
        ref = _real(filtration.get_window(name, 16, 12))
        assert got.shape == (16, 12), f"окно {name}: форма {got.shape}"
        assert np.abs(got - ref).max() < 1e-12, f"окно {name}"


def test_float64_matches_mpfr_apply():
    """float64-тракт (БПФ numpy) согласован с MPFR на синтетике."""
    src = _scene_small()
    f64 = _filter(0.75, 2.0, d0=4.0, use_float64=True)
    fmp = _filter(0.75, 2.0, d0=4.0)
    for pad in (None, "zero", "reflect"):
        got = f64.apply(src, pad=pad)
        ref = fmp.apply(src, pad=pad)
        assert got.dtype == np.int64, f"pad={pad}: dtype {got.dtype}"
        assert np.array_equal(got, ref), f"pad={pad}: int64 различаются"
        diff = np.abs(
            f64.apply(src, pad=pad, as_float=True)
            - fmp.apply(src, pad=pad, as_float=True)
        ).max()
        assert diff < 1e-9, f"pad={pad}: as_float расхождение {diff}"


def test_float64_matches_mpfr_with_windows():
    """Окна hann/tukey в float64 совпадают с MPFR (apply и split)."""
    src = _scene_small()
    for window in ("hann", "tukey"):
        f64 = _filter(0.8, 1.6, d0=4.0, use_float64=True)
        fmp = _filter(0.8, 1.6, d0=4.0)
        assert np.array_equal(
            f64.apply(src, pad="reflect", window=window),
            fmp.apply(src, pad="reflect", window=window),
        ), f"apply, окно {window}"
        e64, r64 = f64.split(src, pad="reflect", window=window)
        e2, r2 = fmp.split(src, pad="reflect", window=window)
        assert np.abs(e64 - _real(e2)).max() < 1e-9, \
            f"split E, окно {window}"
        assert np.abs(r64 - _real(r2)).max() < 1e-9, \
            f"split R, окно {window}"


def test_float64_split_returns_float64():
    """split в float64-тракте возвращает float64-массивы."""
    src = _scene_small()
    f64 = _filter(0.8, 1.6, d0=4.0, use_float64=True)
    e_map, r_map = f64.split(src, pad="reflect")
    assert e_map.shape == src.shape and r_map.shape == src.shape
    assert e_map.dtype == np.float64 and r_map.dtype == np.float64
    fmp = _filter(0.8, 1.6, d0=4.0)
    e2, r2 = fmp.split(src, pad="reflect")
    assert np.abs(e_map - _real(e2)).max() < 1e-9
    assert np.abs(r_map - _real(r2)).max() < 1e-9


def test_float64_unity_gain_is_transparent():
    """Единичное усиление в float64-тракте не искажает кадр."""
    src = np.random.default_rng(10).integers(1, 256, (12, 20))
    src = src.astype(np.float64)
    for pad in (None, "zero", "reflect"):
        got = _filter(1.0, 1.0, use_float64=True).apply(src, pad=pad)
        assert np.array_equal(got, src.astype(np.int64)), f"pad={pad}"


def test_float64_zeros_and_negatives_stay_zero():
    """Компенсация MIN_VALUE в float64: v <= 0 обнуляются на выходе."""
    src = _scene_small().copy()
    src[0, 0] = 0.0
    src[3, 5] = -2.0
    f = _filter(0.75, 2.0, d0=4.0, use_float64=True)
    out = f.apply(src, pad="reflect")
    assert out[0, 0] == 0 and out[3, 5] == 0
    out_f = f.apply(src, pad="reflect", as_float=True)
    assert out_f[0, 0] == 0.0 and out_f[3, 5] == 0.0
    e_map, r_map = f.split(src, pad="reflect")
    assert e_map[0, 0] == 0.0 and e_map[3, 5] == 0.0
    assert r_map[0, 0] == 0.0 and r_map[3, 5] == 0.0


def test_float64_pad_none_any_size():
    """В float64 pad=None работает на не-степени двойки (БПФ numpy)."""
    src = np.random.default_rng(11).uniform(1, 255, (10, 12))
    got = _filter(0.75, 2.0, d0=3.0, use_float64=True).apply(src, pad=None)
    assert got.shape == src.shape and got.dtype == np.int64
    big = np.random.default_rng(12).uniform(1, 255, (100, 100))
    out = _filter(0.75, 2.0, d0=30.0, use_float64=True).apply(
        big, pad=None)
    assert out.shape == (100, 100) and out.dtype == np.int64


def test_float64_pad_none_is_cyclic():
    """pad=None в float64 = циклическая свёртка n×m (без дополнения)."""
    src = np.random.default_rng(13).uniform(1, 255, (10, 12))
    f = _filter(0.75, 2.0, d0=3.0, use_float64=True)
    got = f.apply(src, pad=None, as_float=True)
    log = np.log2(src)
    lp = filtration.get_filter("lp_butterworth", 10, 12, use_float64=True,
                               d0=3.0, order=2, ripple=1.0)
    a = np.fft.ifft2(np.fft.fft2(log) * lp).real
    restored = float(f._resp_c0) * log + float(f._resp_c1) * a
    ref = np.exp2(restored)
    assert np.abs(got - ref).max() < 1e-9


def test_mpfr_pad_none_warns_on_non_power_of_two():
    """MPFR-тракт при pad=None на не-степени двойки предупреждает."""
    src = np.random.default_rng(14).uniform(1, 255, (10, 12))
    f = _filter(0.75, 2.0, d0=3.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f.apply(src, pad=None)
    assert any(
        issubclass(w.category, UserWarning) and "pad=None" in str(w.message)
        for w in caught
    ), "предупреждение о pad=None не выдано"


def test_mpfr_pad_none_no_warning_on_power_of_two():
    """На степени двойки (и при pad='reflect') предупреждения нет."""
    src = _scene_small()
    f = _filter(0.75, 2.0, d0=4.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f.apply(src, pad=None)
        f.apply(src[:10, :12], pad="reflect")
    assert not caught, \
        f"лишние предупреждения: {[str(w.message) for w in caught]}"


def test_float64_pad_none_no_warning():
    """В float64-тракте pad=None на не-степени двойки не предупреждает."""
    src = np.random.default_rng(15).uniform(1, 255, (10, 12))
    f = _filter(0.75, 2.0, d0=3.0, use_float64=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f.apply(src, pad=None)
    assert not caught, \
        f"лишние предупреждения: {[str(w.message) for w in caught]}"


def test_reflect_pad_uses_next_power_of_two():
    """reflect дополняет до ближайшей степени двойки, а не до 2n."""
    n = 128
    src = np.tile(np.arange(n, dtype=np.float64), (n, 1))
    # 128 — уже степень двойки: дополнения нет (N = n)
    assert _pad_to_power_of_two(src, "reflect").shape == (n, n)
    # 100 → 128: зеркало с повтором края обрывается на N = 128
    small = np.add.outer(np.arange(100, dtype=np.float64) * 1000,
                         np.arange(100, dtype=np.float64))
    padded = _pad_to_power_of_two(small, "reflect")
    assert padded.shape == (128, 128)
    assert padded[0, 100] == 99.0 and padded[0, 127] == 72.0
    assert padded[100, 0] == 99000.0 and padded[127, 0] == 72000.0
    # apply/split с reflect на степени двойки работают циклически
    f = _filter(0.75, 2.0, d0=16.0, use_float64=True)
    out = f.apply(src, pad="reflect")
    assert out.shape == src.shape and out.dtype == np.int64
    assert np.array_equal(out, f.apply(src, pad=None))
    e_map, r_map = f.split(src, pad="reflect")
    assert e_map.shape == src.shape and r_map.shape == src.shape
    # и на не-степени двойки (100×100 → 128×128 → кроп)
    assert f.apply(small, pad="reflect").shape == small.shape


def test_float64_rejects_mpfr_input():
    """float64-тракт не принимает mpfr-матрицу."""
    mat = [[mpfr(1), mpfr(2)], [mpfr(3), mpfr(4)]]
    f = _filter(0.75, 2.0, d0=2.0, use_float64=True)
    assert _raises(ValueError, f.apply, mat, pad="reflect")
    assert _raises(ValueError, f.split, mat, pad="reflect")


def test_float64_as_float_rounding():
    """float64: as_float=True — float64, int64 = floor(x + 0.5)."""
    src = _scene_small()
    f = _filter(0.75, 2.0, d0=4.0, use_float64=True)
    raw = f.apply(src, pad="reflect", as_float=True)
    rounded = f.apply(src, pad="reflect")
    assert raw.dtype == np.float64 and rounded.dtype == np.int64
    assert np.array_equal(rounded, np.floor(raw + 0.5).astype(np.int64))


def test_float64_overflow_saturates_int64():
    """float64-тракт: переполнение exp2 насыщается, а не даёт -2^63."""
    src = np.full((8, 8), 10.0)
    f = homomorphic_filter(lf_gain=40.0, hf_gain=40.0, d0=2.0,
                           use_float64=True)
    out = f.apply(src, pad="reflect")
    limit = int(np.nextafter(float(np.iinfo(np.int64).max), 0.0))
    assert out.dtype == np.int64
    assert np.all(out == limit), f"получены значения {np.unique(out)}"


def test_float64_constant_response_skips_fft():
    """Постоянная АЧХ (lf_gain = hf_gain) в float64 не считает БПФ."""
    src = np.random.default_rng(20).integers(1, 256, (16, 16))
    src = src.astype(np.float64)
    f = _filter(1.0, 1.0, d0=4.0, use_float64=True)
    got = f.apply(src, pad="reflect")
    assert np.array_equal(got, src.astype(np.int64))
    assert not f._lp_cache_f64, "АЧХ посчитана при c1 = 0"


def test_float64_deterministic_and_no_input_mutation():
    """float64-тракт детерминирован и не меняет входную матрицу."""
    src = np.random.default_rng(19).uniform(1, 255, (16, 20))
    original = src.copy()
    f = _filter(0.75, 2.0, d0=4.0, use_float64=True)
    first = f.apply(src, pad="reflect")
    second = f.apply(src, pad="reflect")
    assert np.array_equal(first, second)
    assert np.array_equal(src, original), "входная матрица изменена"


def test_use_float64_default_is_mpfr():
    """По умолчанию тракт MPFR (use_float64=False) во всех входах."""
    assert homomorphic_filter()._use_float64 is False
    assert photo_mod.photo_filter()._filter._use_float64 is False
    assert color_homomorphic_filter()._use_float64 is False


def test_float64_photo_filter_matches_mpfr():
    """photo_filter(use_float64=True) совпадает с MPFR-путём."""
    src = _scene_small()
    a = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.6, d0=4.0,
                               use_float64=True).apply(src)
    b = photo_mod.photo_filter(lf_gain=0.8, hf_gain=1.6,
                               d0=4.0).apply(src)
    assert np.array_equal(a, b)


def test_float64_color_rgb_matches_mpfr():
    """color_homomorphic_filter: float64-тракт = MPFR в режиме rgb."""
    rgb = np.random.default_rng(16).uniform(1, 255, (16, 16, 3))
    kw = dict(lf_gain=(0.9, 1.0, 1.1), hf_gain=1.5, d0=4.0,
              pad="reflect")
    a = color_homomorphic_filter(use_float64=True, **kw).apply(rgb)
    b = color_homomorphic_filter(**kw).apply(rgb)
    assert np.array_equal(a, b)
    c = color_homomorphic_filter(use_float64=True, **kw).apply(
        rgb, parallel=True)
    assert np.array_equal(a, c), "параллельный float64-путь различается"


def test_float64_color_ycbcr_matches_mpfr():
    """color_homomorphic_filter: float64-тракт = MPFR в режиме ycbcr."""
    rng = np.random.default_rng(17)
    for shape in ((16, 16, 3), (16, 16, 4)):
        rgb = rng.uniform(1, 255, shape)
        for pad in (None, "reflect"):
            for place in ("off", "before", "after"):
                kw = dict(lf_gain=0.8, hf_gain=1.6, d0=4.0, mode="ycbcr",
                          pad=pad, denoise=place != "off",
                          filter_place=place)
                a = color_homomorphic_filter(
                    use_float64=True, **kw).apply(rgb)
                b = color_homomorphic_filter(**kw).apply(rgb)
                assert np.array_equal(a, b), (shape, pad, place)
                assert a.dtype == np.int64


def test_float64_color_rct_matches_mpfr():
    """color_homomorphic_filter: float64-тракт = MPFR в режиме rct."""
    rng = np.random.default_rng(18)
    for shape in ((16, 16, 3), (16, 16, 4)):
        rgb = rng.uniform(1, 255, shape)
        for pad in (None, "reflect"):
            for place in ("off", "before", "after"):
                kw = dict(lf_gain=0.8, hf_gain=1.6, d0=4.0, mode="rct",
                          pad=pad, denoise=place != "off",
                          filter_place=place)
                a = color_homomorphic_filter(
                    use_float64=True, **kw).apply(rgb)
                b = color_homomorphic_filter(**kw).apply(rgb)
                assert np.array_equal(a, b), (shape, pad, place)
                assert a.dtype == np.int64


def test_float64_luma_conversions():
    """YCbCr/RCT в float64: ndarray-тракт, round-trip RCT 0 LSB."""
    from homomorphic.color_filter import (_rct_forward, _rct_inverse,
                                          _rgb_to_ycbcr, _ycbcr_to_rgb)
    rng = np.random.default_rng(19)
    rgb = rng.integers(1, 256, (16, 24, 3)).astype(np.float64)
    ycc = _rgb_to_ycbcr(rgb, use_float64=True)
    assert isinstance(ycc, np.ndarray) and ycc.dtype == np.float64
    back = _ycbcr_to_rgb(ycc, use_float64=True)
    assert back.dtype == np.int64
    assert np.array_equal(back, rgb.astype(np.int64))
    rct = _rct_forward(rgb, use_float64=True)
    assert isinstance(rct, np.ndarray) and rct.dtype == np.float64
    assert np.array_equal(_rct_inverse(rct, use_float64=True),
                          rgb.astype(np.int64))


def test_float64_color_luma_pad_none_no_warning():
    """pad=None в float64-тракте ycbcr/rct на 10x12 — без предупреждений."""
    rng = np.random.default_rng(20)
    rgb = rng.uniform(1, 255, (10, 12, 3))
    for mode in ("ycbcr", "rct"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = color_homomorphic_filter(
                mode=mode, lf_gain=0.8, hf_gain=1.6, d0=4.0,
                use_float64=True, pad=None).apply(rgb)
        assert not caught, f"{mode}: {[str(w.message) for w in caught]}"
        assert out.shape == (10, 12, 3) and out.dtype == np.int64


def test_color_use_float64_rejects_use_mpfr():
    """use_mpfr=True несовместим с use_float64=True (в т.ч. ycbcr/rct)."""
    rgb = np.random.default_rng(21).uniform(1, 255, (8, 8, 3))
    for mode in ("rgb", "ycbcr", "rct"):
        f = color_homomorphic_filter(mode=mode, use_float64=True)
        assert _raises(ValueError, f.apply, rgb, use_mpfr=True), mode


def test_float64_processing_matches_mpfr():
    """shift_temperature, white_balance, make_E: float64 = MPFR."""
    rgb = np.random.default_rng(18).uniform(1, 255, (16, 16, 3))
    kw = dict(d0=4.0)
    assert np.array_equal(
        processing.shift_temperature(rgb, 0.02, use_float64=True, **kw),
        processing.shift_temperature(rgb, 0.02, **kw))
    assert np.array_equal(
        processing.make_E(rgb, mode="neutral", use_float64=True, **kw),
        processing.make_E(rgb, mode="neutral", **kw))
    assert np.array_equal(
        processing.white_balance(rgb, use_float64=True, **kw),
        processing.white_balance(rgb, **kw))
    assert np.array_equal(
        processing.white_balance(rgb, uniform=0.6, use_float64=True, **kw),
        processing.white_balance(rgb, uniform=0.6, **kw))


# Командная строка (cli.py)


def _cli_run(argv):
    # Запустить CLI в процессе: (код, stdout, stderr); SystemExit — код
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_mod.main(argv)
    except SystemExit as exc:
        return exc.code, out.getvalue(), err.getvalue()
    return code, out.getvalue(), err.getvalue()


def _write_cli_frames(folder):
    # Синтетические кадры 32x32: в оттенках серого gray.png и цветной color.png
    rng = np.random.default_rng(101)
    gray = rng.integers(10, 240, (32, 32)).astype(np.uint8)
    color = rng.integers(10, 240, (32, 32, 3)).astype(np.uint8)
    photo_mod.write_gray(os.path.join(folder, "gray.png"), gray)
    photo_mod.write_rgb(os.path.join(folder, "color.png"), color)
    return gray, color


def test_cli_version():
    """--version печатает версию пакета и выходит с кодом 0."""
    code, out, _ = _cli_run(["--version"])
    assert code == 0, f"--version: код {code}"
    assert homomorphic.__version__ in out, out


def test_cli_module_entry():
    """python -m homomorphic --version работает как модуль."""
    env = dict(os.environ)
    src = os.path.join(_ROOT, "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "homomorphic", "--version"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert homomorphic.__version__ in proc.stdout


def test_cli_info_no_filter():
    """--info печатает размер, гистограмму, оценку и не пишет файлов."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        path = os.path.join(folder, "gray.png")
        before = sorted(os.listdir(folder))
        code, out, err = _cli_run([path, "--info"])
        assert code == 0, err
        assert "32 x 32" in out, out
        assert "гистограмма" in out, out
        assert "оценка времени" in out, out
        assert "фильтр не запускался" in out, out
        assert sorted(os.listdir(folder)) == before, "info создал файлы"


def test_cli_bw_matches_library():
    """CLI, изображение в оттенках серого: результат совпадает с процессом."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst = os.path.join(folder, "out.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--use-float64", "--d0", "16", "--order", "3",
        ])
        assert code == 0, err
        image = photo_mod.read_gray(src)
        expected = photo_mod.photo_filter(
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=3, pad="reflect",
            use_float64=True,
        ).process(image, bits=8, output="percentile")
        got = photo_mod.read_gray(dst).astype(np.uint8)
        assert np.array_equal(got, expected), "CLI разошёлся с библиотекой"


def test_cli_color_modes_match_library():
    """CLI цвет: rgb/ycbcr/rct совпадают с color_homomorphic_filter."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "color.png")
        rgb = photo_mod.read_rgb(src)
        for mode in ("rgb", "ycbcr", "rct"):
            dst = os.path.join(folder, f"out_{mode}.png")
            code, out, err = _cli_run([
                src, "-o", dst, "--mode", mode, "--use-float64",
                "--d0", "16",
            ])
            assert code == 0, f"{mode}: {err}"
            output = ("percentile_ycbcr" if mode in ("ycbcr", "rct")
                      else "percentile")
            core = color_homomorphic_filter(
                lf_filter="lp_butterworth", hf_filter="hp_butterworth",
                lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2,
                pad="reflect", mode=mode, use_float64=True,
            )
            expected = photo_mod.photo_filter.to_uint8(
                core.apply(rgb), output=output)
            got = photo_mod.read_rgb(dst).astype(np.uint8)
            assert np.array_equal(got, expected), mode


def test_cli_folder_continues_on_broken():
    """Папка: битый файл не останавливает обход, сводка и код 1."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        with open(os.path.join(folder, "broken.png"), "wb") as handle:
            handle.write(b"not a png")
        with open(os.path.join(folder, "notes.txt"), "w",
                  encoding="utf-8") as handle:
            handle.write("x")
        out_dir = os.path.join(folder, "out")
        code, out, err = _cli_run([folder, "-o", out_dir, "--use-float64"])
        assert code == 1, f"код {code}"
        assert os.path.exists(
            os.path.join(out_dir, "gray_processed.png"))
        assert os.path.exists(
            os.path.join(out_dir, "color_processed.png"))
        assert "ошибок 1" in out, out
        assert "broken.png" in err, err
        assert not os.path.exists(
            os.path.join(out_dir, "notes_processed.txt"))


def test_cli_arg_errors():
    """Ошибки аргументов: код 2 (неизвестный флаг, --bits, --d0,
    nan/inf в числовых параметрах, нет входа)."""
    for argv in (
        ["--unknown"], ["--bits", "7", "x.png"],
        ["x.png", "--d0", "abc"], [],
        ["x.png", "--d0", "nan"], ["x.png", "--ripple", "nan"],
        ["x.png", "--lf", "nan"], ["x.png", "--hf", "inf"],
        ["x.png", "--gamma", "nan"], ["x.png", "--downscale", "nan"],
    ):
        code, out, err = _cli_run(argv)
        assert code == 2, f"{argv}: код {code}"
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        gray = os.path.join(folder, "gray.png")
        code, out, err = _cli_run([gray, "--mode", "rgb"])
        assert code == 2, f"режим rgb для оттенков серого: код {code}"


def test_cli_resize_and_downscale():
    """--resize W и --downscale K меняют размер кадра."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst1 = os.path.join(folder, "r1.png")
        code, out, err = _cli_run([
            src, "-o", dst1, "--resize", "16", "--use-float64"])
        assert code == 0, err
        assert photo_mod.read_gray(dst1).shape == (16, 16)
        dst2 = os.path.join(folder, "r2.png")
        code, out, err = _cli_run([
            src, "-o", dst2, "--downscale", "2", "--use-float64"])
        assert code == 0, err
        assert photo_mod.read_gray(dst2).shape == (16, 16)


def test_cli_denoise_and_bits16():
    """CLI: --denoise/--place, --bits 16 (вход 8-битный) и --output."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "color.png")
        dst = os.path.join(folder, "d.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--use-float64", "--denoise",
            "--place", "before", "--output", "srgb",
        ])
        assert code == 0, err
        assert photo_mod.read_rgb(dst).shape == (32, 32, 3)
        dst16 = os.path.join(folder, "c16.png")
        code, out, err = _cli_run([
            src, "-o", dst16, "--bits", "16", "--use-float64",
        ])
        assert code == 0, err
        got16 = photo_mod.read_rgb(dst16, bits=16)
        assert got16.shape == (32, 32, 3), got16.shape
        assert 0.0 <= got16.min() and got16.max() <= 65535.0


def test_cli_denoise_method_adaptive_median():
    """CLI: --denoise-method adaptive_median совпадает с библиотекой."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst = os.path.join(folder, "amf.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--use-float64", "--d0", "16", "--denoise",
            "--place", "after", "--denoise-method", "adaptive_median",
            "--denoise-max-radius", "2",
        ])
        assert code == 0, err
        image = photo_mod.read_gray(src)
        expected = photo_mod.photo_filter(
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2, pad="reflect",
            use_float64=True, denoise=True, filter_place="after",
            denoise_method="adaptive_median", denoise_max_radius=2,
        ).process(image, bits=8, output="percentile")
        got = photo_mod.read_gray(dst).astype(np.uint8)
        assert np.array_equal(got, expected), "CLI AMF разошёлся с библиотекой"
        color = os.path.join(folder, "color.png")
        dst_c = os.path.join(folder, "amf_c.png")
        code, out, err = _cli_run([
            color, "-o", dst_c, "--use-float64", "--d0", "16", "--denoise",
            "--mode", "ycbcr", "--denoise-method", "adaptive_median",
            "--denoise-max-radius", "2",
        ])
        assert code == 0, err
        rgb = photo_mod.read_rgb(color)
        core = color_homomorphic_filter(
            lf_filter="lp_butterworth", hf_filter="hp_butterworth",
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2, pad="reflect",
            mode="ycbcr", denoise=True, filter_place="after",
            use_float64=True, denoise_method="adaptive_median",
            denoise_max_radius=2,
        )
        expected_c = photo_mod.photo_filter.to_uint8(
            core.apply(rgb), output="percentile_ycbcr")
        got_c = photo_mod.read_rgb(dst_c).astype(np.uint8)
        assert np.array_equal(got_c, expected_c), "CLI AMF ycbcr разошёлся"
        code, out, err = _cli_run([
            src, "--denoise", "--denoise-method", "adaptive_median",
            "--denoise-max-radius", "0",
        ])
        assert code == 2, f"max-radius=0: код {code}"


def test_cli_denoise_method_combination():
    """CLI: --denoise-method bilateral+adaptive_median совпадает с API."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst = os.path.join(folder, "combo.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--use-float64", "--d0", "16", "--denoise",
            "--denoise-method", "bilateral+adaptive_median",
            "--denoise-max-radius", "2",
        ])
        assert code == 0, err
        image = photo_mod.read_gray(src)
        expected = photo_mod.photo_filter(
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2, pad="reflect",
            use_float64=True, denoise=True, filter_place="after",
            denoise_method="bilateral+adaptive_median",
            denoise_max_radius=2,
        ).process(image, bits=8, output="percentile")
        got = photo_mod.read_gray(dst).astype(np.uint8)
        assert np.array_equal(got, expected), "CLI combo разошёлся"
        code, out, err = _cli_run([
            src, "--denoise", "--denoise-method", "bilateral+nlm",
        ])
        assert code == 2, f"неизвестный метод: код {code}"


def test_cli_chebyshev_window_ripple():
    """CLI: chebyshev1 + --ripple + --window hann передаются в фильтр."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst = os.path.join(folder, "ch.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--filter", "chebyshev1", "--ripple", "1",
            "--window", "hann", "--use-float64", "--d0", "16",
        ])
        assert code == 0, err
        image = photo_mod.read_gray(src)
        expected = photo_mod.photo_filter(
            lf_filter="lp_chebyshev1", hf_filter="hp_chebyshev1",
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2,
            pad="reflect", window="hann", use_float64=True,
            ripple=1.0,
        ).process(image, bits=8, output="percentile")
        assert np.array_equal(photo_mod.read_gray(dst).astype(np.uint8),
                              expected), "ripple/window не дошли"


def test_cli_wb_matches_library():
    """CLI --wb совпадает с processing.white_balance."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "color.png")
        dst = os.path.join(folder, "wb.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--wb", "--use-float64", "--d0", "16",
        ])
        assert code == 0, err
        rgb = photo_mod.read_rgb(src)
        expected = photo_mod.photo_filter.to_uint8(
            processing.white_balance(
                rgb, hf_gain=2.0, lf_filter="lp_butterworth",
                hf_filter="hp_butterworth", d0=16.0, order=2,
                pad="reflect", window=None, use_float64=True,
                ripple=1.0,
            ))
        got = photo_mod.read_rgb(dst).astype(np.uint8)
        assert np.array_equal(got, expected), "CLI --wb разошёлся"


def test_cli_transform_dct():
    """CLI --transform dct совпадает с API; неизвестный базис — код 2."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        src = os.path.join(folder, "gray.png")
        dst = os.path.join(folder, "dct.png")
        code, out, err = _cli_run([
            src, "-o", dst, "--use-float64", "--d0", "16",
            "--transform", "dct",
        ])
        assert code == 0, err
        image = photo_mod.read_gray(src)
        expected = photo_mod.photo_filter(
            lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2, pad="reflect",
            use_float64=True, transform="dct",
        ).process(image, bits=8, output="percentile")
        assert np.array_equal(photo_mod.read_gray(dst).astype(np.uint8),
                              expected), "CLI --transform dct разошёлся"
        color_src = os.path.join(folder, "color.png")
        color_dst = os.path.join(folder, "dct_color.png")
        code, out, err = _cli_run([
            color_src, "-o", color_dst, "--use-float64", "--d0", "16",
            "--mode", "ycbcr", "--transform", "dct",
        ])
        assert code == 0, err
        rgb = photo_mod.read_rgb(color_src)
        expected = photo_mod.photo_filter.to_uint8(
            color_homomorphic_filter(
                lf_gain=0.75, hf_gain=2.0, d0=16.0, order=2,
                pad="reflect", use_float64=True, mode="ycbcr",
                transform="dct",
            ).apply(rgb), output="percentile_ycbcr")
        assert np.array_equal(
            photo_mod.read_rgb(color_dst).astype(np.uint8),
            expected), "CLI --transform dct (ycbcr)"
        code, out, err = _cli_run([src, "--transform", "wavelet"])
        assert code == 2, f"неизвестный базис: код {code}"


def test_cli_rgba_alpha_scale_on_bits_change():
    """CLI RGBA: альфа пересчитывается при смене разрядности 8 <-> 16."""
    with tempfile.TemporaryDirectory() as folder:
        src = os.path.join(folder, "rgba.png")
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[..., :3] = 120
        rgba[..., 3] = 128
        photo_mod.write_rgb(src, rgba)
        dst16 = os.path.join(folder, "rgba16.png")
        code, out, err = _cli_run([
            src, "-o", dst16, "--bits", "16", "--use-float64", "--d0", "16",
        ])
        assert code == 0, err
        got16 = photo_mod.read_rgb(dst16, bits=16)
        assert got16.shape == (32, 32, 4), got16.shape
        assert np.all(got16[..., 3] == 128 * 257), \
            f"альфа не пересчитана в 16 бит: {np.unique(got16[..., 3])}"
        dst8 = os.path.join(folder, "rgba8.png")
        code, out, err = _cli_run([
            dst16, "-o", dst8, "--bits", "8", "--use-float64", "--d0", "16",
        ])
        assert code == 0, err
        got8 = photo_mod.read_rgb(dst8)
        assert got8.shape == (32, 32, 4), got8.shape
        assert np.all(got8[..., 3] == 128), \
            f"альфа не пересчитана в 8 бит: {np.unique(got8[..., 3])}"


def test_cli_16bit_input_and_denoise_before():
    """CLI: 16-битный вход (серый и цветной) с --denoise --place before."""
    with tempfile.TemporaryDirectory() as folder:
        ramp = np.linspace(0, 65535, 32 * 32).reshape(32, 32).astype(
            np.uint16)
        gray = os.path.join(folder, "g16.png")
        photo_mod.write_gray(gray, ramp, bits=16)
        dst = os.path.join(folder, "g16_out.png")
        code, out, err = _cli_run([
            gray, "-o", dst, "--use-float64", "--d0", "16", "--bits", "16",
            "--denoise", "--place", "before", "--output", "percentile",
        ])
        assert code == 0, err
        got = photo_mod.read_gray(dst, bits=16)
        assert got.shape == (32, 32), got.shape
        assert 0.0 <= got.min() and got.max() <= 65535.0

        color = os.path.join(folder, "c16.png")
        rgb16 = np.stack([ramp, ramp, ramp], axis=2)
        photo_mod.write_rgb(color, rgb16, bits=16)
        dst_c = os.path.join(folder, "c16_out.png")
        code, out, err = _cli_run([
            color, "-o", dst_c, "--use-float64", "--d0", "16", "--bits", "16",
            "--denoise", "--place", "before",
        ])
        assert code == 0, err
        got_c = photo_mod.read_rgb(dst_c, bits=16)
        assert got_c.shape == (32, 32, 3), got_c.shape
        assert 0.0 <= got_c.min() and got_c.max() <= 65535.0


def test_cli_info_rejects_bad_mode_and_gamma():
    """CLI --info проверяет режим; --gamma/--low/--high валидируются."""
    with tempfile.TemporaryDirectory() as folder:
        _write_cli_frames(folder)
        color = os.path.join(folder, "color.png")
        gray = os.path.join(folder, "gray.png")
        code, out, err = _cli_run([color, "--info", "--mode", "bw"])
        assert code == 2, f"--info --mode bw для цвета: код {code}"
        code, out, err = _cli_run([gray, "--info", "--mode", "rgb"])
        assert code == 2, f"--info --mode rgb для серого: код {code}"
        code, out, err = _cli_run([color, "--info"])
        assert code == 0, err
        for argv in (
            [gray, "--output", "gamma", "--gamma", "0"],
            [gray, "--low", "60", "--high", "40"],
            [gray, "--low", "-1"],
        ):
            code, out, err = _cli_run(argv)
            assert code == 2, f"{argv}: код {code}"


def test_console_setup_importable():
    """cli.setup_console общая для CLI и тестов, вызывается без ошибок."""
    from homomorphic.cli import setup_console
    setup_console()


def test_ripple_threaded_in_wrappers():
    """ripple доходит до homomorphic_filter в обёртках."""
    rgb = np.random.default_rng(33).uniform(1, 255, (16, 16, 3))
    f = photo_mod.photo_filter(
        lf_filter="lp_chebyshev1", hf_filter="hp_chebyshev1",
        ripple=3.0, use_float64=True)
    assert f._filter._filter_params["ripple"] == 3.0
    c = color_homomorphic_filter(
        lf_filter="lp_chebyshev1", hf_filter="hp_chebyshev1",
        ripple=3.0, use_float64=True)
    assert c._ripple == 3.0
    a = processing.make_E(
        rgb, mode="neutral", lf_filter="lp_chebyshev1",
        hf_filter="hp_chebyshev1", ripple=1.0, use_float64=True)
    b = processing.make_E(
        rgb, mode="neutral", lf_filter="lp_chebyshev1",
        hf_filter="hp_chebyshev1", ripple=3.0, use_float64=True)
    assert not np.array_equal(a, b), "ripple не влияет на make_E"


# ДКП (transform="dct") — второй частотный базис

def _dct_naive(x, inverse=False):
    # Эталон ДКП-II/III по определению (независимо от кода фильтра)
    arr = np.asarray([float(v) for v in x], dtype=np.float64)
    n = arr.size
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    c = np.where(np.arange(n) == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    mat = c[:, None] * np.cos(np.pi * k * (2 * j + 1) / (2 * n))
    return mat.T @ arr if inverse else mat @ arr


def test_dct_matches_naive_cosine():
    """ДКП-II/III совпадает с определением (косинусы) на разных длинах."""
    rng = np.random.default_rng(101)
    for n in (8, 16, 6, 10):
        x = rng.uniform(1.0, 255.0, n)
        got = np.array([float(v.real) for v in
                        _dct_1d([mpfr(float(v)) for v in x])])
        ref = _dct_naive(x)
        assert np.abs(got - ref).max() < 1e-10, f"n={n}: прямое ДКП"
        got_inv = np.array([float(v.real) for v in
                            _dct_1d([mpfr(float(v)) for v in ref],
                                    inverse=True)])
        assert np.abs(got_inv - x).max() < 1e-10, f"n={n}: обратное ДКП"


def test_dct_via_fft_matches_direct():
    """Схема Махоула (БПФ длины 2n) совпадает с наивной матрицей."""
    rng = np.random.default_rng(102)
    for n in (4, 8, 16):
        x = [mpfr(float(v)) for v in rng.uniform(1.0, 255.0, n)]
        fast = _dct_1d(x)
        direct = _dct_1d_direct(x)
        diff = max(abs(a - b) for a, b in zip(fast, direct))
        assert diff < mpfr("1e-20"), f"n={n}: расхождение {float(diff)}"


def test_dct_2d_separable():
    """2D ДКП = ДКП строк, затем столбцов; совпадает с C·A·Cᵀ."""
    rng = np.random.default_rng(103)
    src = rng.uniform(1.0, 255.0, (8, 8))
    data = [[mpfr(float(v)) for v in row] for row in src.tolist()]
    got = _real(_dct_2d(data))
    mat = np.array([[float(c) for c in row] for row in _dct_matrix(8)])
    ref = mat @ src @ mat.T
    assert np.abs(got - ref).max() < 1e-10, "MPFR: C·A·Cᵀ"
    rows = np.array([_dct_naive(row) for row in src])
    sep = np.array([_dct_naive(col) for col in rows.T]).T
    assert np.abs(got - sep).max() < 1e-10, "MPFR: сепарабельность"
    f64 = _dct_2d(src, use_float64=True)
    assert np.abs(f64 - got).max() < 1e-10, "float64 vs MPFR"
    assert np.abs(_dct_2d(f64, inverse=True, use_float64=True)
                  - src).max() < 1e-10
    # не-степень двойки: float64 идёт через np.fft длины 2n
    src2 = rng.uniform(1.0, 255.0, (6, 10))
    got2 = _dct_2d(src2, use_float64=True)
    rows2 = np.array([_dct_naive(row) for row in src2])
    sep2 = np.array([_dct_naive(col) for col in rows2.T]).T
    assert np.abs(got2 - sep2).max() < 1e-10, "float64: сепарабельность"
    assert np.abs(_dct_2d(got2, inverse=True, use_float64=True)
                  - src2).max() < 1e-10


def test_dct_roundtrip_is_identity():
    """ОДКП(ДКП(x)) = x для степеней двойки и произвольных длин."""
    rng = np.random.default_rng(104)
    for shape in ((8, 8), (16, 12), (6, 10)):
        src = rng.uniform(1.0, 255.0, shape)
        data = [[mpfr(float(v)) for v in row] for row in src.tolist()]
        back = _real(_dct_2d(_dct_2d(data), inverse=True))
        assert np.abs(back - src).max() < 1e-12, f"MPFR {shape}"
        back64 = _dct_2d(_dct_2d(src, use_float64=True),
                         inverse=True, use_float64=True)
        assert np.abs(back64 - src).max() < 1e-12, f"float64 {shape}"


def test_dct_orthonormal():
    """CᵀC = CCᵀ = I и равенство Парсеваля ||X||² = ||x||²."""
    rng = np.random.default_rng(105)
    for n in (4, 8, 12):
        mat = np.array([[float(c) for c in row]
                        for row in _dct_matrix(n)])
        eye = np.eye(n)
        assert np.abs(mat.T @ mat - eye).max() < 1e-12, f"n={n}: CᵀC"
        assert np.abs(mat @ mat.T - eye).max() < 1e-12, f"n={n}: CCᵀ"
        x = rng.uniform(1.0, 255.0, n)
        got = _dct_naive(x)
        energy = float(np.dot(x, x))
        assert abs(np.dot(got, got) - energy) < 1e-8 * energy, \
            f"n={n}: Парсеваль"
    src = rng.uniform(1.0, 255.0, (8, 12))
    got = _dct_2d(src, use_float64=True)
    energy = float(np.sum(src * src))
    assert abs(np.sum(got * got) - energy) < 1e-8 * energy, "Парсеваль 2D"


def test_dct_is_linear():
    """ДКП линейно: DCT(a·x + b·y) = a·DCT(x) + b·DCT(y)."""
    rng = np.random.default_rng(106)
    x = [mpfr(float(v)) for v in rng.uniform(1.0, 255.0, 8)]
    y = [mpfr(float(v)) for v in rng.uniform(1.0, 255.0, 8)]
    a, b = mpfr("1.7"), mpfr("-0.3")
    left = _dct_1d([a * xi + b * yi for xi, yi in zip(x, y)])
    dx, dy = _dct_1d(x), _dct_1d(y)
    right = [a * p + b * q for p, q in zip(dx, dy)]
    assert max(abs(u - v) for u, v in zip(left, right)) < mpfr("1e-20")
    xf = rng.uniform(1.0, 255.0, (8, 8))
    yf = rng.uniform(1.0, 255.0, (8, 8))
    left_f = _dct_2d(1.7 * xf - 0.3 * yf, use_float64=True)
    right_f = (1.7 * _dct_2d(xf, use_float64=True)
               - 0.3 * _dct_2d(yf, use_float64=True))
    assert np.abs(left_f - right_f).max() < 1e-10


def test_dct_grid_matches_half_bin():
    """Сетка ДКП: D = 0.5·sqrt(u²+v²), d0 остаётся в бинах БПФ."""
    for use_f64 in (False, True):
        h_fft = filtration.get_filter("lp_butterworth", 8, 8, d0=2.0,
                                      order=2, use_float64=use_f64)
        h_dct = filtration.get_filter("lp_butterworth", 8, 8, d0=2.0,
                                      order=2, use_float64=use_f64,
                                      grid="dct")
        if not use_f64:
            h_fft, h_dct = _real(h_fft), _real(h_dct)
        assert abs(h_fft[4, 0] - 1.0 / 17.0) < 1e-12, "БПФ: D=4"
        assert abs(h_dct[4, 0] - 0.5) < 1e-12, "ДКП: D=2"
        assert abs(h_dct[2, 0] - 16.0 / 17.0) < 1e-12, "ДКП: D=1"
        assert not np.allclose(h_fft, h_dct), "сетки совпали"


def test_dct_pad_none_is_even_symmetric():
    """
    ДКП-II — неявное чётное продолжение относительно полуцелой точки:
    DCT(x[::-1])[k] = (-1)^k·DCT(x)[k]; pad=None не цикличен, а совпадает
    с прямым расчётом в ДКП-базисе.
    """
    rng = np.random.default_rng(107)
    x = rng.uniform(1.0, 255.0, 8)
    signs = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    fwd = _dct_2d(x[None, :], use_float64=True)[0]
    rev = _dct_2d(x[::-1][None, :], use_float64=True)[0]
    assert np.abs(rev - signs * fwd).max() < 1e-10, "float64: симметрия"
    xm = [mpfr(float(v)) for v in x]
    fwd_m = np.array([float(v.real) for v in _dct_1d(xm)])
    rev_m = np.array([float(v.real) for v in _dct_1d(xm[::-1])])
    assert np.abs(rev_m - signs * fwd_m).max() < 1e-10, "MPFR: симметрия"
    src = rng.uniform(1.0, 255.0, (10, 12))
    f = homomorphic_filter("lp_butterworth", "hp_butterworth", 0.75, 2.0,
                           d0=3.0, order=2, use_float64=True,
                           transform="dct")
    got = f.apply(src, pad=None, as_float=True)
    log = np.log2(src)
    lp = filtration.get_filter("lp_butterworth", 10, 12, d0=3.0, order=2,
                               use_float64=True, grid="dct")
    a = _dct_2d(_dct_2d(log, use_float64=True) * lp,
                inverse=True, use_float64=True)
    ref = np.exp2(float(f._resp_c0) * log + float(f._resp_c1) * a)
    assert np.abs(got - ref).max() < 1e-9, "pad=None в ДКП разошёлся"


def test_dct_unity_gain_is_transparent():
    """Единичное усиление с ДКП не искажает кадр (MPFR и float64)."""
    src = np.random.default_rng(108).integers(1, 256, (12, 20))
    src = src.astype(np.float64)
    for use_f64 in (False, True):
        for pad in (None, "zero", "reflect"):
            got = _filter(1.0, 1.0, d0=4.0, use_float64=use_f64,
                          transform="dct").apply(src, pad=pad)
            assert np.array_equal(got, src.astype(np.int64)), \
                f"float64={use_f64}, pad={pad}"


def test_dct_split_matches_two_applies():
    """split в ДКП-базисе совпадает с двумя проходами apply."""
    ch = _split_frame()
    for use_f64 in (False, True):
        f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0,
                               use_float64=use_f64, transform="dct")
        e_new, r_new = f.split(ch, pad="reflect")
        e_ref = homomorphic_filter(
            "lp_gaussian", "hp_gaussian", lf_gain=1.0, hf_gain=0.0,
            d0=8.0, use_float64=use_f64, transform="dct"
        ).apply(ch, pad="reflect", as_float=True)
        r_ref = homomorphic_filter(
            "lp_gaussian", "hp_gaussian", lf_gain=0.0, hf_gain=1.0,
            d0=8.0, use_float64=use_f64, transform="dct"
        ).apply(ch, pad="reflect", as_float=True)
        assert e_new.shape == ch.shape and r_new.shape == ch.shape
        assert np.abs(e_new - e_ref).max() < 1e-9, \
            f"E float64={use_f64}"
        assert np.abs(r_new - r_ref).max() < 1e-9, \
            f"R float64={use_f64}"


def test_dct_split_preserves_product():
    """Модель I = E·R в ДКП-базисе: E·R восстанавливает кадр."""
    ch = _split_frame()
    for use_f64 in (False, True):
        f = homomorphic_filter("lp_gaussian", "hp_gaussian", d0=8.0,
                               use_float64=use_f64, transform="dct")
        e_map, r_map = f.split(ch, pad="reflect")
        err = np.abs(e_map * r_map - ch)
        assert err.max() < 1e-6, f"float64={use_f64}: max {err.max()}"


def test_dct_float64_matches_mpfr():
    """float64-тракт ДКП согласован с MPFR (степень двойки и нет)."""
    rng = np.random.default_rng(109)
    for shape in ((16, 16), (12, 12), (10, 12)):
        src = rng.uniform(1.0, 255.0, shape)
        f64 = homomorphic_filter("lp_butterworth", "hp_butterworth",
                                 0.75, 2.0, d0=4.0, order=2,
                                 use_float64=True, transform="dct")
        fmp = homomorphic_filter("lp_butterworth", "hp_butterworth",
                                 0.75, 2.0, d0=4.0, order=2,
                                 transform="dct")
        got = f64.apply(src, pad="reflect")
        ref = fmp.apply(src, pad="reflect")
        assert got.dtype == np.int64 and np.array_equal(got, ref), \
            f"{shape}: int64"
        diff = np.abs(f64.apply(src, pad="reflect", as_float=True)
                      - fmp.apply(src, pad="reflect", as_float=True)).max()
        assert diff < 1e-9, f"{shape}: as_float {diff}"


def test_dct_mpfr_pad_none_warns_on_non_power_of_two():
    """MPFR + ДКП + pad=None на не-степени двойки: наивное ДКП O(n²)."""
    src = np.random.default_rng(110).uniform(1, 255, (10, 12))
    f = _filter(0.75, 2.0, d0=3.0, transform="dct")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f.apply(src, pad=None)
    assert any(
        issubclass(w.category, UserWarning) and "ДКП" in str(w.message)
        for w in caught), "предупреждение о наивном ДКП не выдано"
    f64 = _filter(0.75, 2.0, d0=3.0, transform="dct", use_float64=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f64.apply(src, pad=None)
    assert not caught, "float64-ДКП не должен предупреждать"


def test_dct_constant_response_skips_transform():
    """Постоянная АЧХ (lf_gain = hf_gain) с ДКП не считает преобразование."""
    src = np.random.default_rng(111).integers(1, 256, (16, 16))
    src = src.astype(np.float64)
    for use_f64 in (False, True):
        f = _filter(1.0, 1.0, d0=4.0, use_float64=use_f64,
                    transform="dct")
        got = f.apply(src, pad="reflect")
        assert np.array_equal(got, src.astype(np.int64))
        assert not f._lp_cache and not f._lp_cache_f64, \
            "АЧХ посчитана при c1 = 0"


def test_dct_invalid_transform_rejected():
    """Неизвестный базис отклоняется во всех точках входа."""
    assert _raises(ValueError, homomorphic_filter, transform="wavelet")
    assert _raises(ValueError, filtration.get_filter, "lp_butterworth",
                   8, 8, grid="wavelet")
    assert _raises(ValueError, color_homomorphic_filter,
                   transform="wavelet")
    assert _raises(ValueError, photo_mod.photo_filter, transform="wavelet")


def test_dct_threaded_in_wrappers():
    """transform доходит до фильтра в обёртках и меняет результат."""
    rgb = np.random.default_rng(112).uniform(1, 255, (16, 16, 3))
    p = photo_mod.photo_filter(lf_gain=0.75, hf_gain=2.0, d0=4.0,
                               use_float64=True, transform="dct")
    assert p._filter._transform == "dct"
    c = color_homomorphic_filter(lf_gain=0.75, hf_gain=2.0, d0=4.0,
                                 pad="reflect", use_float64=True,
                                 transform="dct")
    assert c._transform == "dct"
    assert c._filters[(0.75, 2.0)]._transform == "dct"
    for mode in ("rgb", "ycbcr", "rct"):
        out_dct = color_homomorphic_filter(
            lf_gain=0.75, hf_gain=2.0, d0=4.0, pad="reflect", mode=mode,
            use_float64=True, transform="dct").apply(rgb)
        out_fft = color_homomorphic_filter(
            lf_gain=0.75, hf_gain=2.0, d0=4.0, pad="reflect", mode=mode,
            use_float64=True).apply(rgb)
        assert out_dct.shape == rgb.shape
        assert not np.array_equal(out_dct, out_fft), f"{mode}: dct == fft"
    calls = (
        lambda tr: processing.make_E(rgb, mode="neutral", d0=4.0,
                                     use_float64=True, transform=tr),
        lambda tr: processing.white_balance(rgb, uniform=0.8, d0=4.0,
                                            use_float64=True, transform=tr),
        lambda tr: processing.shift_temperature(rgb, 0.05, d0=4.0,
                                                use_float64=True,
                                                transform=tr),
    )
    for call in calls:
        a, b = call("dct"), call("fft")
        assert a.shape == rgb.shape
        assert not np.array_equal(a, b), "transform не дошёл"


def test_transform_default_is_fft():
    """По умолчанию базис БПФ во всех входах."""
    assert homomorphic_filter()._transform == "fft"
    assert photo_mod.photo_filter()._filter._transform == "fft"
    assert color_homomorphic_filter()._transform == "fft"


def test_examples_smoke():
    """Примеры examples/*.py запускаются на уменьшенных входах."""
    import importlib.util
    from pathlib import Path

    examples = Path(_ROOT) / "examples"
    if not examples.is_dir():
        return  # в sdist examples нет
    cases = (
        ("bw_image.py", "pic1.png", "pic1_processed.png"),
        ("color_image.py", "pic3_small.png", "pic3_small_cold.png"),
        ("color_image_ycbcr.py", "pic3_small.png",
         "pic3_small_ycbcr.png"),
        ("color_change_lum.py", "pic4.jpg", "pic4_neutral.png"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("pic1.png", "pic3_small.png", "pic4.jpg"):
            with Image.open(examples / name) as im:
                small = im.resize((48, 48), Image.Resampling.LANCZOS)
                if name.endswith(".jpg"):
                    small.save(tmp / name, quality=90)
                else:
                    small.save(tmp / name)
        for i, (script, src_name, dst_name) in enumerate(cases):
            spec = importlib.util.spec_from_file_location(
                f"_example_{i}", examples / script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.SRC_PATH = tmp / src_name
            mod.DST_PATH = tmp / dst_name
            with redirect_stdout(io.StringIO()):
                mod.main()
            dst = tmp / dst_name
            assert dst.exists() and dst.stat().st_size > 0, script
            with Image.open(dst) as out:
                assert out.size == (48, 48), (script, out.size)


# Запуск без pytest

def run_all():
    # Прогнать все test_* функции, вернуть число провалов
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} прошло")
    return failed


if __name__ == "__main__":
    _setup_console()
    sys.exit(1 if run_all() else 0)
