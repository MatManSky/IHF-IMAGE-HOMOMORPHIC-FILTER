"""
IHF — гомоморфная фильтрация изображений (Image Homomorphic Filter).

Модель: I = E·R, где E — освещённость, R — коэффициент отражения.
Логарифмирование переводит произведение в сумму, в частотной области
НЧ и ВЧ разделяются и обрабатываются независимо; вся арифметика —
в MPFR 256 бит (gmpy2).

Публичный API верхнего уровня:

    Основа:        homomorphic_filter, MIN_VALUE
    Фото:        photo_filter, read_gray, write_gray, read_rgb, write_rgb,
                 bilateral, adaptive_median, denoise
    Цвет:        color_homomorphic_filter, CHANNELS, rgb_to_ycbcr,
                 ycbcr_to_rgb
    Прикладное:  temperature_gains, shift_temperature, make_colder,
                 make_warmer, white_balance, white_balance_gains,
                 gray_world, gray_world_gains, balance, make_E
    Фильтры:     get_filter, get_window

Модуль ``filter`` не экспортируется через ``from homomorphic import *``,
чтобы не затенять встроенную функцию ``filter()``; он доступен как
``homomorphic.filter``.

Побочный эффект импорта: модуль ``filter`` при импорте выставляет глобальный
контекст точности gmpy2 в 256 бит. Это происходит при импорте
``homomorphic``, так как публичный API включает ``homomorphic_filter``.
"""

from ._version import __version__

from .filter import homomorphic_filter, MIN_VALUE
from .filtration import get_filter, get_window
from .photo import (
    photo_filter,
    read_gray,
    write_gray,
    read_rgb,
    write_rgb,
    bilateral,
    adaptive_median,
    denoise,
)
from .color_filter import (
    color_homomorphic_filter,
    CHANNELS,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)
from .processing import (
    temperature_gains,
    shift_temperature,
    make_colder,
    make_warmer,
    white_balance,
    white_balance_gains,
    gray_world,
    gray_world_gains,
    balance,
    make_E,
)

__all__ = [
    "__version__",
    "homomorphic_filter",
    "MIN_VALUE",
    # Фильтры частотной области
    "get_filter",
    "get_window",
    # Фото
    "photo_filter",
    "read_gray",
    "write_gray",
    "read_rgb",
    "write_rgb",
    "bilateral",
    "adaptive_median",
    "denoise",
    # Цвет
    "color_homomorphic_filter",
    "CHANNELS",
    "rgb_to_ycbcr",
    "ycbcr_to_rgb",
    # Прикладное
    "temperature_gains",
    "shift_temperature",
    "make_colder",
    "make_warmer",
    "white_balance",
    "white_balance_gains",
    "gray_world",
    "gray_world_gains",
    "balance",
    "make_E",
]
