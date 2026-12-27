"""
Замена освещения цветной фотографии на нейтральный белый свет.

Вход:  examples/pic4.jpg
Выход: examples/pic4_neutral.png

processing.make_E(mode="neutral") раскладывает кадр I = E·R, оценивает
коэффициент отражения R по каналам и подставляет вместо освещённости E
равномерный нейтральный белый свет: цвет освещения выравнивается по
белому эталону (маска по светлым поверхностям, WB-усиления НЧ-карты),
эталон получает уровень white_level по всем каналам, а цвет поверхностей
R сохраняется.

Расчёт разделения E/R идёт в быстром тракте use_float64=True
(БПФ numpy, log2/exp2 в float64) — для кадра ~3,7 Мп это секунды.

Вывод — с растяжкой контраста output="percentile" (режим to_uint8 по
умолчанию): после калибровки на белый эталон значения R лежат около
white_level, и без растяжки кадр выглядит засветлённым.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from homomorphic.photo import photo_filter, read_rgb, write_rgb
from homomorphic.processing import balance, make_E

SRC_PATH = Path(__file__).with_name("pic4.jpg")
DST_PATH = Path(__file__).with_name("pic4_neutral.png")

WHITE_LEVEL = 245.0  # уровень белого эталона до растяжки контраста, 0..255
D0 = None            # частота среза — автоматически
ORDER = 2
PAD = "reflect"
OUTPUT = "percentile"  # растяжка контраста (0.5..99.5 %)


def main() -> None:
    photo = read_rgb(SRC_PATH)
    n, m, _ = photo.shape
    print(f"Прочитан {SRC_PATH.name}: {m}x{n} px, 3 канала")
    print(f"1. вход      : {balance(photo)}")

    t0 = time.time()
    filtered = make_E(
        photo, mode="neutral", white_level=WHITE_LEVEL,
        d0=D0, order=ORDER, pad=PAD, use_float64=True,
    )
    elapsed = time.time() - t0
    print(f"float64, pad={PAD}: {elapsed:.1f} с")
    print(f"2. белый свет: {balance(filtered.astype(np.float64))}")

    out = photo_filter.to_uint8(filtered, output=OUTPUT)
    print(f"3. вывод     : {balance(out.astype(np.float64))}")

    write_rgb(DST_PATH, out)
    print(f"Записан {DST_PATH.name}: {m}x{n} px, "
          f"{DST_PATH.stat().st_size / 1000:.0f} КБ, "
          f"output={OUTPUT}")


if __name__ == "__main__":
    main()

