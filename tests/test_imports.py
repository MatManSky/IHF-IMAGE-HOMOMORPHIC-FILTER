"""
Тесты импорта пакета ihf: публичный API, версия, отсутствие коллизий.

Запуск:
    python -m pytest tests/test_imports.py -q
    python tests/test_imports.py
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import builtins

import ihf


def test_version_is_string():
    """ihf.__version__ — строка вида MAJOR.MINOR."""
    assert isinstance(ihf.__version__, str)
    parts = ihf.__version__.split(".")
    assert len(parts) >= 2, f"Версия должна быть MAJOR.MINOR: {parts}"


def test_public_api_present():
    """Все имена из __all__ существуют в пакете."""
    for name in ihf.__all__:
        assert hasattr(ihf, name), f"ihf.{name} отсутствует"


def test_filter_not_in_star_export():
    """Модуль filter не затеняет встроенную filter() при from ihf import *."""
    assert "filter" not in ihf.__all__


def test_filter_module_accessible():
    """Модуль ihf.filter доступен, хотя и не в __all__."""
    from ihf import filter as filter_mod
    assert hasattr(filter_mod, "homomorphic_filter")
    assert hasattr(filter_mod, "MIN_VALUE")


def test_core_classes_importable():
    """Классы фильтра импортируются с верхнего уровня пакета."""
    assert ihf.homomorphic_filter.__name__ == "homomorphic_filter"
    assert ihf.color_homomorphic_filter.__name__ == "color_homomorphic_filter"
    assert ihf.photo_filter.__name__ == "photo_filter"


def test_no_name_shadowing():
    """from ihf import * не ломает встроенную filter()."""
    ns = {}
    exec("from ihf import *", ns)
    # Встроенная filter() не должна быть перекрыта одноимённым именем
    assert ns.get("filter") is None
    assert callable(builtins.filter)


def test_version_matches_pyproject():
    """Версия пакета совпадает с pyproject.toml (черет attr)."""
    import importlib.metadata
    try:
        dist_version = importlib.metadata.version("ihf")
    except importlib.metadata.PackageNotFoundError:
        # Пакет не установлен через pip, но импортируется через pythonpath
        return
    assert dist_version == ihf.__version__, (
        f"importlib.metadata: {dist_version}, ihf.__version__: "
        f"{ihf.__version__}"
    )


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - fails}/{len(tests)} прошло")
    sys.exit(1 if fails else 0)
