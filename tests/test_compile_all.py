"""Every module, including the optional extras the other tests never import, must at least compile."""

import py_compile
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent / "systemic_risk"


@pytest.mark.parametrize("path", sorted(PKG.rglob("*.py")), ids=lambda p: p.relative_to(PKG).as_posix())
def test_module_compiles(path):
    py_compile.compile(str(path), doraise=True)
