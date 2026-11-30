"""Every button or signal wired to self.<method> in a window has that method. A missing one
only fails when the window opens (v1.3: Field Labeling crashed on 'no attribute new_set').
Run with:  python -m pytest tests/test_ui_wiring.py -q
"""
import ast
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wired_slots(path):
    """ {class name: (methods defined, self.<name> passed to .connect())} for each class. """
    tree = ast.parse(open(path, encoding="utf-8-sig").read())
    out = {}
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        defs = {n.name for n in ast.walk(cls) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        used = set()
        for n in ast.walk(cls):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "connect"
                    and n.args and isinstance(n.args[0], ast.Attribute)
                    and isinstance(n.args[0].value, ast.Name) and n.args[0].value.id == "self"):
                used.add(n.args[0].attr)
        out[cls.name] = (defs, used)
    return out


QT_BUILTINS = {"accept", "reject", "close", "hide", "show", "raise_", "update", "deleteLater"}


@pytest.mark.parametrize("module", ["obia_fieldlabel_window.py", "obia_app.py", "obia_odm_window.py"])
def test_connected_slots_exist(module):
    path = os.path.join(ROOT, module)
    if not os.path.exists(path):
        pytest.skip(module)
    missing = []
    for cls, (defs, used) in wired_slots(path).items():
        missing += [f"{cls}.{m}" for m in sorted(used - defs - QT_BUILTINS)]
    assert not missing, f"connected but not defined: {missing}"
