import importlib.util
import pathlib

p = pathlib.Path(__file__).parents[1] / "scripts/benchmark/ct12_special_token_injection_probe.py"
s = importlib.util.spec_from_file_location("ct12p", p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_open():
    assert m.classify(1, 6, 1) == "OPEN"


def test_safe():
    assert m.classify(1, 6, 6) == "SAFE"


def test_safe_with_boundary_split():
    assert m.classify(4, 7, 9) == "SAFE"


def test_not_special_and_ambiguous():
    assert m.classify(5, 5, 5) == "NOT_SPECIAL"
    assert m.classify(1, 6, 3) == "AMBIGUOUS"
