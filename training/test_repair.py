"""Checks repair.py against the shared fixture repair_cases.json (also used by webapp/pixel-scene/test_compiler.mjs).
Run:  .venv-onnx/bin/python -m pytest test_repair.py   or   .venv-onnx/bin/python test_repair.py"""
import json, os
from repair import repair_scene_graph
from validate import validate

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = json.load(open(os.path.join(HERE, "repair_cases.json")))


def test_fixture_cases():
    for c in CASES:
        text, repairs = repair_scene_graph(c["input"])
        assert text == c["expected"], c["name"]
        assert [r["code"] for r in repairs] == c["codes"], c["name"]


def test_outputs_valid_and_idempotent():
    for c in CASES:
        text, _ = repair_scene_graph(c["input"])
        assert validate(text).ok, (c["name"], validate(text).errors)
        again, rp = repair_scene_graph(text)
        assert again == text and not rp, c["name"]


if __name__ == "__main__":
    test_fixture_cases(); test_outputs_valid_and_idempotent()
    print(f"ok: {len(CASES)} cases")
