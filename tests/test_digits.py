"""The Phase I digit classifier: file format, widths and measured accuracy."""

from pathlib import Path

import numpy as np
import pytest

from ouroboros.golden import QuantizedMLP, accumulator_range

MODELS = Path(__file__).resolve().parent.parent / "models"
DATA = np.load(MODELS / "digits_float.npz")

# name, correct predictions out of 540 held-out images, accumulator widths
EXPECTED = [("digits_w4a4.json", 487, [13, 10]), ("digits_w8a8.json", 520, [17, 19])]


def load(name):
    return QuantizedMLP.from_json((MODELS / name).read_text())


@pytest.mark.parametrize(("name", "correct", "widths"), EXPECTED)
def test_accuracy_and_widths_are_as_recorded(name, correct, widths):
    model = load(name)
    assert int((model.predict(DATA["x_test"]) == DATA["y_test"]).sum()) == correct
    assert model.accumulator_widths() == widths


def test_float_model_accuracy_is_as_recorded():
    h = np.maximum(DATA["x_test"] @ DATA["w0"].T + DATA["b0"], 0.0)
    pred = (h @ DATA["w1"].T + DATA["b1"]).argmax(1)
    assert int((pred == DATA["y_test"]).sum()) == 519


@pytest.mark.parametrize("name", [e[0] for e in EXPECTED])
def test_json_round_trip_preserves_outputs(name):
    model = load(name)
    again = QuantizedMLP.from_json(model.to_json())
    assert np.array_equal(model.forward(DATA["x_test"]), again.forward(DATA["x_test"]))


@pytest.mark.parametrize("name", [e[0] for e in EXPECTED])
def test_outputs_stay_inside_the_derived_accumulator_range(name):
    model = load(name)
    last = model.layers[-1]
    lo, hi = accumulator_range(last.weights, last.bias, model.layer_in_bits(len(model.layers) - 1))
    out = model.forward(DATA["x_test"])
    assert lo <= out.min() and out.max() <= hi


def test_from_json_rejects_other_formats():
    with pytest.raises(ValueError, match="not a"):
        QuantizedMLP.from_json('{"format": "something-else"}')
