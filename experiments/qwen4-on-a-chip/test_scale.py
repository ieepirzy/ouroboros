"""Checks of scale.py that would fail if it were wrong. pytest test_scale.py"""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from budget import ALWAYS, BITS, LAYOUTS, Matrix, experts
from scale import (
    LARGER,
    QWEN4,
    ROWS,
    VOCABULARY,
    WHOLE,
    by_chance,
    dies_for,
    largest,
    mm2,
    most_nine_levels,
    nine_levels,
    plans,
    product_us,
    smallest,
    turns,
    waiting_us,
)
from together import mean, measured


def test_shapes_are_those_of_the_checkpoint():
    parts = sum(m.weights for m in ALWAYS + experts(16) if not m.name.startswith("n-gram"))
    assert QWEN4.weights == pytest.approx(parts + 2048 * VOCABULARY, rel=1e-4)


@pytest.mark.parametrize(("model", "billions"), list(zip(LARGER, (122, 397, 2400), strict=True)))
def test_larger_models_have_the_parameters_in_their_names(model, billions):
    assert replace(model, mixing=False).weights / 1e9 == pytest.approx(billions, rel=0.01)


def test_one_bit_per_read_costs_what_budget_says():
    for m in ALWAYS + experts(16):
        for rows, *_ in LAYOUTS:
            assert mm2(m, rows, 1) == pytest.approx(replace(m, rows=rows).mm2, rel=1e-6)


def test_area_is_that_of_the_layouts():
    for rows, inputs, share, laid_out, *_ in WHOLE:
        block = Matrix("", inputs, 1, 1, digits=1, share=share)
        without_scales = mm2(block, rows, BITS) - mm2(replace(block, digits=0), rows, BITS)
        # Scale factors take one more running total per neuron.
        assert without_scales * 1e6 / inputs == pytest.approx(laid_out, rel=0.03)


def test_turns_by_chance_match_a_simulation():
    rng = np.random.default_rng(0)
    for n, sets, used in ((256, 16, 8), (512, 32, 10), (64, 4, 8), (2304, 128, 8)):
        chosen = np.argsort(rng.random((20_000, n)), axis=1)[:, :used] % sets
        most = [np.bincount(row, minlength=sets).max() for row in chosen]
        assert by_chance(n, sets, used) == pytest.approx(np.mean(most), abs=0.02)


def test_turns_are_the_measured_ones_for_qwen4():
    assert turns(256, 16, 8) == pytest.approx(mean(measured()["by pairs"][16]))


def test_no_combination_beats_the_plans():
    model = replace(QWEN4, mixing=False)
    kinds = []
    for matrices, times in model.parts().values():
        choices = [(r, t) for r in ROWS for t in (1, BITS) if all(m.inputs >= 2 * r for m in matrices)]
        kinds += [[(times * product_us(matrices, *c), sum(mm2(m, *c) for m in matrices)) for c in choices]]
    everything = [np.sum(c, axis=0) for c in product(*kinds)]
    for limit in (45, 60, 90, 200):
        least = min(area for us, area in everything if us <= limit)
        assert plans(model, limit)[-1].mm2 == pytest.approx(least)


def test_plan_keeps_the_speed_and_the_dies():
    dies, area, plan = smallest(QWEN4)
    assert plan.us + waiting_us(QWEN4, 1, dies) <= 100
    assert dies == dies_for(QWEN4, area) == 2


def test_layers_stay_whole():
    assert dies_for(QWEN4, 715) == 1
    assert dies_for(QWEN4, 716) == 2
    assert dies_for(QWEN4, 40 * 400) == 40  # one layer fits, two do not
    assert dies_for(QWEN4, 40 * 716) == 41  # larger than a die


def test_largest_is_the_largest():
    model = largest(2, 1, 16)
    one_more = replace(model, experts=model.experts + 16)
    assert smallest(model)[0] == 2
    assert smallest(one_more)[0] == 3


def test_formats_change_digits_and_not_weights():
    better = nine_levels(1, rest=4)
    assert better.weights == pytest.approx(QWEN4.weights)
    digits = {
        kind: sum(m.weights * m.digits for m in matrices) / sum(m.weights for m in matrices)
        for kind, (matrices, _) in better.parts().items()
    }
    # The expert that every token uses is among the experts here.
    alone = [m for m in better.parts()["experts"][0] if m.share == 1]
    assert digits["attention, in"] == digits["mixing, up"] == digits["output head"] == 4
    assert digits["router"] == 6
    mixers = replace(better, mixers=5).parts()
    assert {m.digits for kind in ("mixing, down", "mixing, up") for m in mixers[kind][0]} == {5}
    assert {m.digits for m in mixers["attention, in"][0]} == {4}
    assert {m.digits for m in alone} == {4}
    assert {m.digits for m in better.parts()["experts"][0] if m.share > 1 and m.weights} == {2}


def test_two_digits_take_twice_the_adders_and_arrays():
    one, two = (Matrix("", 2048, 1024, 256, digits, share=16) for digits in (1, 2))
    none = Matrix("", 2048, 1024, 256, 0, share=16)  # what scale factors take
    assert mm2(two, 256, BITS) - mm2(none, 256, BITS) == pytest.approx(2 * (mm2(one, 256, BITS) - mm2(none, 256, BITS)))


@pytest.mark.parametrize("stacks", [1, 2])
def test_most_nine_levels_is_the_most(stacks):
    part = most_nine_levels(stacks)
    assert smallest(nine_levels(part), stacks=stacks)[0] == 2 < smallest(nine_levels(part + 0.01), stacks=stacks)[0]


def test_too_fast_is_not_possible():
    assert smallest(QWEN4, 50_000, 4) is None


def test_a_product_with_whole_activations_takes_an_eighth_of_the_clocks():
    m = [Matrix("", 2048, 64, 1)]
    assert product_us(m, 256, 1) / product_us(m, 256, BITS) == pytest.approx(
        (2048 + 6) * 1.404 / (262 * 1.147), rel=0.001
    )
