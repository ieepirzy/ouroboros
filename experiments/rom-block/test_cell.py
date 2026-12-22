"""Deliberate mistakes in the drawn array. Each must be caught by the rule it breaks, or change the weights read back.

Run with `pytest experiments/rom-block/test_cell.py`. Needs klayout from PyPI.
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

kdb = pytest.importorskip("klayout.db")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cell  # noqa: E402

Move = tuple[float, float, float, float]


@pytest.fixture
def weights() -> np.ndarray:
    w = np.random.default_rng(1).choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(16, 16))
    w[4:8, 4:8] = 1  # so that vias stand close together somewhere
    return w


def nearest(layout: kdb.Layout, layer: str, x: float, y: float, pick: Callable = lambda s: True) -> kdb.Shape:
    shapes = layout.top_cell().shapes(layout.layer(cell.LAYERS[layer], 0))
    return min(
        (s for s in shapes.each() if pick(s)),
        key=lambda s: (s.dbbox().center() - kdb.DPoint(x / 1000, y / 1000)).length(),
    )


def move_edges(shape: kdb.Shape, move: Move) -> None:
    """Shift the left, bottom, right and top edge, in nm."""
    b = shape.dbbox()
    left, bottom, right, top = (v / 1000 for v in move)
    shape.dbox = kdb.DBox(b.left + left, b.bottom + bottom, b.right + right, b.top + top)


def is_drain(shape: kdb.Shape) -> bool:
    return shape.dbbox().height() < 0.06


def test_the_array_is_clean_and_holds_its_weights(weights: np.ndarray) -> None:
    layout = cell.draw(weights)
    assert not any(cell.check(layout).values())
    assert np.array_equal(cell.read_back(layout, *weights.shape), weights)


@pytest.mark.parametrize(
    ("rule", "layer", "move"),
    [
        ("FIN.W.1", "FIN", (0, 0, 0, 3)),
        ("FIN.S.1", "FIN", (0, 12, 0, 12)),
        ("GATE.W.1", "GATE", (0, 0, 3, 0)),
        ("GATE.S.1", "GATE", (8, 0, 8, 0)),
        ("GATE.ACTIVE.EX.1", "GATE", (0, 0, 0, -770)),
        ("GATE.ACTIVE.EX.2", "ACTIVE", (0, 0, -630, 0)),
        ("ACTIVE.W.1", "ACTIVE", (0, 30, 0, 0)),
        ("ACTIVE.W.2", "ACTIVE", (0, 0, 0, 3)),
        ("ACTIVE.S.1", "ACTIVE", (0, 0, 0, 13)),
        ("ACTIVE.FIN.EX.1", "ACTIVE", (0, 0, 0, -13)),
        ("SDT.W.1", "SDT", (0, 0, -3, 0)),
        ("SDT.S.1", "SDT", (0, 0, 8, 0)),
        ("SDT.GATE.S.2", "SDT", (8, 0, 8, 0)),
        ("SDT.LISD.AUX.4", "SDT", (0, 0, 3, 0)),
        ("SDT.ACTIVE.AUX.2", "SDT", (0, 0, 0, 3)),
        ("LISD.W.1", "LISD", (0, 0, -3, 0)),
        ("LISD.S.1", "LISD", (0, 0, 13, 0)),
        ("LISD.S.3", "LISD drain", (0, 0, 0, 3)),
        ("LISD.A.1", "LISD drain", (0, 0, 0, -30)),
        ("V0.W.1", "V0", (0, 0, 3, 0)),
        ("V0.S.1", "V0", (0, 20, 0, 60)),
        ("V0.S.2", "V0", (-20, 0, -20, 0)),
        ("V0.LISD.EN.2", "V0", (3, 0, 3, 0)),
        ("V0.M1.EN.1", "V0 ground", (15, 0, 15, 0)),
        ("M1.W.1", "M1", (0, 0, 0, -3)),
        ("M1.S.1", "M1", (0, 0, 0, 3)),
    ],
)
def test_each_rule_catches_a_mistake(weights: np.ndarray, rule: str, layer: str, move: Move) -> None:
    layout = cell.draw(weights)
    layer, _, which = layer.partition(" ")
    pick = {"drain": is_drain, "ground": lambda s: abs(s.dbbox().center().y - 0.6615) < 0.001, "": lambda s: True}[
        which
    ]
    if rule == "LISD.S.1":
        pick = lambda s: not is_drain(s)  # noqa: E731
    at = (1296, 661.5) if which == "ground" else (480, 500)
    move_edges(nearest(layout, layer, *at, pick), move)
    assert cell.check(layout)[rule]


def test_every_rule_is_tried() -> None:
    tried = {case[0] for case in test_each_rule_catches_a_mistake.pytestmark[0].args[1]}
    assert tried == set(cell.check(cell.draw(np.zeros((2, 2), int))))


def test_a_moved_via_is_another_weight(weights: np.ndarray) -> None:
    layout = cell.draw(weights)
    nearest(layout, "V0", 300, 300).delete()
    assert (cell.read_back(layout, *weights.shape) != weights).sum() == 1


@pytest.mark.parametrize(
    ("layer", "box"),
    [
        ("M1", (300, 20, 318, 60)),  # two bit lines
        ("LISD", (42, 40, 66, 120)),  # two drains
        ("GATE", (17, 300, 145, 310)),  # two word lines
    ],
)
def test_shorts_are_caught(weights: np.ndarray, layer: str, box: Move) -> None:
    layout = cell.draw(weights)
    shapes = layout.top_cell().shapes(layout.layer(cell.LAYERS[layer], 0))
    shapes.insert(kdb.DBox(*(v / 1000 for v in box)))
    with pytest.raises(SystemExit):
        cell.read_back(layout, *weights.shape)


def test_a_missing_source_is_caught(weights: np.ndarray) -> None:
    layout = cell.draw(weights)
    nearest(layout, "LISD", 486, 700).delete()
    with pytest.raises(SystemExit):
        cell.read_back(layout, *weights.shape)
