"""Pre-layout cost of a model lowered with one module per neuron, summed by layer."""

from dataclasses import dataclass
from pathlib import Path

from ouroboros.backend import ModuleCost, export_systemverilog, synthesize
from ouroboros.golden import QuantizedMLP
from ouroboros.lower import Adders, Goal, lower_parallel, lower_serial, neuron_module_name, shared_module_name


@dataclass(frozen=True)
class LayerCost:
    neurons: int
    weights: int
    nonzero: int
    gates: int
    transistors: int
    shared: int  # transistors, of those above, in sums that several neurons read
    depth: int  # upper bound, in gates: the deepest neuron plus the deepest shared sum in front of it
    registers: int = 0  # bits


def layer_costs(model: QuantizedMLP, modules: dict[str, ModuleCost], name: str = "mlp") -> list[LayerCost]:
    """Sum module costs by layer. The top module must hold no logic of its own.

    A bit-serial top does hold one register per clock of its latency. They belong to no layer and are not counted.
    """
    if modules[name].gates != 0:
        raise ValueError(f"top module {name} has logic of its own; was the design lowered with hierarchy='neuron'?")
    rows = []
    for k, layer in enumerate(model.layers):
        neurons = [modules[neuron_module_name(name, k, i)] for i in range(layer.weights.shape[0])]
        shared = modules.get(shared_module_name(name, k), ModuleCost(0, 0, 0))
        rows.append(
            LayerCost(
                neurons=len(neurons),
                weights=layer.weights.size,
                nonzero=int((layer.weights != 0).sum()),
                gates=shared.gates + sum(m.gates for m in neurons),
                transistors=shared.transistors + sum(m.transistors for m in neurons),
                shared=shared.transistors,
                depth=shared.depth + max(m.depth for m in neurons),
                registers=sum(m.registers for m in neurons),
            )
        )
    return rows


def measure(
    model: QuantizedMLP,
    out_dir: Path,
    stem: str,
    name: str = "mlp",
    share_levels: int | None = 2,
    adders: Adders = "tree",
    share_adders: Goal | None = None,
    serial: bool = False,
) -> tuple[list[LayerCost], int]:
    """Lower `model` with one module per neuron and synthesize it. If `serial`, `share_levels` has no effect.

    Returns the cost of each layer, and the longest path through the whole model in gates: from register to register
    if there are any.
    """
    if adders == "cells":  # each module is counted without its instances, so this would miss every full adder
        raise ValueError('adders="cells" is for a cell library; gates are counted for "tree" and "word"')
    if serial:
        module = lower_serial(model, name, "neuron", adders, share_adders)
    else:
        module = lower_parallel(model, name, "neuron", share_levels, adders, share_adders)
    sv = export_systemverilog(module, out_dir, stem)
    modules, depth = synthesize(sv, name)
    return layer_costs(model, modules, name), depth


def format_table(rows: list[LayerCost], depth: int) -> str:
    """The table of `measure`'s result. Its last row has the depth measured through the whole model."""
    head = (
        "layer",
        "neurons",
        "weights",
        "nonzero",
        "gates",
        "registers",
        "transistors",
        "shared",
        "per weight",
        "depth",
    )
    body = [
        (
            str(k),
            r.neurons,
            r.weights,
            r.nonzero,
            r.gates,
            r.registers,
            r.transistors,
            r.shared,
            f"{r.transistors / r.weights:.0f}",
            r.depth,
        )
        for k, r in enumerate(rows)
    ]
    weights, transistors = sum(r.weights for r in rows), sum(r.transistors for r in rows)
    body.append(
        (
            "all",
            sum(r.neurons for r in rows),
            weights,
            sum(r.nonzero for r in rows),
            sum(r.gates for r in rows),
            sum(r.registers for r in rows),
            transistors,
            sum(r.shared for r in rows),
            f"{transistors / weights:.0f}",
            depth,
        )
    )
    cells = [head, *[tuple(f"{c:,}" if isinstance(c, int) else c for c in row) for row in body]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(row, widths, strict=True)) for row in cells)
