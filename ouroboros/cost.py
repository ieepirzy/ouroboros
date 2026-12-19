"""Pre-layout cost of a model lowered with one module per neuron, summed by layer."""

from dataclasses import dataclass
from pathlib import Path

from ouroboros.backend import ModuleCost, export_systemverilog, synthesize
from ouroboros.golden import QuantizedMLP
from ouroboros.lower import lower_parallel, neuron_module_name


@dataclass(frozen=True)
class LayerCost:
    neurons: int
    weights: int
    nonzero: int
    gates: int
    transistors: int
    depth: int  # the deepest neuron of the layer, in gates


def layer_costs(model: QuantizedMLP, modules: dict[str, ModuleCost], name: str = "mlp") -> list[LayerCost]:
    """Sum per-neuron module costs by layer. The top module must hold no logic of its own."""
    if modules[name].gates != 0:
        raise ValueError(f"top module {name} has logic of its own; was the design lowered with hierarchy='neuron'?")
    rows = []
    for k, layer in enumerate(model.layers):
        mine = [modules[neuron_module_name(name, k, i)] for i in range(layer.weights.shape[0])]
        rows.append(
            LayerCost(
                neurons=len(mine),
                weights=layer.weights.size,
                nonzero=int((layer.weights != 0).sum()),
                gates=sum(m.gates for m in mine),
                transistors=sum(m.transistors for m in mine),
                depth=max(m.depth for m in mine),
            )
        )
    return rows


def measure(model: QuantizedMLP, out_dir: Path, stem: str, name: str = "mlp") -> list[LayerCost]:
    """Lower `model` with one module per neuron, synthesize it, and return the cost of each layer."""
    sv = export_systemverilog(lower_parallel(model, name, hierarchy="neuron"), out_dir, stem)
    return layer_costs(model, synthesize(sv, name), name)


def format_table(rows: list[LayerCost]) -> str:
    head = ("layer", "neurons", "weights", "nonzero", "gates", "transistors", "per weight", "depth")
    body = [
        (str(k), r.neurons, r.weights, r.nonzero, r.gates, r.transistors, f"{r.transistors / r.weights:.0f}", r.depth)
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
            transistors,
            f"{transistors / weights:.0f}",
            sum(r.depth for r in rows),  # layers are in series
        )
    )
    cells = [head, *[tuple(f"{c:,}" if isinstance(c, int) else c for c in row) for row in body]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(row, widths, strict=True)) for row in cells)
